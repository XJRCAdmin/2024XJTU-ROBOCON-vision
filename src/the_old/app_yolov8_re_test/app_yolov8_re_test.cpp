#include "yolo.h"
#include "yolov8.h"
#include "logger.cpp"
#include <librealsense2/rs.hpp> // Include RealSense Cross Platform API
#include <opencv2/opencv.hpp>   // Include OpenCV API
#include <opencv2/imgproc.hpp>
#include "BoTSORT.h"			// tracker's Algorithmn
#include <cmath>
#include "Python.h"				//to call python for decision making
#include <tuple>

/*DEBUG or TEST options*/
#define DEBUG_MYTIMER_ON 		1
#define DEBUG_MYTIMER_ON_PRINT 	0
#define DETECTION_ON_SHOW 		0
#define DEBUG_SERIAL_ON 		1

/*messager Settings*/
const int RECENT_NUM = 10;
const int SEG_= 20;

/*Personal Header*/
#include "MyTimer.h"
#include "get_depth.h"
#include "rc_convert.h"
#include "FlexSerial.hpp"
#include "headers/headers.h"
using Serial = FlexSerial::Serial;

/*realsense settings*/
const int	RSW = 640,
			RSH = 480,
			RSFR = 30; // realsense frame rate

class Realsense2{
public:
	rs2::pipeline pipe;
	rs2::config config;
	rs2::align aligned;
	Realsense2(const char *serial)
		:aligned(RS2_STREAM_COLOR)
	{
		std::string s = serial;
		config.enable_device(s);
		config.enable_stream(rs2_stream::RS2_STREAM_COLOR, RSW, RSH, rs2_format::RS2_FORMAT_BGR8, RSFR);
		config.enable_stream(rs2_stream::RS2_STREAM_DEPTH, RSW, RSH, rs2_format::RS2_FORMAT_Z16, RSFR);
		rs2::pipeline_profile pipe_profile = pipe.start(config);
	}
	Realsense2()
		:aligned(RS2_STREAM_COLOR)
	{
		config.enable_stream(rs2_stream::RS2_STREAM_COLOR, RSW, RSH, rs2_format::RS2_FORMAT_BGR8, RSFR);
		config.enable_stream(rs2_stream::RS2_STREAM_DEPTH, RSW, RSH, rs2_format::RS2_FORMAT_Z16, RSFR);
		rs2::pipeline_profile pipe_profile = pipe.start(config);
	}
	auto read(){
		rs2::frameset data = pipe.wait_for_frames();
		rs2::frameset aligned_frames = aligned.process(data);
		rs2::frame color = aligned_frames.get_color_frame();
		// rs2::depth_frame dframe = aligned_frames.get_depth_frame();
		// cv::Mat cframe(cv::Size(RSW, RSH), CV_8UC3, (void*)color.get_data());
		return std::tuple(cv::Mat(cv::Size(RSW, RSH), CV_8UC3, (void*)color.get_data()), aligned_frames.get_depth_frame());
	}
};


utils::InitParameter SetParam()
{
	utils::InitParameter initParameters;
	initParameters.class_names = utils::dataSets::threeball;
	initParameters.num_class = 3;
	initParameters.src_h = RSH;
	initParameters.src_w = RSW;
	initParameters.batch_size = 1;
	initParameters.dst_h = 640;
	initParameters.dst_w = 640;
	initParameters.input_output_names = { "images",  "output0" };
	initParameters.conf_thresh = 0.6f;
	initParameters.iou_thresh = 0.45f;
	initParameters.save_path = "";
	return initParameters;
}

void task(YOLOV8& yolo, std::vector<cv::Mat>& imgsBatch)
{
	TIMER_SMT("task:copy", 
	yolo.copy(imgsBatch);)
	TIMER_SMT("task:preprocess", 
	yolo.preprocess(imgsBatch);)
	TIMER_SMT("task:infer",
	yolo.infer();)
	TIMER_SMT("task:postprocess",
	yolo.postprocess(imgsBatch);)
}

// （+ 表示到位，#表示抓到球，%表示放球完成）
enum class SerFlag:char{
	IS_RED_BALL 	= 'r',
	IS_PURPLE_BALL 	= 'p',
	IS_IN_PLACE 	= '+',
	GOT_THE_BALL 	= '#',
	PLACED_THE_BALL = '%',
	NEXT_IS_BUCKET  = 't',
	NEXT_IS_BALL    = 'q'
};

enum class StageFlag{
	PREPARED,
	DECISION,
	SEND_COORD_COLOR,
	FETCHED
};
enum class ColorFlag{
	RED,
	PURPLE,
	BLUE
};

// python 
// https://zhuanlan.zhihu.com/p/450318119
// https://docs.python.org/3/c-api/object.html
class Python{
public:
	Python(){
		Py_Initialize();
		if(Py_IsInitialized() == 0)
		{
			printf("Python init failed");
			exit(1);
		}
	}
	~Python(){
		Py_Finalize();
	}
	using pyModule = PyObject *;
	pyModule import(const char *module)
	{
		pyModule pModule = PyImport_ImportModule(module); // main.py
		if(pModule == nullptr){
			printf("Python Module %s not found", module);
			exit(1);
		}
		return pModule;
	}
	using pyFunc = PyObject *;
	pyFunc getAttrFunc(pyModule pModule, const char *funcName){
		pyFunc pFunc = PyObject_GetAttrString(pModule, funcName);
		if(pFunc == nullptr || PyCallable_Check(pFunc) == 0){
			printf("Python Function %s not found", funcName);
			exit(1);
		}
		return pFunc;
	}
};

int main(int argc, char** argv)try
{
	Realsense2 CamFront;
	// config
	std::string model_path = "trtmodel/yolov8m_v3.trt";

	// yolo
	auto param = SetParam();
	YOLOV8 yolo(param);
	std::vector<unsigned char> trt_file = utils::loadModel(model_path);
	if (trt_file.empty())
	{
		sample::gLogError << "trt_file is empty!" << std::endl;
		return -1;
	}
	// init model
	if (!yolo.init(trt_file))
	{
		sample::gLogError << "initEngine() ocur errors!" << std::endl;
		return -1;
	}
	yolo.check();
	std::vector<cv::Mat> imgs_batch;
	imgs_batch.reserve(param.batch_size);
	sample::gLogInfo << imgs_batch.capacity() << std::endl;
	
	
	// BotSORT
	std::unique_ptr<BoTSORT> tracker = std::make_unique<BoTSORT>("./config");
	std::vector<Detection> detectionsF, detectionsB;

	// messager
	Messager ms;

	// printf("Starting to load Python...\n");
	// Python py;
	// PyRun_SimpleString("import sys");
	// PyRun_SimpleString("sys.path.append('/home/rc/Projects/yolov8/yolov8/python/code')");
	// auto pyModule = py.import("CInterface");
	// auto py_run = py.getAttrFunc(pyModule, "run");
	// auto run_python = [&py_run](std::string input){
	// 	PyObject* pArgs = PyTuple_New(1);
	// 	PyTuple_SetItem(pArgs, 0, Py_BuildValue("s", input.c_str())); 
	// 	PyObject* pReturn = PyObject_CallObject(py_run, pArgs);
	// 	int nResult;
	// 	PyArg_Parse(pReturn, "i", &nResult);
	// 	return nResult;
	// };
	// printf("Python Loaded\n");

	// realsense camera

	// Realsense2 CamBack("设备2的序列号");
	// if constexpr(DETECTION_ON_SHOW) cv::namedWindow("realsense", cv::WINDOW_AUTOSIZE);

	// Serial 
	Serial underpan("/dev/ttyUSB1"), upperlayer("/dev/ttyUSB0");
	underpan.receiveAsync();
	upperlayer.receiveAsync();
	// ball infos
	std::vector<Ball> balls;

	float robot_next_pos[2] = {};
	StageFlag stageflag = StageFlag::PREPARED;
	char charflag = '\0';
	std::vector<Ball> route;
	printf("<<<<<<<<<<<<<<<<<<<<<<<while front>>>>>>>>>>>>>>>>>>>>>>>>>\n");
	char mmmmm;
	float a, b;
	int frameCounter = 0;
	while(true)
	{
		/*Communicate Area*/
		switch(stageflag)
		{
			case StageFlag::DECISION:
				printf("__________________---%d_____________________)", selectRedBall(balls, R2Pos.robot_coord));
				FigureRobotPath(route, balls, selectRedBall(balls, R2Pos.robot_coord), R2Pos.robot_coord);
				stageflag = StageFlag::SEND_COORD_COLOR;
				printf("StageFlag::DECISION-------------------------->>>>>>>>>>>>>>>>>>>StageFlag::SEND_COORD\n");
				break;
			case StageFlag::SEND_COORD_COLOR:
				Tran::tranXYZ2XY(route.back().xyz, robot_next_pos);
				printf("Send UnderPan: %f %f\n", -robot_next_pos[0]*1000, robot_next_pos[1]*1000);
				printf("Send UpperPan: %c\n",(char)(route.back().class_id == 2 ? SerFlag::IS_RED_BALL:SerFlag::IS_PURPLE_BALL));
				printf("Waiting For Confirm\n");
				mmmmm = getchar();
				if(mmmmm == 'y')
				{
					underpan.send('x', -robot_next_pos[0]*1000, 'y', robot_next_pos[1]*1000,'%');
					upperlayer.send((char)(route.back().class_id == 2 ? SerFlag::IS_RED_BALL:SerFlag::IS_PURPLE_BALL)); 
					stageflag = StageFlag::FETCHED;
				}
				else if(mmmmm == 'c')
				{
					printf("RECLOCLECT InfoMation\n");
					balls.clear();
					route.clear();
					frameCounter = 0;
					stageflag = StageFlag::PREPARED;
				}
				else {
					printf("Send This\n");
					scanf("%f %f", &a, &b);
					underpan.send('x', a, 'y', b,'%');
					upperlayer.send((char)(route.back().class_id == 2 ? SerFlag::IS_RED_BALL:SerFlag::IS_PURPLE_BALL)); 
					stageflag = StageFlag::FETCHED;
				}
				getchar();
				// printf("\nroute:-------------------\n");
				// for(const auto& r:route)
				// 	printf("[COORD:%f %f COLOR:%c]", r.xyz[0], r.xyz[1], (char)(r.class_id == 2 ? SerFlag::IS_RED_BALL:SerFlag::IS_PURPLE_BALL));
				// printf("\nroute:-------------------\n");
				printf("StageFlag::SEND_COORD_COLOR-------------------------->>>>>>>>>>>>>>>>>>>StageFlag::FETCHED\n");
				break;
			case StageFlag::FETCHED:
				// upperlayer.send((char)(route.back().class_id == 2 ? SerFlag::IS_RED_BALL:SerFlag::IS_PURPLE_BALL)); 
				printf("route:{");
				for(const auto &b: route)
					printf("[%d<%f %f %f>]",b.class_id, b.xyz[0], b.xyz[1], b.xyz[2]);
				printf("}\n");
				printf("\nwait till fetched signal\n");
				if(upperlayer.receiveAsync(charflag)){
					route.pop_back();
					if(route.size())
						stageflag = StageFlag::SEND_COORD_COLOR;
					else{
						balls.clear();
						stageflag = StageFlag::PREPARED;
					}
				}
				break;
		}
		underpan.receiveNewest(R2Pos.robot_coord[0], R2Pos.robot_coord[1], R2Pos.robot_toward); /*receiveAsync the newest pos of robots*/
		R2Pos.robot_coord[0] /= -1000;
		R2Pos.robot_coord[1] /= 1000;
		/*Visual Area*/
		// TIMER_SMT("Total Time:",
			TIMER_SMT("Image Readin:",
			auto [img_colorF, dframeF] = CamFront.read();
			// auto [img_colorB, dframeB] = CamBack.read();
			)
			TIMER_SMT("Batch Load:",
			imgs_batch.clear();
			imgs_batch.emplace_back(img_colorF.clone());
			// imgs_batch.emplace_back(img_colorB.clone());
			)
			TIMER_SMT("task:",
			task(yolo, imgs_batch);)
			TIMER_SMT("BoxesToDetections:", 
			BoxesToDetections(yolo.getObjectss(), detectionsF);
			)
			TIMER_SMT("track:",
			auto tracksF = tracker->track(detectionsF, img_colorF.clone()); //tracking result
			// auto tracksB = tracker->track(detectionsF, img_colorB.clone());
			)
			if constexpr (DETECTION_ON_SHOW){
			TIMER_SMT("PlotTracks:",
				plot_tracks(imgs_batch[0], detectionsF, tracksF, dframeF);
				// plot_tracks(imgs_batch[1], detectionsB, tracksB, dframeB);
				cv::imshow("realsense Front", imgs_batch[0]);
				// cv::imshow("realsense Back", imgs_batch[1]);
				if(cv::waitKey(1) == 27)
					break;
			)}
			// TIMER_SMT("Trans Coords:", 
			auto && dis_coordsF = track_dis_coord(tracksF, dframeF);
			// auto && dis_coordsB = track_dis_coord(tracksB, dframeB);
			/*robot_toward 绕x轴旋转*/
			Tran::tran(dis_coordsF, R2Pos.robot_coord, R2Pos.robot_toward, true);
			// Tran::tran(dis_coordsB, R2Pos.robot_coord, -R2Pos.robot_toward);
			int i = 0;
			for(auto &p: dis_coordsF)
				// if(stageflag == StageFlag::PREPARED)
					checkNewBall(Ball(p.absolute_coord, p.class_id), balls);
			
			printf("\nCoord:{");
			for(const auto &b: dis_coordsF)
				printf("[%d<%f %f %f>]",b.class_id, b.relative_coord[0], b.relative_coord[1], b.relative_coord[2]);
			printf("}\n");
			printf("Balls:{");
			for(const auto &b: balls){
				printf("[%d<%f %f %f>]\n",b.class_id, b.xyz[0], b.xyz[1], b.xyz[2]);
			}
			printf("}\n");
			
			if(frameCounter >= 10 && stageflag==StageFlag::PREPARED)
			{
				stageflag=StageFlag::DECISION;
				frameCounter = 0;
			}
				
			
			// printf("---------------------------------------------------\n");
			// for(auto &p:balls)
			// 	printf("xyz:%f %f %f class_id:%d\n", p.xyz[0], p.xyz[1], p.xyz[2], p.class_id);
			// printf("________________________________________\n");
			// )
			frameCounter ++;
			yolo.reset();
		// )
		ms.message();
	}

	return  0;
}
/*CATCH_Realsense ERRORS*/
catch (const rs2::error & e) 
{
    std::cerr << "RealSense error calling " << e.get_failed_function() << "(" << e.get_failed_args() << "):\n    " << e.what() << std::endl;
    return EXIT_FAILURE;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << std::endl;
    return EXIT_FAILURE;
};