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
#define DETECTION_ON_SHOW 		1
#define DEBUG_SERIAL_ON 		1
#define DEBUG_SOCKET_ON 		1

/*messager Settings*/
const int RECENT_NUM = 10;
const int SEG_=20;

/*Personal Header*/
#include "MyTimer.h"
#include "get_depth.h"
#include "rc_convert.h"
#include "convert.h"
#include "FlexSerial.hpp"
#include "asioSock.h"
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
	auto read(){
		rs2::frameset data = pipe.wait_for_frames();
		rs2::frameset aligned_frames = aligned.process(data);
		rs2::frame color = aligned_frames.get_color_frame();
		// rs2::depth_frame dframe = aligned_frames.get_depth_frame();
		// cv::Mat cframe(cv::Size(RSW, RSH), CV_8UC3, (void*)color.get_data());
		return std::make_tuple(cv::Mat(cv::Size(RSW, RSH), CV_8UC3, (void*)color.get_data()), aligned_frames.get_depth_frame());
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
	INFOMATION_COLECTING,
	INFOMATION_COLECTED,
	INPLACE,
	SEND_COLOR_COORD,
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
		PyObject* pModule = PyImport_ImportModule(module); // main.py
		if(pModule == nullptr){
			printf("Python Module %s not found", module);
			exit(1);
		}
		return pModule;
	}
	using pyFunc = PyObject *;
	pyFunc getAttrFunc(pyModule pModule, const char *func)
	{
		PyObject* pFunc = PyObject_GetAttrString(pModule, func);
		if(pFunc == nullptr || PyCallable_Check(pFunc) == 0){
			printf("Python Function %s not found", func);
			exit(1);
		}
		return pFunc;
	}
	// template<typename ...T>
	// auto FuncWrapper(pyFunc pFunc, T... t){
	// 	const char *s=()
	// }
};

int main(int argc, char** argv)try
{
	// config
	std::string model_path = "trtmodel/best_from_roboflow_12_24.trt";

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

	printf("Starting to load Python...\n");
	Python py;
	PyRun_SimpleString("import sys");
	PyRun_SimpleString("sys.path.append('/home/rc/Projects/yolov8/yolov8/python/code')");
	auto pyModule = py.import("CInterface");
	auto py_run = py.getAttrFunc(pyModule, "run");
	auto run_python = [&](std::string input){
		PyObject* pArgs = PyTuple_New(1);
		PyTuple_SetItem(pArgs, 0, Py_BuildValue("s", input.c_str())); 
		PyObject* pReturn = PyObject_CallObject(py_run, pArgs);
		int nResult;
		PyArg_Parse(pReturn, "i", &nResult);
		return nResult;
	};
	printf("Python Loaded\n");

	// realsense camera
	Realsense2 CamFront("设备1的序列号"); //即串口号
	Realsense2 CamBack("设备2的序列号");
	if constexpr(DETECTION_ON_SHOW) cv::namedWindow("realsense", cv::WINDOW_AUTOSIZE);

	// Coordinate Trans
	float camera_coord[3] = {0., 0., 0.}, camera_toward[2] = {0, PI/2};
	/*camera_toward[0]: 绕x轴旋转， camera_toward[1]：绕z轴旋转，角度按照左手螺旋确定正负*/
	Tran converter(camera_coord, camera_toward);

	// Serial 
	Serial underpan("/dev/ttyUSB0"), upperlayer("/dev/ttyACM1");


	// ball infos
	std::vector<Ball> balls;
	std::vector<Ball> ready_balls;

	float robot_next_pos[2] = {};
	StageFlag stageflag = StageFlag::PREPARED;
	ColorFlag colorflag;
	char charflag = '\0';
	float robot_coord[2] = {0., 0.}, robot_toward = 0;
	int ballcoord[3];
	std::vector<int> route;
	while(true)
	{
		/*Communicate Area*/
		switch(stageflag)
		{
			case StageFlag::INFOMATION_COLECTED:
				underpan.send('x', robot_next_pos[0], 'y', robot_next_pos[1],'%');
				FigureRobotPath(route, balls, selectRedBall(balls, robot_coord), robot_coord);
				stageflag = StageFlag::INPLACE;
				break;
			case StageFlag::INPLACE:
				if(upperlayer.receiveAsync(charflag)){
					stageflag = StageFlag::SEND_COLOR_COORD;
					charflag = '\0';
				}
				break;
			case StageFlag::SEND_COLOR_COORD:
				upperlayer.send((char)(balls[route.back()].class_id == 0 ? SerFlag::IS_RED_BALL:SerFlag::IS_PURPLE_BALL));/*color%*/
				stageflag = StageFlag::FETCHED;
				break;
			case StageFlag::FETCHED:
				printf("\nwait till fetched signal\n");
				if(upperlayer.receiveAsync(charflag))
					stageflag = StageFlag::INFOMATION_COLECTED;
				break;
		}
		underpan.receiveNewestAsync(robot_coord[0], robot_coord[1], robot_toward); /*receiveAsync the newest pos of robots*/

		/*Visual Area*/
		// TIMER_SMT("Total Time:",
			TIMER_SMT("Image Readin:",
			auto [img_colorF, dframeF] = CamFront.read();
			auto [img_colorB, dframeB] = CamBack.read();
			)
			TIMER_SMT("Batch Load:",
			imgs_batch.clear();
			imgs_batch.emplace_back(img_colorF.clone());
			imgs_batch.emplace_back(img_colorB.clone());
			)
			TIMER_SMT("task:",
			task(yolo, imgs_batch);)
			TIMER_SMT("BoxesToDetections:", 
			BoxesToDetections(yolo.getObjectss(), detectionsF, detectionsB);
			)
			TIMER_SMT("track:",
			auto tracksF = tracker->track(detectionsF, img_colorF.clone()); //tracking result
			auto tracksB = tracker->track(detectionsF, img_colorF.clone());)
			if constexpr (DETECTION_ON_SHOW){
			TIMER_SMT("PlotTracks:",
				plot_tracks(imgs_batch[0], detectionsF, tracksF, dframeF);
				plot_tracks(imgs_batch[1], detectionsB, tracksB, dframeB);
				cv::imshow("realsense Front", imgs_batch[0]);
				cv::imshow("realsense Back", imgs_batch[1]);
				if(cv::waitKey(1) == 27)
					break;
			)}
			// TIMER_SMT("Trans Coords:", 
			auto && dis_coordsF = track_dis_coord(detectionsF, tracksF, dframeF);
			auto && dis_coordsB = track_dis_coord(detectionsB, tracksB, dframeB);
			/*robot_toward 绕x轴旋转*/
			converter.tran(dis_coordsF, robot_coord, robot_toward);
			converter.tran(dis_coordsB, robot_coord, -robot_toward);
			int i = 0;
			for(auto &p: dis_coordsF)
				if(stageflag == StageFlag::INFOMATION_COLECTING)
					checkNewBall(Ball(p.absolute_coord, p.class_id), balls);
			for(auto &p: dis_coordsB)
				if(stageflag == StageFlag::INFOMATION_COLECTING)
					checkNewBall(Ball(p.absolute_coord, p.class_id), balls);
			// printf("---------------------------------------------------\n");
			// for(auto &p:balls)
			// 	printf("xyz:%f %f %f class_id:%d\n", p.xyz[0], p.xyz[1], p.xyz[2], p.class_id);
			// printf("________________________________________\n");
			// )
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