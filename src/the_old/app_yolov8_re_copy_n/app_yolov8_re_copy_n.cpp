#include <cmath>
#include <tuple>
#include <librealsense2/rs.hpp> // Include RealSense Cross Platform API
#include <opencv2/opencv.hpp>   // Include OpenCV API
#include <opencv2/imgproc.hpp>
#include "yolo.h"				// yolov8 plugin
#include "yolov8.h"
#include "logger.cpp"
#include "BoTSORT.h"			// tracker's Algorithmn
#include "Python.h"				// python to run Deep Learning 
#include <chrono>
#include <thread>
#include <mutex>

/*DEBUG or TEST options*/
#define DEBUG_MYTIMER_ON 		0
#define DEBUG_MYTIMER_ON_PRINT 	0
#define DETECTION_ON_SHOW 		0
#define DEBUG_SERIAL_ON 		1

/*realsense settings*/
const int	RSW = 640,
			RSH = 480,
			RSFR = 30; // realsense frame rate

/*Personal Header*/
#include "FlexSerial.hpp"
using Serial = FlexSerial::Serial;
#include "headers/headers.h"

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
	SEND_COORD_COLOR,
	FETCHED,
	DECISION
};
enum class ColorFlag{
	RED,
	PURPLE,
	BLUE
};

int main(int argc, char** argv)try
{
	rs2::context                          ctx;
	std::vector<std::string>              serials;
    for (auto&& dev : ctx.query_devices()){
        serials.push_back(dev.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER));
		std::cout<<serials.back()<<std::endl;
	}
	
	Realsense2 CamFront("233622073892");
	Realsense2 CamBack("239122071391");

	trackFlow::trackFlow track_flow(SetParam(), std::string("trtmodel/yolov8m_v3.trt"), std::string("./config"));

	Serial underpan("/dev/ttyUSB1"), upperlayer("/dev/ttyUSB0");
	underpan.receiveAsync();
	upperlayer.receiveAsync();

	DecisionMaker PyDM;
	// messager
	Messager ms;
	
	FieldSpaceSensor::loadFieldInfo(Field);

	// ball infos
	StageFlag stageflag = StageFlag::PREPARED;
	char charflag = '\0';
	auto &balls = FieldSpaceSensor::groundBalls.List;
	std::vector<Ball> route;
	printf("<<<<<<<<<<<<<<<<<<<<<<<while front>>>>>>>>>>>>>>>>>>>>>>>>>\n");
	float X_ = 3650, Y_ = 375;
	char mmmmm;
	float a, b;
	int frameCounter = 0;
	float robot_next_pos[2];
	int decideRES = 0;
	std::mutex thread_lck;
	while(true)
	{
		std::this_thread::sleep_for(std::chrono::milliseconds(200));
		std::lock_guard<std::mutex> lck_guard(thread_lck);
		/*Stage & Communication Area */
		switch(stageflag)
		{
			case StageFlag::PREPARED:
				frameCounter ++;
				if(route.size() > 0 && frameCounter >= 10){
					stageflag = StageFlag::SEND_COORD_COLOR;
					frameCounter = 0;
				}
				break;
			case StageFlag::SEND_COORD_COLOR:
				robot_next_pos[0] = route.back().x;
				robot_next_pos[1] = route.back().y;
				printf("Send UnderPan: %f %f\n", -(-robot_next_pos[0]*1000 - X_), -(robot_next_pos[1]*1000 - Y_));
				printf("Send UpperPan: %c\n",(char)(route.back().class_id == 2 ? SerFlag::IS_RED_BALL:SerFlag::IS_PURPLE_BALL));
				printf("Waiting For Confirm\n");
				mmmmm = getchar();
				if(mmmmm == 'y')
				{
					underpan.send('x', -(-robot_next_pos[0]*1000 - X_), 'y', -(robot_next_pos[1]*1000 - Y_),'%');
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
					underpan.send('x', -(-a*1000 - X_), 'y', -(b*1000 - Y_),'%');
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
			case StageFlag::DECISION:
				decideRES = PyDM.decide(FieldSpaceSensor::export_bucket_state());
				printf("+++++++++++++++++++++++++++++++++++\n");
				printf("DECISION RESULT: %d\n", decideRES);
				robot_next_pos[0] = Field.bucket_coord[decideRES][0];
				robot_next_pos[1] = Field.bucket_coord[decideRES][1];
				printf("Send UnderPan: %f %f\n", -robot_next_pos[0]*1000 - X_, robot_next_pos[1]*1000 - Y_);
				std::cin >> mmmmm;
				underpan.send('x', -robot_next_pos[0]*1000 - X_, 'y', robot_next_pos[1]*1000 - Y_,'%');
				break;
		}
		underpan.receiveNewest(R2Pos.robot_coord[0], R2Pos.robot_coord[1], R2Pos.robot_toward); /*receiveAsync the newest pos of robots*/
		R2Pos.robot_coord[0] = -R2Pos.robot_coord[0];
		R2Pos.robot_coord[1] = -R2Pos.robot_coord[1];
		R2Pos.robot_coord[0] += X_;
		R2Pos.robot_coord[1] += Y_;
		R2Pos.robot_coord[0] /= -1000;
		R2Pos.robot_coord[1] /= 1000;
		R2Pos.robot_toward += PI;
		
		printf("%f %f\n", R2Pos.robot_coord[0], R2Pos.robot_coord[1]);
		/*Visual Area*/
		// TIMER_SMT("Total Time:",
			TIMER_SMT("Image Readin:",
			auto &&[img_colorF, dframeF] = CamFront.read();
			auto &&[img_colorB, dframeB] = CamBack.read();
			)
			auto &&[TrackResF, TrackResB] = track_flow.run(img_colorF, img_colorB);
			CoordGenerator CGF(CamFrontInfo, D435i);
			CGF.generateRelativeCoordinates(TrackResF, dframeF);
			CGF.generateAbsoluteCoordinates(R2Pos);
			CoordGenerator CGB(CamBackInfo, D435i);
			CGB.generateRelativeCoordinates(TrackResB, dframeB);
			CGB.generateAbsoluteCoordinates(R2Pos);
			
			if constexpr (DETECTION_ON_SHOW){
			TIMER_SMT("PlotTracks:",
				plot_tracks(img_colorF, TrackResF, CGF.CoordinFrame, boxText);
				cv::imshow("camera Front", img_colorF);
				plot_tracks(img_colorB, TrackResB, CGB.CoordinFrame, boxText);
				cv::imshow("camera Back", img_colorB);
				if(cv::waitKey(1) == 27)
					break;
			)}
			FieldSpaceSensor::update(CGF, CGB);

			/*Debug Area*/
			printf("ground:{");
			for(const auto &b: FieldSpaceSensor::groundBalls.List)
				printf("[{%d}%d<%f %f %f>]",b.track_id, b.class_id, b.x, b.y, b.z);
			printf("}\n");
			printf("buckt[0]:{");
			for(const auto &b: FieldSpaceSensor::bucketBalls[0].List)
				printf("[{%d}%d<%f %f %f>]",b.track_id, b.class_id, b.x, b.y, b.z);
			printf("}\n");
			printf("buckt[1]:{");
			for(const auto &b: FieldSpaceSensor::bucketBalls[1].List){
				printf("[{%d}%d<%f %f %f>]",b.track_id, b.class_id, b.x, b.y, b.z);
			}
			printf("}\n");

			/*PathPlanning*/
			FigureRobotPath(route, balls, selectRedBall(balls, R2Pos.robot_coord), R2Pos.robot_coord);
		// )
		ms.message();
	}

	return 0;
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