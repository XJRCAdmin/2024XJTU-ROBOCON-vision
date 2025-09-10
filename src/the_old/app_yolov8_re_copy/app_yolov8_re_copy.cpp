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


/*DEBUG or TEST options*/
#define DEBUG_MYTIMER_ON 		1
#define DEBUG_MYTIMER_ON_PRINT 	0
#define DETECTION_ON_SHOW 		0
#define DEBUG_SERIAL_ON 		1
#define DEBUG_SOCKET_ON 		1

/*messager Settings*/
const int RECENT_NUM = 10;
const int SEG_= 20;

/*realsense settings*/
const int	RSW = 640,
			RSH = 480,
			RSFR = 30; // realsense frame rate

/*Personal Header*/
#include "MyTimer.h"
#include "FlexSerial.hpp"
using Serial = FlexSerial::Serial;
#include "headers_new_v/headers.h"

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
	DECISION,
	SEND_COORD_COLOR,
	FETCHED
};
enum class ColorFlag{
	RED,
	PURPLE,
	BLUE
};

int main(int argc, char** argv)try
{
	Realsense2 CamFront;

	//or Realsense2 CamBack("realsense设备的USB串口号");
	trackFlow::trackFlow track_flow(SetParam(), std::string("trtmodel/yolov8m_v3.trt"), std::string("./config"));

	// Serial 
	Serial underpan("/dev/ttyUSB0"), upperlayer("/dev/ttyACM0");
	underpan.receiveAsync();
	upperlayer.receiveAsync();

	// messager
	Messager ms;
	
	// ball infos

	float robot_next_pos[2] = {};
	StageFlag stageflag = StageFlag::PREPARED;
	char charflag = '\0';
	printf("<<<<<<<<<<<<<<<<<<<<<<<while front>>>>>>>>>>>>>>>>>>>>>>>>>\n");
	while(true)
	{
		/*Communicate Area*/
		switch(stageflag)
		{
			case StageFlag::DECISION:
				FigureRobotPath(route, balls, selectRedBall(balls, R2Pos.robot_coord), R2Pos.robot_coord);
				stageflag = StageFlag::SEND_COORD_COLOR;
				printf("StageFlag::DECISION-------------------------->>>>>>>>>>>>>>>>>>>StageFlag::SEND_COORD\n");
				break;
			case StageFlag::SEND_COORD_COLOR:
				Tran::tranXYZ2XY(route.back().xyz, robot_next_pos);
				underpan.send('x', -robot_next_pos[0]*1000, 'y', robot_next_pos[1]*1000,'%');
				upperlayer.send((char)(route.back().class_id == 2 ? SerFlag::IS_RED_BALL:SerFlag::IS_PURPLE_BALL)); 
				stageflag = StageFlag::FETCHED;
				printf("\nroute:-------------------\n");
				for(const auto& r:route)
					printf("[COORD:%f %f COLOR:%c]", r.xyz[0], r.xyz[1], (char)(r.class_id == 2 ? SerFlag::IS_RED_BALL:SerFlag::IS_PURPLE_BALL));
				printf("\nroute:-------------------\n");
				route.pop_back();
				printf("StageFlag::SEND_COORD_COLOR-------------------------->>>>>>>>>>>>>>>>>>>StageFlag::FETCHED\n");
				break;
			case StageFlag::FETCHED:
				printf("\nwait till fetched signal\n");
				if(upperlayer.receiveAsync(charflag)){
					if(route.size())
						stageflag = StageFlag::SEND_COORD_COLOR;
					else
						stageflag = StageFlag::PREPARED;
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
			auto && TrackRes = track_flow.run(img_colorF);
			CoordGenerator CGF;
			CGF.generateRelativeCoordinates(TrackRes[0], dframeF);
			CGF.generateAbsoluteCoordinates(R2Pos, CamFrontInfo);
			auto &CF = CGF.get_result();
			
			// if constexpr (DETECTION_ON_SHOW){
			// TIMER_SMT("PlotTracks:",
			// 	plot_tracks(imgs_batch[0], detectionsF, tracksF, dframeF);
			// 	// plot_tracks(imgs_batch[1], detectionsB, tracksB, dframeB);
			// 	cv::imshow("realsense Front", imgs_batch[0]);
			// 	// cv::imshow("realsense Back", imgs_batch[1]);
			// 	if(cv::waitKey(1) == 27)
			// 		break;
			// )}
			// int i = 0;
			// for(auto &p: dis_coordsF)
			// 	checkNewBall(Ball(p.absolute_coord, p.class_id), balls);
			
			// int has_a_red_ball = 0;
			// printf("Balls:{");
			// for(const auto &b: balls){
			// 	printf("[%d<%f %f %f>]",b.class_id, b.xyz[0], b.xyz[1], b.xyz[2]);
			// 	if(b.class_id == 2){
			// 		has_a_red_ball = 1;
			// 	}
			// }
			// printf("}\n");
			
			if(has_a_red_ball && stageflag==StageFlag::PREPARED)
				stageflag=StageFlag::DECISION,
				has_a_red_ball = 0;
			
			// for(auto &p: dis_coordsB)
			// 	if(stageflag == StageFlag::PREPARED)
			// 		checkNewBall(Ball(p.absolute_coord, p.class_id), balls);

			
			// printf("---------------------------------------------------\n");
			// for(auto &p:balls)
			// 	printf("xyz:%f %f %f class_id:%d\n", p.xyz[0], p.xyz[1], p.xyz[2], p.class_id);
			// printf("________________________________________\n");
			// )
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