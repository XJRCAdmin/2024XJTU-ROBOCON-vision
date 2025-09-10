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
#include <atomic>

/*DEBUG or TEST options*/
#define DEBUG_MYTIMER_ON 		0
#define DEBUG_MYTIMER_ON_PRINT 	0
#define DETECTION_ON_SHOW 		0
#define DEBUG_SERIAL_ON 		0
#define SINGLE_DEBUG_ON         0

/*realsense settings*/
const int	RSW = 640, // realsense frame width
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
	PREPARE,
	FIGURE_ROUTE,
	MOVE_2_BALL,
	FETCH,
	DECISION,
	MOVE_2_BUCKET,
	END
};

enum class ColorFlag:int{
	BLUE = 0,
	PURPLE = 1,
	RED = 2
};

int main(int argc, char** argv)try
{
	Realsense2 CamFront("233622073892");
	Realsense2 CamBack("239122071391");
	trackFlow::trackFlow track_flow(SetParam(), std::string("trtmodel/yolov8m_v3.trt"), std::string("./config"));
	Serial underpan("/dev/ttyUSB1"), upperlayer("/dev/ttyUSB0");
	underpan.receiveAsync(); // clear the lasting information
	upperlayer.receiveAsync(); // clear the lasting information
	FieldSpaceSensor::loadFieldInfo(Field);
	DecisionMaker PyDM;
	Messager ms;

	StageFlag stageflag = StageFlag::PREPARE;

	auto & balls = FieldSpaceSensor::groundBalls.List;
	std::vector<Ball> route;
	float X_ = 3650, Y_ = 500;// Y_ 375+125 再次补偿到框中心的坐标
	int 	frameCounter = 0;
	std::string 	_tmp_input_flag, _tmp_input_str;
	char 	charflag = '\0';
	float 	robot_next_pos[2];
	char 	nextBallColor;
	int 	nextBucketIndex = 0;
	std::mutex readInCtrl;
	std::atomic<int> readinFlag=0;
	// coord convert
	auto 	CC_visual2under = [&]{
		robot_next_pos[0] = -(-robot_next_pos[1]*1000 - Y_);
		robot_next_pos[1] = -(-robot_next_pos[0]*1000 - X_);
	};
	auto 	CC_under2visual = [&]{
		R2Pos.robot_coord[0] = -(-R2Pos.robot_coord[1] + X_) / 1000;
		R2Pos.robot_coord[1] = -(-R2Pos.robot_coord[0] + X_) / 1000;
		// R2Pos.robot_coord[0] = -R2Pos.robot_coord[0];
		// R2Pos.robot_coord[1] = -R2Pos.robot_coord[1];
		// R2Pos.robot_coord[0] += X_;
		// R2Pos.robot_coord[1] += Y_;
		// R2Pos.robot_coord[0] /= -1000;
		// R2Pos.robot_coord[1] /= 1000;
	};
	// CtrlThread
	std::thread([&]{
		while(true)
		{
			readInCtrl.lock();
			printf("F!\n");
			std::getline(std::cin, _tmp_input_flag);
			printf("Getted:%s\n", _tmp_input_flag.c_str());
			readinFlag = 1;
		}
	}).detach();
	auto 	sendCoordColor = [&]{
		printf("Press Enter to Continue");while(!readinFlag);
		do{
			printf("Send UnderPan: %f %f\n", robot_next_pos[0], robot_next_pos[1]);
			printf("Send UpperPan: %c\n", nextBallColor);
			printf("Waiting For Confirm[y/r/else]\n");
			std::cin >> _tmp_input_flag;
			if(_tmp_input_flag == "r")
			{
				scanf("%f %f", &robot_next_pos[0], &robot_next_pos[1]);
				std::cin >> _tmp_input_str;
				nextBallColor = _tmp_input_str[0];
			}
		}while(_tmp_input_flag == "r");
		if(_tmp_input_flag == "y")
		{
			underpan.send('x', robot_next_pos[0], 'y', robot_next_pos[1],'%');
			upperlayer.send(nextBallColor);
		}else // reset to PREPARE
			stageflag = StageFlag::PREPARE;
	};

	auto sendCoord = [&]
	{
		printf("Press Enter to Continue");while(!readinFlag);
		do{
			printf("Send UnderPan: %f %f\n", robot_next_pos[0], robot_next_pos[1]);
			printf("Waiting For Confirm[y/r/else]\n");
			std::cin >> _tmp_input_flag;
			if(_tmp_input_flag == "r")
				scanf("%f %f", &robot_next_pos[0], &robot_next_pos[1]);
		}while(_tmp_input_flag == "r");
		if(_tmp_input_flag == "y")
			underpan.send('x', robot_next_pos[0], 'y', robot_next_pos[1],'%');
		else
			stageflag = StageFlag::PREPARE;
	};
	
	auto CtrlFunc = [&]{
		if(readinFlag){
			printf("trackflow stopped, wait for input[b/B/f/g/jump]\n");
			std::cin >> _tmp_input_flag;
			if(_tmp_input_flag == "b")
			{
				printf("input next coord[2] and ball color\n");
				scanf("%f %f", &robot_next_pos[0], &robot_next_pos[1]);
				std::cin >> _tmp_input_str;
				nextBallColor = _tmp_input_str[0];
				sendCoordColor();
				stageflag = StageFlag::FETCH;
			}else if(_tmp_input_flag == "B")
			{
				printf("input next Bucket index\n");
				scanf("%d", &nextBucketIndex);
				robot_next_pos[0] = Field.bucket_coord[nextBucketIndex][0];
				robot_next_pos[1] = Field.bucket_coord[nextBucketIndex][1] + 0.125;
				CC_visual2under();
				sendCoord();
				stageflag = StageFlag::FETCH;
			}else if(_tmp_input_flag == "g")
				underpan.send('g');
			else if(_tmp_input_flag == "f")
				underpan.send('f');
			else if(_tmp_input_flag == "jump")
			{
				int _t_int;
				scanf("%d", &_t_int);
				stageflag = (StageFlag)_t_int;
			}
			getchar();
			readinFlag = 0;
			readInCtrl.unlock();
		}
	};

	auto MainWorkFlow = [&]{
		underpan.receiveNewest(R2Pos.robot_coord[0], R2Pos.robot_coord[1], R2Pos.robot_toward); /*receiveAsync the newest pos of robots*/
		CC_under2visual();
		printf("robo_position(in visual coord):%f %f(m)\n", R2Pos.robot_coord[0], R2Pos.robot_coord[1]);
		printf("robot_toward: %f \n", R2Pos.robot_toward);
		/*Visual Area*/
		// TIMER_SMT("Total Time:",
			TIMER_SMT("Image Readin:",
			auto &&[img_colorF, dframeF] = CamFront.read();
			auto &&[img_colorB, dframeB] = CamBack.read();
			)
			auto &&[TrackResF, TrackResB] = track_flow.run(img_colorF, img_colorB);
			// 更改CoordGenerator 参数为const & 格式并在初始化列表中初始化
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
					exit(0) ;
			)}
			FieldSpaceSensor::update(CGF, CGB);

			/*Debug Area*/
			printf("ground:{");
			for(const auto &b: FieldSpaceSensor::groundBalls.List)
				printf("[{%d}%d<%f %f %f>(m)]",b.track_id, b.class_id, b.x, b.y, b.z);
			printf("}\n");
			for(int i = 0; i < 5; i++)
			{
				printf("bucket[%d]:{", i);
				for(const auto &b: FieldSpaceSensor::bucketBalls[i].List)
					printf("[{%d}%d<%f %f %f>(m)]",b.track_id, b.class_id, b.x, b.y, b.z);
				printf("}\n");
			}
	};
	printf("<<<<<<<<<<<<<<<<<<<<<<<while front>>>>>>>>>>>>>>>>>>>>>>>>>\n");
	while(true)
	{
		/*Stage & Communication Area */
		switch(stageflag)
		{
			case StageFlag::PREPARE:
				if(frameCounter == 0)
				{
					FieldSpaceSensor::clear();
					route.clear();
				}
				frameCounter ++;
				if(frameCounter >= 3){
					frameCounter = 0;
					stageflag = StageFlag::FIGURE_ROUTE;
				}
				break;
			case StageFlag::FIGURE_ROUTE:
				FigureRobotPath(route, balls, selectRedBall(balls, R2Pos.robot_coord), R2Pos.robot_coord);
				if(route.size() != 0)
					stageflag = StageFlag::MOVE_2_BALL;
				break;
			case StageFlag::MOVE_2_BALL:
				robot_next_pos[0] = route.back().x;
				robot_next_pos[1] = route.back().y;
				nextBallColor = (char)(route.back().class_id == 2 ? SerFlag::IS_RED_BALL : SerFlag::IS_PURPLE_BALL);
				CC_visual2under();
				sendCoordColor();
				getchar();
				readinFlag = 0;
				readInCtrl.unlock();
				break;
			case StageFlag::FETCH:
				printf("\nwait till fetched signal\n");
				if(upperlayer.receiveAsync(charflag))
					if(nextBallColor == 'r')
						stageflag = StageFlag::DECISION;
					else if(nextBallColor == 'p')
						stageflag = StageFlag::FIGURE_ROUTE;
				break;
			case StageFlag::DECISION:
				nextBucketIndex = PyDM.decide(FieldSpaceSensor::export_bucket_state());
				printf("DECISION RESULT: %d\n", nextBucketIndex);
				if(nextBucketIndex == -1) // win or loose
					stageflag = StageFlag::END;
				else 
					stageflag = StageFlag::MOVE_2_BUCKET;
				break;
			case StageFlag::MOVE_2_BUCKET:
				robot_next_pos[0] = Field.bucket_coord[nextBucketIndex][0];
				robot_next_pos[1] = Field.bucket_coord[nextBucketIndex][1] + 0.125;
				CC_visual2under();
				sendCoord();
				getchar();
				readinFlag = 0;
				readInCtrl.unlock();
				break;
			case StageFlag::END:
				return 0;
		}
		// )
		MainWorkFlow();
		CtrlFunc();
		ms.message();
	}
	
	return 0;
}
/*CATCH_Realsense EXCEPTIONS*/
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