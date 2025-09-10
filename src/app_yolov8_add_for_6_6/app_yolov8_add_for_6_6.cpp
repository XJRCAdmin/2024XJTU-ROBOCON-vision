#include <cmath>
#include <tuple>
#include <librealsense2/rs.hpp> // Include RealSense Cross Platform API
#include <opencv2/opencv.hpp>	// Include OpenCV API
#include <opencv2/imgproc.hpp>
#include "yolo.h" // yolov8 plugin
#include "yolov8.h"
#include "logger.cpp"
#include "BoTSORT.h" // tracker's Algorithmn
#include "Python.h"	 // python to run Deep Learning
#include <chrono>
#include <thread>
#include <mutex>
#include <atomic>

#include <stdio.h>
#include <stdlib.h>
#include <math.h>


/*DEBUG or TEST options*/
#define DEBUG_MYTIMER_ON 		0
#define DEBUG_MYTIMER_ON_PRINT 	0
#define DETECTION_ON_SHOW 		0
#define DEBUG_SERIAL_ON 		1
#define SINGLE_DEBUG_ON 		0
#define NO_BREAK_FLOW 			0
#define START_FROM_1ST_AREA		1
#define SEND_S					1
#define VERIFY_SERIAL			1


/*realsense settings*/
const int RSW = 640,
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
	initParameters.input_output_names = {"images", "output0"};
	initParameters.conf_thresh = 0.6f;
	initParameters.iou_thresh = 0.45f;
	initParameters.save_path = "";
	return initParameters;
}

/// （+ 表示到位，#表示抓到球，%表示放球完成）
enum class SerFlag : char
{
	SERIAL_CHECK 	= '&',
	GET_RED_BALL    = 'Q',
	ARRIVE_BALL		= 'D',
	PUT_RED_BALL 	= 'W',
	RED_BALL 		= 'r',
	PURPLE_BALL 	= 'p',
	RE_OBSERVE_BALL = 'N',
	REACHED			= 'T'
};

enum class StageFlag
{
	PREPARE,
	MOVE_2_OBSERVE_BALL,
	WAIT_TILL_REACHED_OBSERVE_BALL_POS,
	OBSERVE_BALL,
	FIGURE_ROUTE,
	MOVE_2_BALL,
	WAIT_TILL_MOVE_2_BALL,
	FETCH,
	MOVE_TO_OBSERVE_BUCKET,
	WAIT_TILL_REACHED_OBSERVE_BUCKET_POS,
	OBSERVE_BUCKET,
	DECISION,
	MOVE_2_BUCKET,
	WAIT_FOR_OPPONENT,
	END
};

enum class ColorFlag
{
	RED,
	PURPLE,
	BLUE
};

int main(int argc, char **argv)
try
{
	Realsense2::print_camera_serial();
	Realsense2 CamFrontL("233622073892");
	Realsense2 CamFrontR("239122071391");
	Realsense2 CamBack("244222071048");
	trackFlow::trackFlow track_flow(SetParam(), std::string("./trtmodel/yolov8m_5_18.trt"), std::string("./config"), 2);
	Serial underpan("/dev/ttyUSB0"), upperlayer("/dev/ttyUSB1");
	std::this_thread::sleep_for(std::chrono::seconds(1));
	underpan.receiveAsync();   // clear the lasting information
	upperlayer.receiveAsync(); // clear the lasting information

	FieldSpaceSensor::loadFieldInfo(Field);
	DecisionMaker PyDM;
	Messager ms;

	StageFlag stageflag = StageFlag::PREPARE;

	auto &balls = FieldSpaceSensor::groundBalls.List;
	std::string _tmp_input_flag, _tmp_input_str;
	char 		charflag = '\0';
	std::vector<Ball> route;
	float 	X_ = 3650, Y_ = 500;
	int 	frameCounter = 0;
	float 	robot_next_pos[2];
	char 	nextBallColor;
	int 	nextBucketIndex = 0;
	std::mutex 			readInCtrl;
	std::atomic<int> 	readinFlag = 0;
	std::random_device 	rd;
	std::mt19937 		rand(rd());

	// coord convert
	auto CC_visual2under = [&]
	{
#if START_FROM_1ST_AREA == 1
		float temp[2];
		temp[0] = (robot_next_pos[0] * 1000 + X_);
		temp[1] = (robot_next_pos[1] * 1000 - Y_);
		robot_next_pos[1] = temp[0];
		robot_next_pos[0] = temp[1];
#else
		robot_next_pos[0] = -(-robot_next_pos[0]*1000 - X_);
		robot_next_pos[1] = -(robot_next_pos[1]*1000 - Y_);
#endif
	};
	
	auto CC_under2visual = [&]
	{
#if START_FROM_1ST_AREA == 1

		float temp[2];
		temp[0] = (R2Pos.robot_coord[1] - X_) / 1000;
		temp[1] = (R2Pos.robot_coord[0] + Y_) / 1000;
		R2Pos.robot_coord[0] = temp[0];
		R2Pos.robot_coord[1] = temp[1];
		R2Pos.robot_toward += PI / 2;
#else
		R2Pos.robot_coord[0] = -R2Pos.robot_coord[0];
		R2Pos.robot_coord[1] = -R2Pos.robot_coord[1];
		R2Pos.robot_coord[0] += X_;
		R2Pos.robot_coord[1] += Y_;
		R2Pos.robot_coord[0] /= -1000;
		R2Pos.robot_coord[1] /= 1000;
		// R2Pos.robot_toward += PI;
#endif
	};
// CtrlThread
#if NO_BREAK_FLOW == 0
	std::thread([&]
				{
		while(true)
		{
			readInCtrl.lock();
			printf("F!\n");
			std::getline(std::cin, _tmp_input_flag);
			if(_tmp_input_flag == "exit\n" || _tmp_input_flag == "exit"){
				stageflag = StageFlag::END;
				return ;
			}
			printf("Getted:%s\n", _tmp_input_flag.c_str());
			readinFlag = 1;
		} })
		.detach();
#endif
	
	auto sendCoordColor = [&]
	{
#if NO_BREAK_FLOW == 1
		printf("Send UnderPan: %f %f\n", robot_next_pos[0], robot_next_pos[1]);
		printf("Send UpperPan: %c\n", nextBallColor);
		underpan.send('x', robot_next_pos[0], 'y', robot_next_pos[1], '%');
		upperlayer.send(nextBallColor);
#else
		printf("Press Enter to Continue");
		while (!readinFlag)
			;
		do
		{
			printf("Send UnderPan: %f %f\n", robot_next_pos[0], robot_next_pos[1]);
			printf("Send UpperPan: %c\n", nextBallColor);
			printf("Waiting For Confirm[y/r/else]\n");
			std::cin >> _tmp_input_flag;
			if (_tmp_input_flag == "r")
			{
				scanf("%f %f", &robot_next_pos[0], &robot_next_pos[1]);
				CC_visual2under();
				std::cin >> _tmp_input_str;
				nextBallColor = _tmp_input_str[0];
			}
		} while (_tmp_input_flag == "r");
		if (_tmp_input_flag == "y")
		{
			char xSign = (robot_next_pos[0] >= 0) ? '+' : '-';
  			char ySign = (robot_next_pos[1] >= 0) ? '+' : '-';
    		int absX = abs(robot_next_pos[0]);
    		int absY = abs(robot_next_pos[1]);
			char buffer[14];
    		sprintf(buffer, "x%c%04dy%c%04d%%", xSign, absX, ySign, absY);
			underpan.send(buffer);

			
			upperlayer.send(nextBallColor);
			stageflag = StageFlag::WAIT_TILL_MOVE_2_BALL;
		}
		else // reset to PREPARE
			stageflag = StageFlag::OBSERVE_BALL;
#endif
	};

	auto sendCoord = [&]
	{
#if NO_BREAK_FLOW == 1
		printf("Send UnderPan: %f %f\n", robot_next_pos[0], robot_next_pos[1]);
		underpan.send('x', robot_next_pos[0], 'y', robot_next_pos[1], '%');
#else
		printf("Press Enter to Continue");
		while (!readinFlag)
			;
		do
		{
			printf("Send UnderPan: %f %f\n", robot_next_pos[0], robot_next_pos[1]);
			printf("Waiting For Confirm[y/r/else]\n");
			std::cin >> _tmp_input_flag;
			if (_tmp_input_flag == "r"){
				scanf("%f %f", &robot_next_pos[0], &robot_next_pos[1]);
				CC_visual2under();
			}
		} while (_tmp_input_flag == "r");
		if (_tmp_input_flag == "y")
		{

			char xSign = (robot_next_pos[0] >= 0) ? '+' : '-';
  			char ySign = (robot_next_pos[1] >= 0) ? '+' : '-';
    		int absX = abs(robot_next_pos[0]);
    		int absY = abs(robot_next_pos[1]);
			char buffer[14];
    		sprintf(buffer, "x%c%04dy%c%04d%%", xSign, absX, ySign, absY);
			underpan.send(buffer);

			// char xflag = '+';
			// char yflag = '+';
			// if(robot_next_pos[0] < 0)
			// 	char xflag = '-';
			// if(robot_next_pos[1] < 0)
			// 	char yflag = '-';


			// if(robot_next_pos[0] < 0)
			// 	{
			// 	robot_next_pos[0] = abs(robot_next_pos[0]);
			// 	if(robot_next_pos[1] < 1000)
			// 		underpan.send('x', xflag, '0',robot_next_pos[0],'y', yflag, '0', robot_next_pos[1],'%');
			// 	else
			// 		underpan.send('x', xflag, '0',robot_next_pos[0],'y', yflag, robot_next_pos[1],'%');
			// 	}
			// else
			// {
			// 	if(robot_next_pos[1] < 1000)
			// 		underpan.send('x', xflag, robot_next_pos[0],'y', yflag, '0', robot_next_pos[1],'%');
			// 	else
			// 		underpan.send('x', xflag, robot_next_pos[0],'y', yflag, robot_next_pos[1],'%');
			// }
			stageflag = StageFlag::FETCH;
		}
		else
			stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
#endif
	};

	auto CtrlFunc = [&]
	{
		if (readinFlag)
		{
			printf("trackflow stopped, wait for input[b/B/f/g/jump]\n");
			std::cin >> _tmp_input_flag;
			if (_tmp_input_flag == "b")
			{
				printf("input next coord[2] and ball color\n");
				scanf("%f %f", &robot_next_pos[0], &robot_next_pos[1]);
				std::cin >> _tmp_input_str;
				nextBallColor = _tmp_input_str[0];
				sendCoordColor();
				stageflag = StageFlag::FETCH;
			}
			else if (_tmp_input_flag == "B")
			{
				printf("input next Bucket index\n");
				scanf("%d", &nextBucketIndex);
				robot_next_pos[0] = Field.bucket_coord[nextBucketIndex][0];
				robot_next_pos[1] = Field.bucket_coord[nextBucketIndex][1] + 0.125;
				CC_visual2under();
				sendCoord();
				stageflag = StageFlag::FETCH;
			}
			else if (_tmp_input_flag == "f")
				underpan.send('f');
			else if (_tmp_input_flag == "jump")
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

	auto MainWorkFlow = [&]
	{
		printf("receiveNewest\n");
		underpan.receiveNewest(R2Pos.robot_coord[0], R2Pos.robot_coord[1], R2Pos.robot_toward); /*receiveAsync the newest pos of robots*/
		CC_under2visual();
		printf("robo_position(in visual coord):%f %f(m)\n", R2Pos.robot_coord[0], R2Pos.robot_coord[1]);
		printf("robot_toward: %f \n", R2Pos.robot_toward);
		/*Visual Area*/
		// TIMER_SMT("Total Time:",
		if (stageflag == StageFlag::OBSERVE_BUCKET || stageflag == StageFlag::PREPARE)
		{
			auto &&[img_colorFL, dframeFL] = CamFrontL.read();
			auto &&[img_colorFR, dframeFR] = CamFrontR.read();
			auto &&[TrackResFL, TrackResFR] = track_flow.run(img_colorFL, img_colorFR);
			CoordGenerator CGFL(CamFrontLInfo, D435i);
			CGFL.generateRelativeCoordinates(TrackResFL, dframeFL);
			CGFL.generateAbsoluteCoordinates(R2Pos);
			CoordGenerator CGFR(CamFrontRInfo, D435i);
			CGFR.generateRelativeCoordinates(TrackResFR, dframeFR);
			CGFR.generateAbsoluteCoordinates(R2Pos);
			FieldSpaceSensor::update(CGFL, CGFR);
			if constexpr (DETECTION_ON_SHOW)
			{
				TIMER_SMT("PlotTracks:",
				//   plot_tracks(img_colorFL, TrackResFR, CGFL.CoordinFrame, boxText);
				//   cv::imshow("camera Front Left", img_colorFL);
				//   plot_tracks(img_colorFR, TrackResFR, CGFR.CoordinFrame, boxText);
				//   cv::imshow("camera Front Right", img_colorFR);
				//   if (cv::waitKey(1) == 27)
				//   stageflag = StageFlag::END;
				)
			}
		}
		if (stageflag == StageFlag::OBSERVE_BALL)
		{
			auto &&[img_colorB, dframeB] = CamBack.read();
			auto &&TrackResB = track_flow.run(img_colorB);
			CoordGenerator CGB(CamBackInfo, D435i);
			CGB.generateRelativeCoordinates(TrackResB, dframeB);
			CGB.generateAbsoluteCoordinates(R2Pos);
			FieldSpaceSensor::update(CGB);
			if constexpr (DETECTION_ON_SHOW)
			{
				// TIMER_SMT("PlotTracks:",
				// 		  plot_tracks(img_colorB, TrackResB, CGB.CoordinFrame, boxText);
				// 		  cv::imshow("Field Info", ShowGroundBalls::showGroundBalls(CGB));
				// 		  cv::imshow("camera Back", img_colorB);
				// )
				cv::imshow("Field Info", ShowGroundBalls::showGroundBalls(CGB));
				if (cv::waitKey(1) == 27)
					stageflag = StageFlag::END;
				// )
			}
		}

		/*Debug Area*/
		printf("ground:{");
		for (const auto &b : FieldSpaceSensor::groundBalls.List)
			printf("[{%d}%d<%f %f %f>(m)]", b.track_id, b.class_id, b.x, b.y, b.z);
		printf("}\n");
		for (int i = 0; i < 5; i++)
		{
			printf("bucket[%d]:{", i);
			for (const auto &b : FieldSpaceSensor::bucketBalls[i].List)
				printf("[{%d}%d<%f %f %f>(m)]", b.track_id, b.class_id, b.x, b.y, b.z);
			printf("}\n");
		}
	};
	std::this_thread::sleep_for(std::chrono::seconds(1));
	// Serial Test
	#if VERIFY_SERIAL == 1
	upperlayer.send("k");
	while(!(upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::SERIAL_CHECK))
	{
		CtrlFunc();
		if(stageflag == StageFlag::END)	return 0;
	}
	printf("Serial Test Success\n");
	#endif
	#if SEND_S == 1
	underpan.send("s");
	underpan.send('f');
	while(!(upperlayer.receiveAsync(charflag))){
		CtrlFunc();
		if(stageflag == StageFlag::END)	return 0;
	}
	
	if ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL) // N!
	{
		upperlayer.send(charflag);
		stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
	}
	else if ((SerFlag)charflag == SerFlag::GET_RED_BALL) // Q!
	{
		upperlayer.send(charflag);
		stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS;
	}
	else 
		stageflag = StageFlag::END;

	#endif

	printf("Reach 3 area\n");
	int bucketBallNums = 0;
	bool puttingBalls = false;
	bool re_observe = false;
	int gCount = 0;
	int TotalLoopCounter = 0;
	int dotCount = 1;
	printf("<<<<<<<<<<<<<<<<<<<<<<<while front>>>>>>>>>>>>>>>>>>>>>>>>>\n");
	while (true)
	{
		TotalLoopCounter ++;
		/*Stage & Communication Area */
		switch (stageflag)
		{
		case StageFlag::PREPARE:
			if (frameCounter == 0)
			{
				FieldSpaceSensor::clear();
				route.clear();
			}
			frameCounter++;
			if (frameCounter >= 3)
			{
				frameCounter = 0;
				stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
			}
			break;
		case StageFlag::MOVE_2_OBSERVE_BALL:
			underpan.send("f");
			stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
		case StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS:
			if(upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::REACHED)
				stageflag = StageFlag::OBSERVE_BALL;
			break;	
		case StageFlag::OBSERVE_BALL:
			frameCounter++;
			if (frameCounter >= 3)
			{
				frameCounter = 0;
				// stageflag = StageFlag::MOVE_2_BALL;
				stageflag = StageFlag::FIGURE_ROUTE;
			}
			printf("OBSERVE_BALL\n");
			break;
		case StageFlag::FIGURE_ROUTE:
			printf("FIGURE_ROUTE\n");
			FigureRobotPath(route, balls, R2Pos.robot_coord);
			if (route.size() != 0)
				stageflag = StageFlag::MOVE_2_BALL;
			else{
				if(re_observe == true)
				{
					upperlayer.send('m');
					stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
					re_observe = false;
				}
				else 
					stageflag = StageFlag::OBSERVE_BALL;
			}
			break;
		case StageFlag::MOVE_2_BALL:
			robot_next_pos[0] = route.back().x;
			robot_next_pos[1] = route.back().y;
			nextBallColor = (char)(route.back().class_id == 2 ? SerFlag::RED_BALL : SerFlag::PURPLE_BALL);
			CC_visual2under();
			sendCoordColor();
			getchar();
			readinFlag = 0;
			readInCtrl.unlock();
			break;
		case StageFlag::WAIT_TILL_MOVE_2_BALL:
			if(upperlayer.receiveAsync(charflag))
			{
				// 到位
				if((SerFlag)charflag == SerFlag::ARRIVE_BALL)
					if(nextBallColor == 'r')
						stageflag = StageFlag::FETCH;
					else if(nextBallColor == 'p')
						stageflag = StageFlag::OBSERVE_BALL;
				// 在行进过程中就吃入红球
				else if((SerFlag)charflag == SerFlag::GET_RED_BALL)
					stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
			}
			break;
		case StageFlag::FETCH:
			// 等待上层发送看球信息

			// while (true) {
			// 	std::cout << "\r                         " << std::flush;
			// 	std::cout << "\rwaiting for upperlayer";
			// 	for (int i = 0; i < dotCount; ++i) {
			// 		std::cout << ".";
			// 	}
			// 	std::cout << std::flush;
			// 	dotCount = (dotCount % 3) + 1;
			// 	std::this_thread::sleep_for(std::chrono::milliseconds(500));
			// }


			if (upperlayer.receiveAsync(charflag))
			{
				if ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL)
				{
					re_observe = true;
					stageflag = StageFlag::OBSERVE_BALL;
				}
				else if((SerFlag)charflag == SerFlag::PUT_RED_BALL && puttingBalls)
				{
					puttingBalls = false;
					stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
				}
				else if((SerFlag)charflag == SerFlag::GET_RED_BALL && nextBallColor == 'r')
					stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
			}
			break;
		case StageFlag::MOVE_TO_OBSERVE_BUCKET:
			if (gCount == 0)
				underpan.send("f");
			else if (gCount == 1)
				underpan.send("f");
			gCount++;
			stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS;
			break;
		case StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS:
			if(upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::REACHED)
				stageflag = StageFlag::OBSERVE_BUCKET;
			break;
		case StageFlag::OBSERVE_BUCKET:
			frameCounter++;
			if (frameCounter >= 3)
			{
				if (gCount >= 2)
				{
					gCount = 0;
					stageflag = StageFlag::DECISION;
				}
				else
					stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
				frameCounter = 0;
			}
			break;
		case StageFlag::DECISION:
			nextBucketIndex = PyDM.decide(FieldSpaceSensor::export_bucket_state());
			printf("DECISION RESULT: %d\n", nextBucketIndex);
			if (nextBucketIndex == 5)
			{
				bucketBallNums = 0;
				for (int i = 0; i < 5; i++)
					bucketBallNums += FieldSpaceSensor::bucketBalls->List.size();
				stageflag = StageFlag::WAIT_FOR_OPPONENT;
			}
			else if (nextBucketIndex == -1) // win or loose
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
			puttingBalls = true;
			break;
		case StageFlag::END:
			return 0;
		case StageFlag::WAIT_FOR_OPPONENT:
		{
			printf("waiting...\n");
			// local variant could just be defined here in closure {}
			int t = 0;
			for (int i = 0; i < 5; i++)
				t += FieldSpaceSensor::bucketBalls->List.size();
			if (bucketBallNums != t)
			{
				bucketBallNums = t;
				stageflag = StageFlag::DECISION;
			}
		}
		break;
		}
		// )

		if( stageflag != StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS
		 && stageflag != StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS
		 && stageflag != StageFlag::FETCH)
			MainWorkFlow();
		else{
			if(stageflag == StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS){
				std::string fileName = std::string("/home/rc/Projects/yolov8/yolov8/src/app_yolov8_add_test_test/record/ball/")
					+ std::to_string(time(NULL)) + std::to_string(TotalLoopCounter) + "B.jpg";
				cv::imwrite(fileName.c_str(), std::get<0>(CamBack.read()));
			}
			else if(stageflag == StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS){
				std::string fileNameL = std::string("/home/rc/Projects/yolov8/yolov8/src/app_yolov8_add_for_6_6/record/bucket/")
					+ std::to_string(time(NULL)) + std::to_string(TotalLoopCounter) + "L.jpg";
				cv::imwrite(fileNameL.c_str(), std::get<0>(CamFrontL.read()));
				std::string fileNameR = std::string("/home/rc/Projects/yolov8/yolov8/src/app_yolov8_add_for_6_6/record/bucket/")
					+ std::to_string(time(NULL)) + std::to_string(TotalLoopCounter) + "R.jpg";
				cv::imwrite(fileNameR.c_str(), std::get<0>(CamFrontR.read()));
			}
		}
		CtrlFunc();
		ms.message();
	}

	return 0;
}
/*CATCH_Realsense EXCEPTIONS*/
catch (const rs2::error &e)
{
	std::cerr << "RealSense error calling " << e.get_failed_function() << "(" << e.get_failed_args() << "):\n    " << e.what() << std::endl;
	return EXIT_FAILURE;
}
catch (const std::exception &e)
{
	std::cerr << e.what() << std::endl;
	return EXIT_FAILURE;
};
