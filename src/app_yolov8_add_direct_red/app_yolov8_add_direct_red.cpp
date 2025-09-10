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

/*DEBUG or TEST options*/
#define DEBUG_MYTIMER_ON 		0
#define DEBUG_MYTIMER_ON_PRINT 	0
#define DETECTION_ON_SHOW 		0
#define DEBUG_SERIAL_ON 		1
#define SINGLE_DEBUG_ON 		0
#define NO_BREAK_FLOW 			0
#define START_FROM_1ST			1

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

// （+ 表示到位，#表示抓到球，%表示放球完成）
enum class SerFlag : char
{
	IS_RED_BALL 	= 'r',
	IS_PURPLE_BALL 	= 'p',
	IS_IN_PLACE 	= '+',
	GOT_THE_BALL 	= '#',
	PLACED_THE_BALL = '%',
	NEXT_IS_BUCKET 	= 't',
	NEXT_IS_BALL 	= 'q',
	RE_OBSERVE_BALL = 'N',
	SERIAL_CHECK 	= '&'
};

enum class StageFlag
{
	PREPARE,
	MOVE_2_OBSERVE_BALL,
	// WAIT_TILL_REACHED_OBSERVE_BALL_POS,
	OBSERVE_BALL,
	FIGURE_ROUTE,
	MOVE_2_BALL,
	MOVE_2_PURPLE_BALL, 
    MOVE_2_RED_BALL, 
	FETCH,
	MOVE_TO_OBSERVE_BUCKET,
	// WAIT_TILL_REACHED_OBSERVE_BUCKET_POS,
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
	Realsense2 CamFront("233622073892");
	Realsense2 CamBack("239122071391");
	trackFlow::trackFlow track_flow(SetParam(), std::string("./trtmodel/yolov8m_5_9.trt"), std::string("./config"));
	Serial underpan("/dev/ttyUSB1",115200U), upperlayer("/dev/ttyUSB0");
	std::this_thread::sleep_for(std::chrono::seconds(1));
	underpan.receiveAsync();   // clear the lasting information
	upperlayer.receiveAsync(); // clear the lasting information
	std::this_thread::sleep_for(std::chrono::seconds(1));
	// Serial Test;
	upperlayer.send("k");
	if (upperlayer.receive() == "&")
		printf("Serial Test Success\n");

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
	// coord convert

	auto CC_visual2under = [&]
	{
#if START_FROM_1ST == 1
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
#if START_FROM_1ST == 1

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
				std::cin >> _tmp_input_str;
				nextBallColor = _tmp_input_str[0];
			}
		} while (_tmp_input_flag == "r");
		if (_tmp_input_flag == "y")
		{
			underpan.send('x', robot_next_pos[0], 'y', robot_next_pos[1], '%');
			upperlayer.send(nextBallColor);
			stageflag = StageFlag::FETCH;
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
			if (_tmp_input_flag == "r")
				scanf("%f %f", &robot_next_pos[0], &robot_next_pos[1]);
		} while (_tmp_input_flag == "r");
		if (_tmp_input_flag == "y")
		{
			underpan.send('x', robot_next_pos[0], 'y', robot_next_pos[1], '%');
			// stageflag = StageFlag::FETCH;
			stageflag = StageFlag::OBSERVE_BALL;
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
			else if (_tmp_input_flag == "g")
				underpan.send('g');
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
			auto &&[img_colorF, dframeF] = CamFront.read();
			auto &&TrackResF = track_flow.run(img_colorF);
			CoordGenerator CGF(CamFrontInfo, D435i);
			CGF.generateRelativeCoordinates(TrackResF, dframeF);
			CGF.generateAbsoluteCoordinates(R2Pos);
			FieldSpaceSensor::update(CGF);
			if constexpr (DETECTION_ON_SHOW)
			{
				TIMER_SMT("PlotTracks:",
						  plot_tracks(img_colorF, TrackResF, CGF.CoordinFrame, boxText);
						  cv::imshow("camera Front", img_colorF);
						  
						  if (cv::waitKey(1) == 27)
							  stageflag = StageFlag::END;)
			}
		}
		if (stageflag == StageFlag::OBSERVE_BALL || stageflag == StageFlag::PREPARE)
		{
			auto &&[img_colorB, dframeB] = CamBack.read();
			auto &&TrackResB = track_flow.run(img_colorB);
			CoordGenerator CGB(CamBackInfo, D435i);
			CGB.generateRelativeCoordinates(TrackResB, dframeB);
			CGB.generateAbsoluteCoordinates(R2Pos);
			FieldSpaceSensor::update(CGB);
			if constexpr (DETECTION_ON_SHOW)
			{
				TIMER_SMT("PlotTracks:",
						  plot_tracks(img_colorB, TrackResB, CGB.CoordinFrame, boxText);
						  cv::imshow("Field Info", ShowGroundBalls::showGroundBalls(CGB));
						  cv::imshow("camera Back", img_colorB);
						  if (cv::waitKey(1) == 27)
							  stageflag = StageFlag::END;)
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
	int bucketBallNums = 0;
	bool puttingBalls = false;
	int gCount = 0;
	printf("<<<<<<<<<<<<<<<<<<<<<<<while front>>>>>>>>>>>>>>>>>>>>>>>>>\n");
	while (true)
	{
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
			//upperlayer.receive(charflag);
			printf("MOVE_2_OBSERVE_BALL\n");
			stageflag = StageFlag::OBSERVE_BALL;
		case StageFlag::OBSERVE_BALL:
			frameCounter++;
			if (frameCounter >= 3)
			{
				frameCounter = 0;
				stageflag = StageFlag::FIGURE_ROUTE;
			}
			printf("OBSERVE_BALL\n");
			break;
		case StageFlag::FIGURE_ROUTE:
            printf("FIGURE_ROUTE\n");
            FigureRobotPath(route, balls, R2Pos.robot_coord);
            if (!route.empty())
            {
                if (route.back().class_id == 2) // 紫色球
                    stageflag = StageFlag::MOVE_2_PURPLE_BALL;
                else if (route.back().class_id == 1) // 红色球
                    stageflag = StageFlag::MOVE_2_RED_BALL;
            }
            else
                stageflag = StageFlag::OBSERVE_BALL;
            break;
		// case StageFlag::FIGURE_ROUTE:
		// 	printf("FIGURE_ROUTE\n");
		// 	FigureRobotPath(route, balls, R2Pos.robot_coord);
		// 	if (route.size() != 0)
		// 		stageflag = StageFlag::MOVE_2_BALL;
		// 	else
		// 		stageflag = StageFlag::OBSERVE_BALL;
		// 	break;
		// case StageFlag::MOVE_2_BALL:
		// 	robot_next_pos[0] = route.back().x;
		// 	robot_next_pos[1] = route.back().y;
		// 	nextBallColor = (char)(route.back().class_id == 2 ? SerFlag::IS_RED_BALL : SerFlag::IS_PURPLE_BALL);
		// 	if (nextBallColor = 'p')
		// 		sendCoord();
		// 	else
		// 		sendCoordColor();
		// 	CC_visual2under();
		// 	sendCoordColor();
		// 	getchar();
		// 	readinFlag = 0;
		// 	readInCtrl.unlock();
		// 	break;
		case StageFlag::MOVE_2_PURPLE_BALL: // 新增处理紫色球
            robot_next_pos[0] = route.back().x;
            robot_next_pos[1] = route.back().y;
            CC_visual2under();
            sendCoord();
            stageflag = StageFlag::FETCH;
            break;
        case StageFlag::MOVE_2_RED_BALL: // 新增处理红色球
            robot_next_pos[0] = route.back().x;
            robot_next_pos[1] = route.back().y;
            nextBallColor = (char)SerFlag::IS_RED_BALL;
            CC_visual2under();
            sendCoordColor();
            stageflag = StageFlag::FETCH;
            break;
		case StageFlag::FETCH:
			printf("\nwait till fetched signal\n");
			if (upperlayer.receiveAsync(charflag))
			{
				if (charflag == (char)SerFlag::RE_OBSERVE_BALL)
					stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
				else if (puttingBalls)
				{
					puttingBalls = false;
					stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
				}
				else if (nextBallColor == 'r')
					stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
				else if (nextBallColor == 'p')
					stageflag = StageFlag::OBSERVE_BALL;
			}
			break;
		case StageFlag::MOVE_TO_OBSERVE_BUCKET:
			if (gCount == 0)
				underpan.send("g");
			else if (gCount == 1)
				underpan.send("G"); // [TODO]
			// upperlayer.receive(charflag); // WAIT TILL OBSERVED
			gCount++;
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
		// if (stageflag != StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS && stageflag != StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS)
		MainWorkFlow();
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
