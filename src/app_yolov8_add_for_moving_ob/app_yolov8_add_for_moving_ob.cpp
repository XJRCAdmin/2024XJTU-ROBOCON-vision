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

// 串口信息格式化
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

// 保护程序所用库
#include <iostream>
#include <string>
#include <fstream>
#include <sstream>

/*DEBUG or TEST options*/
#define DEBUG_MYTIMER_ON 0
#define DEBUG_MYTIMER_ON_PRINT 0
#define DETECTION_ON_SHOW 0
#define DEBUG_SERIAL_ON 1
#define SINGLE_DEBUG_ON 0
#define START_FROM_1ST_AREA 1

// #define SEND_S					1
#define VERIFY_SERIAL 0
#define SAMPLING_MOVING 0
#define SAMPLING_STABLE 0
#define BEGIN_SUCCESS 0

#define NO_BREAK_FLOW 	1
#define RED_FIELD 1
#define DESTINATION_COLOR_INDEX 2 // 0 代表蓝球， 2 代表红球
#define PRE_MATCH 1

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
	SERIAL_CHECK = '&',
	GET_RED_BALL = 'Q',
	ARRIVE_BALL = 'D',
	PUT_RED_BALL = 'W',
	RED_BALL = 'r',
	PURPLE_BALL = 'p',
	RE_OBSERVE_BALL = 'N',
	REACHED = 'T',
	CONFLICT = 'C',
	OPEN_BALLS = 'S',
	UNOPEN_BALLS = 's',
	RETRY = 'x',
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
	BACK_2_SAFE,
	WAIT_TILL_BACK_2_SAFE,
	MOVE_TO_OBSERVE_BUCKET,
	WAIT_TILL_REACHED_OBSERVE_BUCKET_POS,
	OBSERVE_BUCKET,
	DECISION,
	MOVE_2_BUCKET,
	WAIT_FOR_OPPONENT,
	END
};

const std::string STATE_FILE = "state.txt";

void save_state(StageFlag state)
{
	std::ofstream ofs(STATE_FILE);
	ofs << static_cast<int>(state);
	ofs.close();
}

StageFlag load_state()
{
	std::ifstream ifs(STATE_FILE);
	if (!ifs.is_open())
	{
		return StageFlag::PREPARE;
	}
	int state;
	ifs >> state;
	ifs.close();
	return static_cast<StageFlag>(state);
}

int main(int argc, char **argv)
try
{
	//!! 检查传入的参数个数
	if (argc != 2)
	{
		std::cerr << "Usage: " << argv[0] << " <is_protect>" << std::endl;
		return 1;
	}
	// int start_count = std::atoi(argv[1]);
	bool is_protect = false;
	if (std::strcmp(argv[1], "true") == 0 || std::strcmp(argv[1], "1") == 0)
	{
		is_protect = true;
	}
	else if (std::strcmp(argv[1], "false") == 0 || std::strcmp(argv[1], "0") == 0)
	{
		is_protect = false;
	}
	else
	{
		std::cerr << "Invalid value for bool: " << argv[1] << "\n";
		return 1;
	}
	// printf("-------------------------start count is: %d------------------------------\n", start_count);
	printf("-------------------------is_protect is: %d------------------------------\n", is_protect);

	Realsense2::print_camera_serial();
	Realsense2 CamFrontL("244222071048");
	Realsense2 CamFrontR("239122071391");
	Realsense2 CamBack("233622073892");
	trackFlow::trackFlow track_flow(SetParam(), std::string("./trtmodel/yolov8m_7_7.trt"), std::string("./config"), 2);
	Serial underpan("/dev/serial_under"), upperlayer("/dev/serial_upper");
	// std::this_thread::sleep_for(std::chrono::seconds(1));
#if SINGLE_DEBUG_ON == 0
	printf("UNDERPAN CLEAR!\n");
	underpan.receiveAsync(); // clear the lasting information
	printf("UPPERLAYER CLEAR!\n");
	upperlayer.receiveAsync(); // clear the lasting information
#endif
	FieldSpaceSensor::loadFieldInfo(Field);
	DecisionMaker PyDM;
	Messager ms;
	StageFlag stageflag = StageFlag::PREPARE;
	auto &balls = FieldSpaceSensor::groundBalls.List;


	std::string _tmp_input_flag, _tmp_input_str;
	char charflag = '\0';
	std::vector<Ball> route;
	// float 	Y_ = 350, X_ = -500;
	float X_ = 3650, Y_ = 500;
	int frameCounter = 0;
	float robot_next_pos[2];
	char nextBallColor; //!!
	// 车在三区下层
	bool is_down = false;
	int nextBucketIndex = 0;
	std::mutex readInCtrl;
	std::atomic<int> readinFlag = 0;
	std::random_device rd;
	std::mt19937 rand(rd());
	int TotalLoopCounter = 0;

	//!! 6.19 球是边界球
	bool is_boundary = false;

	// 动态看球时间
	// 发送红（蓝）球坐标的时间点，设置看不到球多久后就回到'F'
	auto ob_start = std::chrono::high_resolution_clock::now();
	// 车是否在移动的变量
	bool motionless = true;
	// 发送坐标的时间点,设置发送坐标的频率
	auto send_clock = std::chrono::high_resolution_clock::now();
	// coord convert
	auto CC_under2visual = [&]
	{
#if START_FROM_1ST_AREA == 1
#if RED_FIELD == 1
		float temp[2];
		if constexpr (!SINGLE_DEBUG_ON)
		{
			temp[0] = (R2Pos.robot_coord[1] - X_) / 1000;
			temp[1] = (R2Pos.robot_coord[0] + Y_) / 1000;
		}
		R2Pos.robot_coord[0] = temp[0];
		R2Pos.robot_coord[1] = temp[1];
		R2Pos.robot_toward += PI / 2;
#else
		//!!
		R2Pos.robot_toward -= PI / 2;

		R2Pos.robot_coord[1] = -(R2Pos.robot_coord[1] + 320) / 1000;
		R2Pos.robot_coord[0] = -(R2Pos.robot_coord[0] - 500) / 1000;
		std::swap(R2Pos.robot_coord[0], R2Pos.robot_coord[1]);

		// R2Pos.robot_coord[1] = -(R2Pos.robot_coord[1] + 350) / 1000;
		// R2Pos.robot_coord[0] = -(R2Pos.robot_coord[0] - 500) / 1000;
		// std::swap(R2Pos.robot_coord[0], R2Pos.robot_coord[1]);

		// printf("%f, %f, %f \n", R2Pos.robot_coord[0], R2Pos.robot_coord[1], R2Pos.robot_toward);
#endif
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

	auto CC_visual2under = [&]
	{
#if START_FROM_1ST_AREA == 1
#if RED_FIELD == 1
		float temp[2];
		temp[0] = (robot_next_pos[0] * 1000 + X_);
		temp[1] = (robot_next_pos[1] * 1000 - Y_);
		robot_next_pos[1] = temp[0];
		robot_next_pos[0] = temp[1];
#else
		//!!
		robot_next_pos[1] = -1000 * robot_next_pos[1] + 500;
		robot_next_pos[0] = -1000 * robot_next_pos[0] - 350;
		std::swap(robot_next_pos[0], robot_next_pos[1]);

		// robot_next_pos[1] = -1000 * robot_next_pos[1] + 500;
		// robot_next_pos[0] = -1000 * robot_next_pos[0] - 320;
		// std::swap(robot_next_pos[0], robot_next_pos[1]);

#endif
#else
		robot_next_pos[0] = -(-robot_next_pos[0] * 1000 - X_);
		robot_next_pos[1] = -(robot_next_pos[1] * 1000 - Y_);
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
		send_clock = std::chrono::high_resolution_clock::now();
		motionless = false;
	// robot_next_pos[0] += 350;
	// is_down = true;
#if NO_BREAK_FLOW == 1
		printf("Send UnderPan: %f %f\n", robot_next_pos[0], robot_next_pos[1]);
		printf("Send UpperPan: %c\n", nextBallColor);

		// underpan.send('x', robot_next_pos[0], 'y', robot_next_pos[1], '%');
		char xSign = (robot_next_pos[0] >= 0) ? '+' : '-';
		char ySign = (robot_next_pos[1] >= 0) ? '+' : '-';
		int absX = abs(robot_next_pos[0]);
		int absY = abs(robot_next_pos[1]);
		char buffer[14];
		sprintf(buffer, "x%c%04dy%c%04d%%", xSign, absX, ySign, absY);
		underpan.send(buffer);
		upperlayer.send(nextBallColor);
		
		if (nextBallColor == 'r')
			ob_start = std::chrono::high_resolution_clock::now();
		stageflag = StageFlag::FIGURE_ROUTE;
		// if (is_boundary)
		// 	upperlayer.send('e');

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
			// if (is_boundary)
			// upperlayer.send('e');
			stageflag = StageFlag::OBSERVE_BALL;
			if (nextBallColor == 'r')
				ob_start = std::chrono::high_resolution_clock::now();
		}
		else //
		{
			stageflag = StageFlag::OBSERVE_BALL;
		}
#endif
	};

	auto sendCoord = [&]
	{
#if NO_BREAK_FLOW == 1
		printf("Send UnderPan: %f %f\n", robot_next_pos[0], robot_next_pos[1]);
		char xSign = (robot_next_pos[0] >= 0) ? '+' : '-';
		char ySign = (robot_next_pos[1] >= 0) ? '+' : '-';
		int absX = abs(robot_next_pos[0]);
		int absY = abs(robot_next_pos[1]);
		char buffer[14];
		sprintf(buffer, "x%c%04dy%c%04d%%", xSign, absX, ySign, absY);
		underpan.send(buffer);
		stageflag = StageFlag::FETCH;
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
			{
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

	auto Sampling_Moving = [&]
	{
		auto now = std::chrono::system_clock::now();
		std::time_t now_c = std::chrono::system_clock::to_time_t(now);
		std::tm tm = *std::localtime(&now_c);
		std::stringstream ss;
		ss << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");

		if (stageflag == StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS)
		{
			std::string fileName = std::string("/home/rc/Projects/yolov8/yolov8/src/app_yolov8_add_for_6_7/record/moving/ball/") + ss.str() + "B.jpg";
			cv::imwrite(fileName.c_str(), std::get<0>(CamBack.read()));
		}
		else if (stageflag == StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS)
		// else if (0)
		{
			std::string fileNameL = std::string("/home/rc/Projects/yolov8/yolov8/src/app_yolov8_add_for_6_7/record/moving/bucket/") + ss.str() + "L.jpg";
			cv::imwrite(fileNameL.c_str(), std::get<0>(CamFrontL.read()));
			std::string fileNameR = std::string("/home/rc/Projects/yolov8/yolov8/src/app_yolov8_add_for_6_7/record/moving/bucket/") + ss.str() + "R.jpg";
			cv::imwrite(fileNameR.c_str(), std::get<0>(CamFrontR.read()));
		}
	};

	auto CtrlFunc = [&]
	{
		if (readinFlag)
		{
			printf("trackflow stopped, wait for input[b/B/f/F/g/G/jump]\n");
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
			else if (_tmp_input_flag == "g")
			{
				underpan.send('g');
				stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
			}
			else if (_tmp_input_flag == "G")
			{
				underpan.send('G');
				stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
			}
			else if (_tmp_input_flag == "F")
			{
				underpan.send('F');
				stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
			}
#if NO_BREAK_FLOW == 0
			getchar();
			readinFlag = 0;
			readInCtrl.unlock();
#endif
		}
	};

	auto MainWorkFlow = [&]
	{
		printf("receiveNewest\n");
		R2Pos.robot_coord[0] = 0.f;
		R2Pos.robot_coord[1] = 0.f;
		R2Pos.robot_toward = 0.f;
		underpan.receiveNewest(R2Pos.robot_coord[0], R2Pos.robot_coord[1], R2Pos.robot_toward); /*receiveAsync the newest pos of robots*/
		CC_under2visual();
		printf("robo_position(in visual coord):%f %f(m)\n", R2Pos.robot_coord[0], R2Pos.robot_coord[1]);
		printf("robot_toward: %f \n", R2Pos.robot_toward);
		/*Visual Area*/
		// TIMER_SMT("Total Time:",
		if (stageflag == StageFlag::OBSERVE_BUCKET || stageflag == StageFlag::PREPARE || stageflag == StageFlag::WAIT_FOR_OPPONENT)
		{
			auto &&[img_colorFL, dframeFL] = CamFrontL.read();
			auto &&[img_colorFR, dframeFR] = CamFrontR.read();
			auto &&[TrackResFL, TrackResFR] = track_flow.run(img_colorFL, img_colorFR);
			CoordGenerator CGFL(CamFrontLInfo, D435i_color);
			CGFL.generateRelativeCoordinates(TrackResFL, dframeFL);
			CGFL.generateAbsoluteCoordinates(R2Pos);
			CoordGenerator CGFR(CamFrontRInfo, D435i_color);
			CGFR.generateRelativeCoordinates(TrackResFR, dframeFR);
			CGFR.generateAbsoluteCoordinates(R2Pos);
			FieldSpaceSensor::update(CGFL, CGFR);
			if constexpr (DETECTION_ON_SHOW)
			{
				// TIMER_SMT("PlotTracks:",
				//   plot_tracks(img_colorFL, TrackResFR, CGFL.CoordinFrame, boxText);
				//   cv::imshow("camera Front Left", img_colorFL);
				//   plot_tracks(img_colorFR, TrackResFR, CGFR.CoordinFrame, boxText);
				//   cv::imshow("camera Front Right", img_colorFR);
				//   if (cv::waitKey(1) == 27)
				//   stageflag = StageFlag::END;
				// )
			}
			if constexpr (SAMPLING_STABLE)
			{
				std::string fileNameL = std::string("/home/rc/Projects/yolov8/yolov8/src/app_yolov8_add_for_6_7/record/stable/bucket/") + std::to_string(time(NULL)) + std::to_string(TotalLoopCounter) + "L.jpg";
				cv::imwrite(fileNameL.c_str(), std::get<0>(CamFrontL.read()));
				std::string fileNameR = std::string("/home/rc/Projects/yolov8/yolov8/src/app_yolov8_add_for_6_7/record/stable/bucket/") + std::to_string(time(NULL)) + std::to_string(TotalLoopCounter) + "R.jpg";
				cv::imwrite(fileNameR.c_str(), std::get<0>(CamFrontR.read()));
			}
		}
		if (stageflag == StageFlag::FIGURE_ROUTE || stageflag == StageFlag::OBSERVE_BALL)
		{
			auto &&[img_colorB, dframeB] = CamBack.read();
			auto &&TrackResB = track_flow.run(img_colorB);
			CoordGenerator CGB(CamBackInfo, D435i_color);
			CGB.generateRelativeCoordinates(TrackResB, dframeB);
			CGB.generateAbsoluteCoordinates(R2Pos);
			FieldSpaceSensor::update(CGB);
			if constexpr (DETECTION_ON_SHOW)
			{
				// TIMER_SMT("PlotTracks:",
				//   plot_tracks(img_colorB, TrackResB, CGB.CoordinFrame, boxText);
				// cv::imshow("Field Info", ShowGroundBalls::showGroundBalls(CGB));
				// cv::imshow("camera Back", img_colorB);
				// )
				cv::imshow("Field Info", ShowGroundBalls::showGroundBalls(CGB));
				if (cv::waitKey(1) == 27)
					stageflag = StageFlag::END;
				// )
			}
			if constexpr (SAMPLING_STABLE)
			{
				std::string fileName = std::string("/home/rc/Projects/yolov8/yolov8/src/app_yolov8_add_for_6_7/record/stable/ball/") + std::to_string(time(NULL)) + std::to_string(TotalLoopCounter) + "B.jpg";
				cv::imwrite(fileName.c_str(), std::get<0>(CamBack.read()));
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
	while (!(upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::SERIAL_CHECK))
	{
		printf("%c", charflag);
		CtrlFunc();
		if (stageflag == StageFlag::END)
			return 0;
	}
	upperlayer.send("&");
	printf("Serial Test Success\n");
#endif

	// 启动选项设置
	// if (start_count == 1){
	// 	underpan.send("s");
	// 	while(!(upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::OPEN_BALLS || (SerFlag)charflag == SerFlag::UNOPEN_BALLS))){
	// 		CtrlFunc();
	// 		if(stageflag == StageFlag::END)	return 0;
	// 	}
	// 	if ((SerFlag)charflag == SerFlag::OPEN_BALLS){
	// 		while(!(upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL || (SerFlag)charflag == SerFlag::GET_RED_BALL))){
	// 			CtrlFunc();
	// 			if(stageflag == StageFlag::END)	return 0;
	// 		}
	// 		if ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL){ // N!{
	// 			upperlayer.send(charflag);
	// 			stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
	// 		}
	// 		else if ((SerFlag)charflag == SerFlag::GET_RED_BALL){ // Q!{
	// 			upperlayer.send(charflag);
	// 			stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
	// 		}
	// 	}
	// 	else if ((SerFlag)charflag == SerFlag::UNOPEN_BALLS)
	// 		stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
	// }
	// else {
	// 	if (is_protect){
	// 		stageflag = load_state();
	// 		upperlayer.send('?');
	// 	}
	// 	// 非保护的在f点重启--手动重启
	// 	else
	// 	{
	// 		if constexpr(BEGIN_SUCCESS)
	// 			stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
	// 		else
	// 			stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
	// 	}
	// }

	// 通过【守护】的启动项 
	// while (!(upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::OPEN_BALLS || (SerFlag)charflag == SerFlag::UNOPEN_BALLS)))
	// {
	// 	CtrlFunc();
	// 	if (stageflag == StageFlag::END)
	// 		return 0;
	// }
	// upperlayer.send(charflag);//  S开球 s不开球
	// underpan.send('s');

	if ((SerFlag)charflag == SerFlag::OPEN_BALLS)
	{
		while (!(upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL || (SerFlag)charflag == SerFlag::GET_RED_BALL)))
		{
			CtrlFunc();
			if (stageflag == StageFlag::END)
				return 0;
		}
		upperlayer.send(charflag);
		if ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL)
		{ // 开球失败
			stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
		}
		else if ((SerFlag)charflag == SerFlag::GET_RED_BALL)
		{ // 开球成功
			stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
		}
	}
	else
	{
		stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
	}

	
	printf("Reach 3 area\n");
	int bucketBallNums = 0;
	bool puttingBalls = false;
	//!! bool re_observe = false;
	int gCount = 0;

	//!! 6_7 新增的变量————解决在'f'点看不到球的情况
	int dotCount = 0;
	int OVflag = 0; // out of vision flag : 0——左转30, 1——右转30, 2——回正
	auto start = std::chrono::high_resolution_clock::now();
	auto now = std::chrono::high_resolution_clock::now();
	auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();

	//!! 6.24
	double no_see_ball_time = 0.5;

	//!! 6.26
	float destination_red_ball[2];
	float temp[2] = {0, 0};

	//!! 6.28
	// 循环delay统一变量
	auto loop_start = std::chrono::high_resolution_clock::now();
	auto loop_end = std::chrono::high_resolution_clock::now();
	auto loop_usage = std::chrono::duration_cast<std::chrono::seconds>(loop_end - loop_start).count();

	//!!避障
	bool is_conflict = false;

	// 决策等待时间  7.1
	auto start_waiting = std::chrono::high_resolution_clock::now();
	int max_waiting_time = 8;

	// 预选赛决策
	int predicit_decision[15] = {2, 2, 2, 3, 3, 3, 1, 1, 1, 4, 4, 4, 0, 0, 0};
	int decision_count = 0;

	// 可移动，等待R1
	bool movable = true;
	// 等待R1的时间
	int time4R1 = 5;

	// stageflag = StageFlag::MOVE_2_BUCKET;
	printf("<<<<<<<<<<<<<<<<<<<<<<<while front>>>>>>>>>>>>>>>>>>>>>>>>>\n");
	while (true)
	{
		auto loop_start = std::chrono::high_resolution_clock::now();
		TotalLoopCounter++;
		/*Stage & Communication Area */
		switch (stageflag)
		{
		case StageFlag::PREPARE:
			if (frameCounter == 0)
			{
				frameCounter++;
			}
			if (frameCounter >= 1)
			{
				frameCounter = 0;
				stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
				//!! stageflag = StageFlag::WAIT_TILL_MOVE_2_BALL;
			}
			break;
		case StageFlag::MOVE_2_OBSERVE_BALL:
			// is_down = false;
			if ((upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::GET_RED_BALL))
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
			}
			else
			{
				underpan.send("f");
				stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
				OVflag = 0;
			}
		case StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS:
			if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::REACHED || (SerFlag)charflag == SerFlag::GET_RED_BALL))
			{
				upperlayer.send(charflag);
				if ((SerFlag)charflag == SerFlag::GET_RED_BALL)
				{
					stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
				}
				else
				{
					// 在'f'点观察开始计时
					start = std::chrono::high_resolution_clock::now();
					motionless = true;
					stageflag = StageFlag::OBSERVE_BALL;
				}
			}
			break;
		case StageFlag::OBSERVE_BALL:
			printf("OBSERVE_BALL\n");
			if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::GET_RED_BALL)
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
			}
			else
			{
				frameCounter++;
				if (frameCounter >= 1)
				{
					frameCounter = 0;
					stageflag = StageFlag::FIGURE_ROUTE;
				}
			}
			break;
		case StageFlag::FIGURE_ROUTE:
			printf("FIGURE_ROUTE\n");
			if ((upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::GET_RED_BALL))
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
			}
			else
			{
				FigureRobotPath(route, balls, R2Pos.robot_coord);
				if (route.size() != 0){
					OVflag = 0;
					stageflag = StageFlag::MOVE_2_BALL;
				}
				// 没看到目标球
				else
				{
					if (motionless){
						printf("————————————————MotionLess————————————————\n");
						elapsed = std::chrono::duration<double>(std::chrono::high_resolution_clock::now() - start).count();
						// 看球时间超过上限并且可移动才会换位置到'F','G','g'
						if (elapsed <= no_see_ball_time || !(movable)){ // 设置每次看不到球的时间上限 
							stageflag = StageFlag::FIGURE_ROUTE;
							if (elapsed >= time4R1){
								movable = true;
								stageflag = StageFlag::MOVE_2_BALL;
							}
						}
						else
						{
							if (OVflag % 3 == 0)
							{
								if (OVflag == 6){
									movable = false;
									upperlayer.send('m');
									stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
									OVflag = 0;
								}
								else{
								// printf("Waiting For Confirm to send 'F'[Enter]\n");
								// std::cin >> _tmp_input_flag;
									underpan.send('F');
									// is_down = true;
									stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
									OVflag++;
								}
							}
							else if (OVflag % 3 == 1)
							{
								underpan.send('G');
								stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
								OVflag++;
							}
							else if (OVflag % 3 == 2)
							{
								underpan.send('g');
								// is_down = true;
								stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
								OVflag++;
							}
						}
					}
					else{
						printf("————————————————Motion————————————————\n");
						if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - ob_start).count() 
						>= 3.5){
							underpan.send('F');
							stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
						}
					}
				}
			}
			break;
		case StageFlag::MOVE_2_BALL:
			// @@ 昨晚调试时少了这一个
			printf("MOVE_2_BALL\n");
			if ((upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::GET_RED_BALL))
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
			}
			else{
			//!!! 最好记录一下目标红球的index，在下面比较使用
			destination_red_ball[0] = route.front().x;
			destination_red_ball[1] = route.front().y;
			// printf("%d %f %f\n", route.front().class_id, route.front().x, route.front().y);
#if RED_FIELD == 1
			// cc_visual2under
			destination_red_ball[1] = (destination_red_ball[1] * 1000 - Y_);
			destination_red_ball[0] = (destination_red_ball[0] * 1000 + X_);
			std::swap(destination_red_ball[0], destination_red_ball[1]);
#else
			// cc_visual2under
			destination_red_ball[1] = -1000 * destination_red_ball[1] + 500;
			destination_red_ball[0] = -1000 * destination_red_ball[0] - 320;
			std::swap(destination_red_ball[0], destination_red_ball[1]);
#endif
			if (destination_red_ball[0] <= -5000 || destination_red_ball[0] >= 5300)
			{
				robot_next_pos[0] = route.back().x;
				robot_next_pos[1] = route.back().y;
				nextBallColor = (char)(route.back().class_id == DESTINATION_COLOR_INDEX ? SerFlag::RED_BALL : SerFlag::PURPLE_BALL);
				CC_visual2under();
				if (robot_next_pos[0] <= -5000 + 150 || robot_next_pos[0] >= 5300 - 150)
				{
					is_boundary = false;
					robot_next_pos[0] = destination_red_ball[0];
					robot_next_pos[1] = destination_red_ball[1];
					nextBallColor = (char)(SerFlag::RED_BALL);
				}
			}
			else if (destination_red_ball[1] <= 100 || destination_red_ball[1] >= 3200)
			{
				is_boundary = true;
				robot_next_pos[0] = destination_red_ball[0];
				robot_next_pos[1] = destination_red_ball[1];
				nextBallColor = (char)(SerFlag::RED_BALL);
			}
			else
			{
				is_boundary = false;
				robot_next_pos[0] = route.back().x;
				robot_next_pos[1] = route.back().y;
				nextBallColor = (char)(route.back().class_id == DESTINATION_COLOR_INDEX ? SerFlag::RED_BALL : SerFlag::PURPLE_BALL);
				CC_visual2under();
			}
			OVflag = 0;
			// 2.5
			if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - send_clock).count() 
			>= 2.5)
				sendCoordColor();
			else
				stageflag = StageFlag::FIGURE_ROUTE;
#if NO_BREAK_FLOW == 0 
			getchar();
			readinFlag = 0;
			readInCtrl.unlock();
#endif
			}
			break;
		case StageFlag::WAIT_TILL_MOVE_2_BALL:
			printf("WAIT_TILL_MOVE_2_BALL\n");
			if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::ARRIVE_BALL || (SerFlag)charflag == SerFlag::GET_RED_BALL))
			{
				upperlayer.send(charflag);
				// 在行进过程中就吃入红球
				if ((SerFlag)charflag == SerFlag::GET_RED_BALL)
					stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
				// 到位
				if ((SerFlag)charflag == SerFlag::ARRIVE_BALL)
					if (nextBallColor == 'r')
						stageflag = StageFlag::FETCH;
					else if (nextBallColor == 'p')
					{
						start = std::chrono::high_resolution_clock::now();
						stageflag = StageFlag::OBSERVE_BALL;
					}
			}
			break;
		case StageFlag::FETCH:
			if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL || (SerFlag)charflag == SerFlag::PUT_RED_BALL || (SerFlag)charflag == SerFlag::GET_RED_BALL || (SerFlag)charflag == SerFlag::CONFLICT))
			{
				upperlayer.send(charflag);
				// printf("%d\n", puttingBalls);
				if ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL)
				{
					// upperlayer.send('m');
					if (is_boundary)
						stageflag = StageFlag::BACK_2_SAFE;
					else
					{
						// stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
						underpan.send('F');
						stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
						OVflag = 1;
					}
				}
				else if ((SerFlag)charflag == SerFlag::PUT_RED_BALL && puttingBalls)
				{
					puttingBalls = false;
					stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
				}
				else if ((SerFlag)charflag == SerFlag::GET_RED_BALL && nextBallColor == 'r' && puttingBalls == false)
				{
					if (is_boundary)
					{
						stageflag = StageFlag::BACK_2_SAFE;
						// is_boundary = false;
					}
					else
						stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
				}
				else if ((SerFlag)charflag == SerFlag::CONFLICT && puttingBalls)
				{
					is_conflict = true;
					FieldSpaceSensor::buckets_state[nextBucketIndex][2] = (DESTINATION_COLOR_INDEX == 2 ? 1 : 2); // 三元表达式中后两元的1，2分别表示对方球与我方球
					stageflag = StageFlag::WAIT_TILL_BACK_2_SAFE;
					// stageflag = StageFlag::DECISION;
				}
			}
			break;
		case StageFlag::BACK_2_SAFE:
			printf("BACK_2_SAFE\n");
			underpan.send("o");
			stageflag = StageFlag::WAIT_TILL_BACK_2_SAFE;
			break;
		case StageFlag::WAIT_TILL_BACK_2_SAFE:
			if ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL)
			{
				if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::REACHED)
				{
					upperlayer.send(charflag);
					// stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
					underpan.send('F');
					stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
					OVflag++;
				}
			}
			else if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::REACHED)
			{
				upperlayer.send(charflag);
				if (is_conflict)
				{
					stageflag = StageFlag::DECISION;
				}
				else
					stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
			}
			break;
		case StageFlag::MOVE_TO_OBSERVE_BUCKET:
			printf("MOVE_TO_OBSERVE_BUCKET\n");
			// if (gCount == 0)
			// 	underpan.send("f");
			// else if (gCount == 1)
			// 	underpan.send("f");
			// gCount++;
			underpan.send('f');
			stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS;
			break;
		case StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS:
			// printf("WAIT_TILL_REACHED_OBSERVE_BUCKET_POS\n");
			if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::REACHED)
			{
				upperlayer.send(charflag);
#if PRE_MATCH == 1
				stageflag = StageFlag::MOVE_2_BUCKET;
#else	
				stageflag = StageFlag::OBSERVE_BUCKET;
#endif
			}
			break;
		case StageFlag::OBSERVE_BUCKET:
			printf("OBSERVE_BUCKET\n");
			frameCounter++;
			if (frameCounter >= 1)
			{
				// if (gCount >= 2)
				// {
				// 	gCount = 0;
				// 	stageflag = StageFlag::DECISION;
				// }
				// else
				// 	stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
				// is_conflict = false;
				stageflag = StageFlag::DECISION;
				frameCounter = 0;
			}
			break;
		case StageFlag::DECISION:
			printf("DECISION\n");
			printf("conflict is: %d", is_conflict);
			if (is_conflict == false)
				FieldSpaceSensor::update_bucket_state();
			is_conflict = false;
			nextBucketIndex = PyDM.decide(FieldSpaceSensor::export_bucket_state());
			printf("DECISION RESULT: %d\n", nextBucketIndex);
			if (nextBucketIndex == 5) // 5————等待对手放球
			{
				start_waiting = std::chrono::high_resolution_clock::now();
				bucketBallNums = 0;
				for (int i = 0; i < 5; i++)
					bucketBallNums += FieldSpaceSensor::bucketBalls[i].List.size();
				stageflag = StageFlag::WAIT_FOR_OPPONENT;
			}
			else if (nextBucketIndex == -1) // win or loose
				stageflag = StageFlag::END;
			else
				stageflag = StageFlag::MOVE_2_BUCKET;
			break;
		case StageFlag::MOVE_2_BUCKET:
#if PRE_MATCH == 1
			nextBucketIndex = predicit_decision[decision_count++];
#endif
			printf("MOVE_2_BUCKET\n");
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
			robot_next_pos[0] = Field.bucket_coord[nextBucketIndex][0];
			robot_next_pos[1] = Field.bucket_coord[nextBucketIndex][1] + 0.125;
			CC_visual2under();
			sendCoord();
#if NO_BREAK_FLOW == 0
			getchar();
			readinFlag = 0;
			readInCtrl.unlock();
#endif
			puttingBalls = true;
			break;
		case StageFlag::END:
			return 0;
		case StageFlag::WAIT_FOR_OPPONENT:
		{
			printf("waiting...\n");
			// local variant could just be defined here in closure {}
			if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - start_waiting).count() >= max_waiting_time)
			{
				stageflag = StageFlag::DECISION;
			}

			int t = 0;
			for (int i = 0; i < 5; i++)
				t += FieldSpaceSensor::bucketBalls[i].List.size();
			if (bucketBallNums != t)
			{
				bucketBallNums = t;
				stageflag = StageFlag::DECISION;
			}
		}
		break;
		}
		// 每次循环结束后都判断接收到的是否为Q，如果是Q则下一个状态强制转换
		// if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::GET_RED_BALL);
		// {
		// 	upperlayer.send(charflag);
		// 	stageflag = StageFlag::MOVE_TO_OBSERVE_BUCKET;
		// }
		// )
		if (is_protect)
			save_state(stageflag);
		// if( stageflag != StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS
		//  && stageflag != StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS
		//  && stageflag != StageFlag::FETCH && stageflag != StageFlag::DECISION)
		if (stageflag == StageFlag::FIGURE_ROUTE || stageflag == StageFlag::OBSERVE_BALL || stageflag == StageFlag::OBSERVE_BUCKET 
		|| stageflag == StageFlag::PREPARE || stageflag == StageFlag::WAIT_FOR_OPPONENT)
			MainWorkFlow();
		else if constexpr (SAMPLING_MOVING)
			Sampling_Moving();
		CtrlFunc();
		ms.message();
		if ((SerFlag)charflag == SerFlag::RETRY)
		{
			stageflag = StageFlag::PREPARE;
		}
		while (loop_start + std::chrono::milliseconds(30) > std::chrono::high_resolution_clock::now())
			std::this_thread::sleep_for(std::chrono::milliseconds(2));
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

/*
cd bin; cat /proc/uptime ; sudo ./app_yolov8_add_for_moving_ob 0 | tee ../src/app_yolov8_add_for_moving_ob/`date +%m-%d`.txt ; cat /proc/uptime
*/
// cat /proc/uptime 前后各执行一次，确定程序执行的时间区间，对应dmesg中的串口报错信息时间