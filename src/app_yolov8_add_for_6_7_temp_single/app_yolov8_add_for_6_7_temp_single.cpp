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

// #define BEGIN_SUCCESS 0
#define SAMPLING_MOVING 0
#define SAMPLING_STABLE 0
#define NO_BREAK_FLOW 1

//!! 启动前检查以下三个宏
#define RED_FIELD 1
#define DESTINATION_COLOR_INDEX 1 // 0 代表蓝球， 2 代表红球
#define PRE_MATCH 0

/*realsense settings*/
const int RSW = 640,
		  RSH = 480,
		  RSFR = 30; // realsense frpame rate

// 预选赛固定决策顺序
#if RED_FIELD == 1
// 红区顺序
const int predicit_decision[] = {2, 2, 2, 3, 3, 3, 1, 1, 1, 0, 0, 0, 4, 4, 4};
#else
// 蓝区顺序
const int predicit_decision[] = {2, 2, 2, 3, 3, 3, 1, 1, 1, 4, 4, 4, 0, 0, 0};
#endif
// 测量框点顺序
// const int predicit_decision[] = {0, 1, 2, 3, 4, 0, 1, 2, 3, 4, 0, 1, 2, 3, 4};

// 红区坐标转换中间量
const float X_ = 3650, Y_ = 500;
// 静止时最大看球时间
const int no_see_ball_time = 0.4;

// 等待对手放球最长时间，根据敌我放球速度差距可能调整
// 给决策留1秒
const int max_waiting_time = 4;

// 以下两个值将于7月7日至8日调参
//  移动时最大看球时间
const int no_see_ball_time_motion = 4;
// 发送坐标的最短时间间隔
const int send_gap = 3;
// 等待R1发球时间
const int time4R1 = 3.5;

// 是否需要决策等待
bool wait_opponent = true;

// 技能挑战赛框点
const float box_coord[2] = {5000.0, 2350.0};

void CC_visual2under(float robot_next_pos[2]);
void CC_under2visual();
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
	initParameters.conf_thresh = 0.5f;
	initParameters.iou_thresh = 0.45f;
	initParameters.save_path = "";
	return initParameters;
}

/// （+ 表示到位，#表示抓到球，%表示放球完成）
enum class SerFlag : char
{
	SERIAL_CHECK = '&',
	GET_RED_BALL = 'Q',
	SCAN_RED_BALL = 'L',
	PUT_RED_BALL = 'W',
	BACK_SAFE = 'O',
	RED_BALL = 'r',
	CONFLICT = 'C',
	PURPLE_BALL = 'p',
	ARRIVE_BALL = 'D',
	RE_OBSERVE_BALL = 'N',
	REACHED = 'T',
	OPEN_BALLS = 'S',
	UNOPEN_BALLS = 's',
	RETRY = 'x'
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
	WAIT_GET_RED_BALL,
	NO_GET_BACK_2_SAFE,
	GET_RED_BACK_2_SAFE,
	WAIT_TILL_NO_GET_BACK_2_SAFE,
	WAIT_TILL_GET_RED_BACK_2_SAFE,
	MOVE_2_OBSERVE_BUCKET,
	WAIT_TILL_REACHED_OBSERVE_BUCKET_POS,
	OBSERVE_BUCKET,
	DECISION,
	MOVE_2_BUCKET,
	WAIT_TILL_CONFLICT,
	WAIT_FOR_OPPONENT,
	END,

	GO_2_R1_TRAN_BALL,
	WAIT_TILL_R1_TRAN_BALL,
	WAIT_R1_TRAN_BALL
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
	trackFlow::trackFlow track_flow(SetParam(), std::string("./trtmodel/yolov8m_7_10_best.trt"), std::string("./config"), 2);
	Serial underpan("/dev/serial_under"), upperlayer("/dev/serial_upper");

	FieldSpaceSensor::loadFieldInfo(Field);
	DecisionMaker PyDM;
	Messager ms;
	auto &balls = FieldSpaceSensor::groundBalls.List;
	StageFlag stageflag = StageFlag::PREPARE;

	std::string _tmp_input_flag, _tmp_input_str;
	char charflag = '\0';
	std::vector<Ball> route;
	// float 	Y_ = 350, X_ = -500;
	int frameCounter = 0;
	float robot_next_pos[2];
	char nextBallColor; //!!
	// 车在三区下层
	// bool is_down = false;
	int nextBucketIndex = 0;
	std::mutex readInCtrl;
	std::atomic<int> readinFlag = 0;
	int TotalLoopCounter = 0;
	// std::random_device rd;
	// std::mt19937 rand(rd());

	// 下一个球是边界球
	bool is_boundary = false;

	// 动态看球时间
	// 发送红（蓝）球坐标的时间点，设置看不到球多久后就回到'F'
	auto ob_start = std::chrono::high_resolution_clock::now();
	// 车是否在移动的变量
	bool motionless = true;
	// 发送坐标的时间点,设置发送坐标的频率
	auto send_clock = std::chrono::high_resolution_clock::now();

	// 比赛开始时间
	auto match_begin = std::chrono::high_resolution_clock::now();

	auto wait_start = std::chrono::high_resolution_clock::now();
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
		// if (is_boundary)
		// 	upperlayer.send('e');
		motionless = false;
		ob_start = std::chrono::high_resolution_clock::now();
		stageflag = StageFlag::FIGURE_ROUTE;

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
				CC_visual2under(robot_next_pos);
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
			// stageflag = StageFlag::WAIT_TILL_MOVE_2_BALL;
			ob_start = std::chrono::high_resolution_clock::now();
			stageflag = StageFlag::FIGURE_ROUTE;
		}
		else //
			stageflag = StageFlag::OBSERVE_BALL;
#endif
	};

	auto sendCoord = [&]
	{
#if NO_BREAK_FLOW == 1
		printf("Send UnderPan: %f %f\n", robot_next_pos[0], robot_next_pos[1]);
		// underpan.send('x', robot_next_pos[0], 'y', robot_next_pos[1], '%');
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
				CC_visual2under(robot_next_pos);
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
			stageflag = StageFlag::FETCH;
		}
		else
			stageflag = StageFlag::WAIT_GET_RED_BALL;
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
				CC_visual2under(robot_next_pos);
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
		if (std::abs(R2Pos.robot_toward - 100) <= 0.1)
			charflag = (char)SerFlag::RETRY;
		CC_under2visual();
		printf("robo_position(in visual coord):%f %f(m)\n", R2Pos.robot_coord[0], R2Pos.robot_coord[1]);
		printf("robot_toward: %f \n", R2Pos.robot_toward);
		/*Visual Area*/
		// TIMER_SMT("Total Time:",
		if (stageflag == StageFlag::OBSERVE_BUCKET || stageflag == StageFlag::WAIT_FOR_OPPONENT || stageflag == StageFlag::PREPARE)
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
		if (stageflag == StageFlag::OBSERVE_BALL || stageflag == StageFlag::FIGURE_ROUTE)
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
				// cv::imshow("Field Info", ShowGroundBalls::showGroundBalls(CGB));
				// if (cv::waitKey(1) == 27)
				// 	stageflag = StageFlag::END;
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

	// 启动选项设置
	// if (start_count == 1){
	// 	underpan.send("s");
	// 	while(!(upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::OPEN_BALLS || (SerFlag)charflag == SerFlag::UNOPEN_BALLS))){
	// 		CtrlFunc();
	// 		if(stageflag == StageFlag::END)	return 0;
	// 	}
	// 	if ((SerFlag)charflag == SerFlag::OPEN_BALLS){
	// 		while(!(upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL || (SerFlag)charflag == SerFlag::SCAN_RED_BALL))){
	// 			CtrlFunc();
	// 			if(stageflag == StageFlag::END)	return 0;
	// 		}
	// 		if ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL){ // N!{
	// 			upperlayer.send(charflag);
	// 			stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
	// 		}
	// 		else if ((SerFlag)charflag == SerFlag::SCAN_RED_BALL){ // Q!{
	// 			upperlayer.send(charflag);
	// 			stageflag = StageFlag::WAIT_GET_RED_BALL;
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
	// 			stageflag = StageFlag::WAIT_GET_RED_BALL;
	// 		else
	// 			stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
	// 	}
	// }

	// printf("Reach 3 area\n");
	// 框中球总数
	int bucketBallNums = 0;
	// 是否正在放球
	bool puttingBalls = false;
	// Out of Vision flag : 0——去'F'点, 1——右转, 2——左转
	int OVflag = 0;
	// 统计观察时间
	auto start = std::chrono::high_resolution_clock::now();
	auto now = std::chrono::high_resolution_clock::now();
	auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();
	// 在底盘坐标系中，目标红球的坐标值
	float destination_red_ball[2];
	// 统一循环用时，等价于FSM的clock
	auto loop_start = std::chrono::high_resolution_clock::now();
	// 避障标志
	bool is_conflict = false;
	// 决策等待时间
	auto start_waiting = std::chrono::high_resolution_clock::now();
	// 预选赛“伪决策”次数
	int decision_count = 0;
	// 在f点能否去取球
	bool movable = true;

	while (true)
	{
		auto loop_start = std::chrono::high_resolution_clock::now();
		printf("Total_time is : \t %f\n", (float)std::chrono::duration_cast<std::chrono::milliseconds>(loop_start - match_begin).count() / 1000);
		TotalLoopCounter++;
		/*Stage & Communication Area */
		switch (stageflag)
		{
		case StageFlag::PREPARE:
		{
			printf("————————————————————PREPARE————————————————————\n");
			_tmp_input_flag = "";
			_tmp_input_str = "";
			charflag = '\0';
			route.clear();
			frameCounter = 0;

			robot_next_pos[0] = 0.0;
			robot_next_pos[1] = 0.0;
			nextBallColor = '\0';
			nextBucketIndex = 0;
			// TotalLoopCounter = 0;
			is_boundary = false;

			bucketBallNums = 0;
			puttingBalls = false;
			// Out of Vision flag : 0——去'F'点, 1——右转, 2——左转
			OVflag = 0;
			start = std::chrono::high_resolution_clock::now();
			now = std::chrono::high_resolution_clock::now();
			elapsed = std::chrono::duration_cast<std::chrono::seconds>(now - start).count();

			destination_red_ball[0] = 0;
			destination_red_ball[1] = 0;

			loop_start = std::chrono::high_resolution_clock::now();

			is_conflict = false;
			start_waiting = std::chrono::high_resolution_clock::now();
			// decision_count = 0;

			movable = true;
			// clear the lasting information
			underpan.receiveAsync();
			printf("UNDERPAN CLEAR!\n");
			upperlayer.receiveAsync();
			printf("UPPERLAYER CLEAR!\n");
			printf("————————————————————ALL VARIABLE WERE CLEARED————————————————————\n");
			printf("————————————————————WAIT FOR UNDERPAN SEND s/S————————————————————\n");
			// 通过【守护】的启动项
			while (!(upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::OPEN_BALLS || (SerFlag)charflag == SerFlag::UNOPEN_BALLS)))
			{
				CtrlFunc();
				if (stageflag == StageFlag::END)
					return 0;
			}
			upperlayer.send(charflag);
			underpan.send('s');
			stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
			//!! observe_ball
			if (TotalLoopCounter == 1)
				match_begin = std::chrono::high_resolution_clock::now();
			// if ((SerFlag)charflag == SerFlag::OPEN_BALLS)
			// {
			// 	while (!(upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL || (SerFlag)charflag == SerFlag::SCAN_RED_BALL || (SerFlag)charflag == SerFlag::RETRY)))
			// 	{
			// 		// 在上三区的中途出意外，需要重试
			// 		underpan.receiveNewest(R2Pos.robot_coord[0], R2Pos.robot_coord[1], R2Pos.robot_toward); /*receiveAsync the newest pos of robots*/
			// 		if (R2Pos.robot_toward == 100)
			// 		{
			// 			charflag = (char)SerFlag::RETRY;
			// 			break;
			// 		}
			// 		CtrlFunc();
			// 		if (stageflag == StageFlag::END)
			// 			return 0;
			// 	}
			// 	// 重试
			// 	if ((SerFlag)charflag != SerFlag::RETRY)
			// 		upperlayer.send(charflag);
			// 	if ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL)
			// 	{ // 开球失败
			// 		stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
			// 	}
			// 	else if ((SerFlag)charflag == SerFlag::SCAN_RED_BALL)
			// 	{ // 开球成功
			// 		stageflag = StageFlag::WAIT_GET_RED_BALL;
			// 	}
			// }
			// else if ((SerFlag)charflag == SerFlag::UNOPEN_BALLS)
			// {
			// 	stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
			// }
		}
		break;

		case StageFlag::MOVE_2_OBSERVE_BALL:
			// is_down = false;
			if ((upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::SCAN_RED_BALL))
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::WAIT_GET_RED_BALL;
			}

			else
			{
				underpan.send("F");
				stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
				// OVflag = 0;
			}
			break;
		case StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS:
			if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::REACHED || (SerFlag)charflag == SerFlag::SCAN_RED_BALL))
			{
				upperlayer.send(charflag);
				if ((SerFlag)charflag == SerFlag::SCAN_RED_BALL)
				{
					stageflag = StageFlag::WAIT_GET_RED_BALL;
				}
				else
				{
					// 在'f''F''G''g'点观察开始计时
					// start = std::chrono::high_resolution_clock::now();
					// motionless = true;
					//!!!
					stageflag = StageFlag::OBSERVE_BALL;
					// stageflag = StageFlag::FIGURE_ROUTE;
				}
			}
			break;
		case StageFlag::OBSERVE_BALL:
			printf("OBSERVE_BALL\n");
			if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::SCAN_RED_BALL)
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::WAIT_GET_RED_BALL;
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
			printf("OBSERVE_BALL\n");
			break;
			// 看不到球发g/G
		case StageFlag::FIGURE_ROUTE:
			printf("FIGURE_ROUTE\n");
			if ((upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::SCAN_RED_BALL))
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::WAIT_GET_RED_BALL;
			}
			else
			{
				FigureRobotPath(route, balls, R2Pos.robot_coord);
				if (route.size() != 0)
				{
					// OVflag = 0;
					stageflag = StageFlag::MOVE_2_BALL;
				}
				else
				{
					printf("————————————————Motion————————————————\n");
					if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - ob_start).count() >= no_see_ball_time_motion)
					{
						underpan.send('F');
						stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
					}
				}
			}
			break;
		case StageFlag::MOVE_2_BALL:
			printf("MOVE_2_BALL\n");
			if ((upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::SCAN_RED_BALL))
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::WAIT_GET_RED_BALL;
			}
			else
			{
				if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() -
																	 send_clock)
						.count() >= send_gap * 1.5){
					//!!! 最好记录一下目标红球的index，在下面比较使用
					destination_red_ball[0] = route.front().x;
					destination_red_ball[1] = route.front().y;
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
					// if ((destination_red_ball[0] <= -5000 || destination_red_ball[0] >= 5300) && !motionless)
					// {
					// 	robot_next_pos[0] = route.back().x;
					// 	robot_next_pos[1] = route.back().y;
					// 	nextBallColor = (char)(route.back().class_id == DESTINATION_COLOR_INDEX ? SerFlag::RED_BALL : SerFlag::PURPLE_BALL);
					// 	CC_visual2under();
					// 	if (robot_next_pos[0] <= -5000 + 150 || robot_next_pos[0] >= 5300 - 150)
					// 	{
					// 		is_boundary = false;
					// 		robot_next_pos[0] = destination_red_ball[0];
					// 		robot_next_pos[1] = destination_red_ball[1];
					// 		nextBallColor = (char)(SerFlag::RED_BALL);
					// 	}
					// }
					robot_next_pos[0] = destination_red_ball[0];
					robot_next_pos[1] = destination_red_ball[1];
					sendCoordColor();
				}
				else
					stageflag = StageFlag::FIGURE_ROUTE;

// 					//!! 蓝区的左右边界需要调试确定，与底盘保持一致
// 					if ((destination_red_ball[1] <= 50 || destination_red_ball[1] >= 3200) && destination_red_ball[0] < 5050 && destination_red_ball[0] > -5100)
// 					{
// 						is_boundary = true;
// 						// 检查路径中下一个球的位置是否为边界紫球
// 						robot_next_pos[0] = route.back().x;
// 						robot_next_pos[1] = route.back().y;
// 						nextBallColor = (char)(route.back().class_id == DESTINATION_COLOR_INDEX ? SerFlag::RED_BALL : SerFlag::PURPLE_BALL);
// 						CC_visual2under(robot_next_pos);
// 						if (nextBallColor == (char)SerFlag::PURPLE_BALL && (robot_next_pos[1] >= 200 && robot_next_pos[1] <= 3050))
// 							is_boundary = false;
// 						else if (nextBallColor == (char)SerFlag::PURPLE_BALL)
// 						{
// 							robot_next_pos[0] = destination_red_ball[0];
// 							robot_next_pos[1] = destination_red_ball[1];
// 							nextBallColor = (char)SerFlag::RED_BALL;
// 						}
// 					}
// 					else
// 					{
// 						is_boundary = false;
// 						robot_next_pos[0] = route.back().x;
// 						robot_next_pos[1] = route.back().y;
// 						nextBallColor = (char)(route.back().class_id == DESTINATION_COLOR_INDEX ? SerFlag::RED_BALL : SerFlag::PURPLE_BALL);
// 						CC_visual2under(robot_next_pos);
// 					}
#if NO_BREAK_FLOW == 0
				getchar();
				readinFlag = 0;
				readInCtrl.unlock();
#endif
			}
			break;

		// case StageFlag::WAIT_TILL_MOVE_2_BALL:
		// 	printf("WAIT_TILL_MOVE_2_BALL\n");
		// 	if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::ARRIVE_BALL || (SerFlag)charflag == SerFlag::SCAN_RED_BALL))
		// 	{
		// 		upperlayer.send(charflag);
		// 		// 在行进过程中就吃入红球
		// 		if ((SerFlag)charflag == SerFlag::SCAN_RED_BALL)
		// 			stageflag = StageFlag::WAIT_GET_RED_BALL;
		// 		// 到位
		// 		else if ((SerFlag)charflag == SerFlag::ARRIVE_BALL)
		// 			if (nextBallColor == 'r')
		// 				stageflag = StageFlag::FETCH;
		// 			else if (nextBallColor == 'p')
		// 			{
		// 				start = std::chrono::high_resolution_clock::now();
		// 				stageflag = StageFlag::OBSERVE_BALL;
		// 			}
		// 	}
		// 	break;

		case StageFlag::FETCH:
			// if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL || (SerFlag)charflag == SerFlag::PUT_RED_BALL || (SerFlag)charflag == SerFlag::SCAN_RED_BALL || (SerFlag)charflag == SerFlag::CONFLICT))
			if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::PUT_RED_BALL || (SerFlag)charflag == SerFlag::SCAN_RED_BALL || (SerFlag)charflag == SerFlag::CONFLICT))
			{
				upperlayer.send(charflag);
				// printf("%d\n", puttingBalls);
				// 上层不会发N
				if ((SerFlag)charflag == SerFlag::PUT_RED_BALL && puttingBalls)
				{
					puttingBalls = false;
					decision_count++;
					if (decision_count % 2 == 0)
						stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
					else
						stageflag = StageFlag::GO_2_R1_TRAN_BALL;
				}
				// else if ((SerFlag)charflag == SerFlag::SCAN_RED_BALL && nextBallColor == 'r')
				// {
				// 	motionless = false;
				// 	// if (is_boundary)
				// 	// {
				// 	// 	//!!
				// 	// 	stageflag = StageFlag::WAIT_GET_RED_BALL;
				// 	// 	// stageflag = StageFlag::NO_GET_BACK_2_SAFE;
				// 	// 	// is_boundary = false;
				// 	// }
				// 	// else
				// 	stageflag = StageFlag::WAIT_GET_RED_BALL;
				// }
				else if ((SerFlag)charflag == SerFlag::CONFLICT && puttingBalls)
				{
					is_conflict = true;
					FieldSpaceSensor::addBall(nextBucketIndex);
					// FieldSpaceSensor::buckets_state[nextBucketIndex][2] = 1; // 三元表达式中后两元的1，2分别表示对方球与我方球
					stageflag = StageFlag::WAIT_TILL_CONFLICT;
					// stageflag = StageFlag::DECISION;
				}
			}
			break;

		case StageFlag::GO_2_R1_TRAN_BALL:
			if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::SCAN_RED_BALL)
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::WAIT_GET_RED_BALL;
			}
			else
			{
				underpan.send('f');
				stageflag = StageFlag::WAIT_TILL_R1_TRAN_BALL;
			}
		break;

		case StageFlag::WAIT_TILL_R1_TRAN_BALL:
			if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::SCAN_RED_BALL || (SerFlag)charflag == SerFlag::REACHED))
			{
				upperlayer.send(charflag);
				if((SerFlag)charflag == SerFlag::SCAN_RED_BALL)
					stageflag = StageFlag::WAIT_GET_RED_BALL;
				else if ((SerFlag)charflag == SerFlag::REACHED)
				{
					stageflag = StageFlag::WAIT_R1_TRAN_BALL;
					wait_start = std::chrono::high_resolution_clock::now();
				}
			}
			break;
		case StageFlag::WAIT_R1_TRAN_BALL:
			if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::SCAN_RED_BALL)
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::WAIT_GET_RED_BALL;
			}
			else
			{
				if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - wait_start).count() >= 8)
					stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
			}
			break;

		case StageFlag::WAIT_TILL_CONFLICT:
			if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::REACHED)
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::DECISION;
			}
			break;

		case StageFlag::NO_GET_BACK_2_SAFE:
			printf("NO_GET_BACK_2_SAFE\n");
			underpan.send("o");
			is_boundary = false;
			stageflag = StageFlag::WAIT_TILL_NO_GET_BACK_2_SAFE;
			break;

		case StageFlag::WAIT_TILL_NO_GET_BACK_2_SAFE:
			printf("WAIT_TILL_NO_GET_BACK_2_SAFE\n");
			if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::BACK_SAFE || (SerFlag)charflag == SerFlag::SCAN_RED_BALL))
			{
				upperlayer.send(charflag);
				if ((SerFlag)charflag == SerFlag::BACK_SAFE)
				{
					stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
					underpan.send('F');
					OVflag = 1;
				}
				else
					stageflag = StageFlag::WAIT_GET_RED_BALL;
			}
			break;
			// RE_OBSERVE_BALL 已弃用
			// if ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL)
			// {
			// 	if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::REACHED)
			// 	{
			// 		upperlayer.send(charflag);
			// 		// stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
			// 		underpan.send('F');
			// 		stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
			// 		OVflag++;
			// 	}
			// }
			// else if ((SerFlag)charflag == SerFlag::GET_RED_BALL)
			// 	if	(upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::REACHED){
			// 		upperlayer.send(charflag);
			// 		stageflag = StageFlag::MOVE_2_OBSERVE_BUCKET;
			// 	}
		//!! 直接发框坐标
		case StageFlag::WAIT_GET_RED_BALL:
			printf("WAIT_GET_RED_BALL\n");
			if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::GET_RED_BALL)
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::MOVE_2_BUCKET;
			}
			break;

		case StageFlag::GET_RED_BACK_2_SAFE:
			underpan.send('o');
			stageflag = StageFlag::WAIT_TILL_GET_RED_BACK_2_SAFE;
			break;

		case StageFlag::WAIT_TILL_GET_RED_BACK_2_SAFE:
			if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::BACK_SAFE)
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::MOVE_2_OBSERVE_BUCKET;
			}
			break;

		case StageFlag::MOVE_2_OBSERVE_BUCKET:
			printf("MOVE_2_OBSERVE_BUCKET\n");
			// 此处的预编译用于实现抓球后,先发'f'还是直接发框坐标
			underpan.send('f');
			stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS;
			break;

		case StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS:
			// printf("WAIT_TILL_REACHED_OBSERVE_BUCKET_POS\n");
			if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::REACHED)
			{
				upperlayer.send(charflag);
				if (is_conflict)
				{
					stageflag = StageFlag::WAIT_FOR_OPPONENT;
					start_waiting = std::chrono::high_resolution_clock::now();
				}
				else
				{
#if PRE_MATCH == 1
					stageflag = StageFlag::MOVE_2_BUCKET;
#else
					stageflag = StageFlag::OBSERVE_BUCKET;
#endif
				}
			}
			break;

		case StageFlag::OBSERVE_BUCKET:
			printf("OBSERVE_BUCKET\n");
			frameCounter++;
			if (frameCounter >= 2)
			{
				stageflag = StageFlag::DECISION;
				frameCounter = 0;
			}
			break;

		case StageFlag::DECISION:
			printf("DECISION\n");
			if (is_conflict == false)
				FieldSpaceSensor::update_bucket_state();
			// is_conflict = false;
			nextBucketIndex = PyDM.decide(FieldSpaceSensor::export_bucket_state());
			printf("DECISION RESULT: %d\n", nextBucketIndex);
			if (nextBucketIndex == 5) // 5————等待对手放球
			{
				bucketBallNums = 0;
				for (int i = 0; i < 5; i++)
					bucketBallNums += FieldSpaceSensor::bucketBalls[i].List.size();
				if (is_conflict)
					stageflag = StageFlag::MOVE_2_OBSERVE_BUCKET;
				else
				{
					start_waiting = std::chrono::high_resolution_clock::now();
					stageflag = StageFlag::WAIT_FOR_OPPONENT;
				}
			}
			else if (nextBucketIndex == -1) // win or loose
				stageflag = StageFlag::END;
			else
			{
				stageflag = StageFlag::MOVE_2_BUCKET;
				wait_opponent = true;
			}
			is_conflict = false;
			break;

		case StageFlag::MOVE_2_BUCKET:
#if PRE_MATCH == 1
			nextBucketIndex = predicit_decision[decision_count];
#endif
			printf("MOVE_2_BUCKET\n");
			robot_next_pos[0] = box_coord[0];
			robot_next_pos[1] = box_coord[1];
			// CC_visual2under(robot_next_pos);
			sendCoord();
#if NO_BREAK_FLOW == 0
			getchar();
			readinFlag = 0;
			readInCtrl.unlock();
#endif
			puttingBalls = true;
			break;
		case StageFlag::WAIT_FOR_OPPONENT:
		{
			printf("waiting...\n");
			// local variant could just be defined here in closure {}
			if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - start_waiting).count() >= max_waiting_time)
			{
				wait_opponent = false;
				stageflag = StageFlag::DECISION;
			}

			// 这样检测对方是否放球有犯错风险，因为看框有可能失误，这里需要斟酌不更新框中球与更新的利弊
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

		case StageFlag::END:
			return 0;
		}
		if (is_protect)
			save_state(stageflag);
		// if( stageflag != StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS
		//  && stageflag != StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS
		//  && stageflag != StageFlag::FETCH && stageflag != StageFlag::DECISION)

		// if (stageflag == StageFlag::FIGURE_ROUTE  || stageflag == StageFlag::OBSERVE_BALL
		// || stageflag == StageFlag::OBSERVE_BUCKET || stageflag == StageFlag::PREPARE || stageflag == StageFlag::WAIT_FOR_OPPONENT)
		MainWorkFlow();

		// 重试信号
		if ((SerFlag)charflag == SerFlag::RETRY)
		{
			printf("————————————————————RETRY————————————————————\n");
			stageflag = StageFlag::PREPARE;
		}
		// else if ((SerFlag)charflag == SerFlag::SCAN_RED_BALL)
		// 	stageflag = StageFlag::WAIT_GET_RED_BALL;

		else if constexpr (SAMPLING_MOVING)
			Sampling_Moving();
		CtrlFunc();
		ms.message();
		// if ((SerFlag)charflag == SerFlag::RETRY)
		// 	stageflag = StageFlag::PREPARE;
		while (loop_start + std::chrono::milliseconds(30) > std::chrono::high_resolution_clock::now())
			std::this_thread::sleep_for(std::chrono::milliseconds(2));
		;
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
cat /proc/uptime ; sudo ./app_yolov8_add_for_6_7_temp_retry 0 | tee ../src/app_yolov8_add_for_6_7_temp_retry/log7.11.txt ; cat /proc/uptime
*/
// cat /proc/uptime 前后各执行一次，确定程序执行的时间区间，对应dmesg中的串口报错信息时间

// coord convert
void CC_under2visual()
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
}

void CC_visual2under(float robot_next_pos[2])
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