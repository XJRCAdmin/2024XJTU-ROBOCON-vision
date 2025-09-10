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
#define DESTINATION_COLOR_INDEX 2 // 0 代表蓝球， 2 代表红球
#define PRE_MATCH 1

/*realsense settings*/
const int RSW = 640,
		  RSH = 480,
		  RSFR = 30; // realsense frame rate

// 预选赛固定决策顺序
const int predicit_decision[15] = {2, 2, 2, 3, 3, 3, 1, 1, 1, 0, 0, 0, 4, 4, 4};
// 红区坐标转换中间量
const float X_ = 3650, Y_ = 500;
// 静止时最大看球时间
const int no_see_ball_time = 0.5;


// 等待对手放球最长时间，根据敌我放球速度差距可能调整 
const int max_waiting_time = 5;


//以下两个值将于7月7日至8日调参
// 移动时最大看球时间
const int no_see_ball_time_motion = 3.5;
// 发送坐标的最短时间间隔
const int send_gap = 2.5;
// 等待R1发球时间
const int time4R1 = 5;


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
	BACK_2_SAFE,
	WAIT_TILL_BACK_2_SAFE,
	MOVE_2_OBSERVE_BUCKET,
	WAIT_TILL_REACHED_OBSERVE_BUCKET_POS,
	OBSERVE_BUCKET,
	DECISION,
	MOVE_2_BUCKET,
	WAIT_FOR_OPPONENT,
	END
};


int main(int argc, char **argv)
try
{
	Realsense2::print_camera_serial();
	Realsense2 CamFrontL("244222071048");
	Realsense2 CamFrontR("239122071391");
	Realsense2 CamBack("233622073892");
	trackFlow::trackFlow track_flow(SetParam(), std::string("./trtmodel/yolov8m_7_7.trt"), std::string("./config"), 2);
	Serial underpan("/dev/serial_under"), upperlayer("/dev/serial_upper");

	FieldSpaceSensor::loadFieldInfo(Field);
	DecisionMaker PyDM;
	auto &balls = FieldSpaceSensor::groundBalls.List;
	StageFlag stageflag = StageFlag::PREPARE;

	char charflag = '\0';
	std::vector<Ball> route;
	// float 	Y_ = 350, X_ = -500;
	int frameCounter = 0;
	float robot_next_pos[2];
	char nextBallColor; //!!
	// 车在三区下层
	int nextBucketIndex = 0;
	std::mutex readInCtrl;
	std::atomic<int> readinFlag = 0;

	// 下一个球是边界球
	bool is_boundary = false;

	// 动态看球时间
	// 发送红（蓝）球坐标的时间点，设置看不到球多久后就回到'F'
	auto ob_start = std::chrono::high_resolution_clock::now();
	// 车是否在移动的变量
	bool motionless = true;
	// 发送坐标的时间点,设置发送坐标的频率
	auto send_clock = std::chrono::high_resolution_clock::now();
    // L Q timeout timer
    auto LQ_timeout_st = std::chrono::high_resolution_clock::now();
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


	auto sendCoordColor = [&]
	{
		send_clock = std::chrono::high_resolution_clock::now();
		printf("Send UnderPan: %f %f\n", robot_next_pos[0], robot_next_pos[1]);
		printf("Send UpperPan: %c\n", nextBallColor);

		char xSign = (robot_next_pos[0] >= 0) ? '+' : '-';
		char ySign = (robot_next_pos[1] >= 0) ? '+' : '-';
		int absX = abs(robot_next_pos[0]);
		int absY = abs(robot_next_pos[1]);
		char buffer[14];
		sprintf(buffer, "x%c%04dy%c%04d%%", xSign, absX, ySign, absY);
		underpan.send(buffer);

		upperlayer.send(nextBallColor);
		motionless = false;
		ob_start = std::chrono::high_resolution_clock::now();
		stageflag = StageFlag::FIGURE_ROUTE;
	};

	auto sendCoord = [&]
	{
		printf("Send UnderPan: %f %f\n", robot_next_pos[0], robot_next_pos[1]);
		char xSign = (robot_next_pos[0] >= 0) ? '+' : '-';
		char ySign = (robot_next_pos[1] >= 0) ? '+' : '-';
		int absX = abs(robot_next_pos[0]);
		int absY = abs(robot_next_pos[1]);
		char buffer[14];
		sprintf(buffer, "x%c%04dy%c%04d%%", xSign, absX, ySign, absY);
		underpan.send(buffer);
		stageflag = StageFlag::FETCH;
	};

	auto MainWorkFlow = [&]
	{
		printf("receiveNewest\n");
		R2Pos.robot_coord[0] = 0.f;
		R2Pos.robot_coord[1] = 0.f;
		R2Pos.robot_toward = 0.f;
		underpan.receiveNewest(R2Pos.robot_coord[0], R2Pos.robot_coord[1], R2Pos.robot_toward); /*receiveAsync the newest pos of robots*/
		if(std::abs(R2Pos.robot_toward - 100) <= 0.1)
			charflag = (char)SerFlag::RETRY;
		CC_under2visual();
		printf("robo_position(in visual coord):%f %f(m)\n", R2Pos.robot_coord[0], R2Pos.robot_coord[1]);
		printf("robot_toward: %f \n", R2Pos.robot_toward);
		/*Visual Area*/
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
		}
		if (stageflag == StageFlag::OBSERVE_BALL || stageflag == StageFlag::FIGURE_ROUTE)
		{
			auto &&[img_colorB, dframeB] = CamBack.read();
			auto &&TrackResB = track_flow.run(img_colorB);
			CoordGenerator CGB(CamBackInfo, D435i_color);
			CGB.generateRelativeCoordinates(TrackResB, dframeB);
			CGB.generateAbsoluteCoordinates(R2Pos);
			FieldSpaceSensor::update(CGB);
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

	bool movable = true;
	// int time4R1 = 5;

	while (true)
	{
		auto loop_start = std::chrono::high_resolution_clock::now();
		/*Stage & Communication Area */
		switch (stageflag)
		{
		case StageFlag::PREPARE:
		{
			printf("————————————————————PREPARE————————————————————\n");
			charflag = '\0';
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

			movable = true;

			// clear the lasting information
			printf("UNDERPAN CLEAR!\n");
			underpan.receiveAsync(); 
			printf("UPPERLAYER CLEAR!\n");
			upperlayer.receiveAsync();

			printf("————————————————————ALL VARIABLE WERE CLEARED————————————————————\n");
			printf("————————————————————WAIT FOR UNDERPAN SEND s/S————————————————————\n");
			while (!(upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::OPEN_BALLS || (SerFlag)charflag == SerFlag::UNOPEN_BALLS)));
			upperlayer.send(charflag);
			underpan.send('s');
			if ((SerFlag)charflag == SerFlag::OPEN_BALLS)
			{
				while (!(upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL || (SerFlag)charflag == SerFlag::SCAN_RED_BALL || (SerFlag)charflag == SerFlag::RETRY)))
				{
					// 在上三区的中途出意外，需要重试
					underpan.receiveNewest(R2Pos.robot_coord[0], R2Pos.robot_coord[1], R2Pos.robot_toward); /*receiveAsync the newest pos of robots*/
					if (R2Pos.robot_toward == 100){
						charflag = (char)SerFlag::RETRY;
						break;
					}
				}
				// 重试
				if ((SerFlag)charflag != SerFlag::RETRY)
					upperlayer.send(charflag);
				if ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL)
				{ // 开球失败
					stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
				}
				else if ((SerFlag)charflag == SerFlag::SCAN_RED_BALL)
				{ // 开球成功
					stageflag = StageFlag::WAIT_GET_RED_BALL;
				}
			}else if ((SerFlag)charflag == SerFlag::UNOPEN_BALLS)
				stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
		}
		break;
		case StageFlag::MOVE_2_OBSERVE_BALL:
			if ((upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::SCAN_RED_BALL))
			{
				upperlayer.send(charflag);
				stageflag = StageFlag::WAIT_GET_RED_BALL;
			}
			else
			{
				underpan.send("f");
				stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
				OVflag = 0;
			}
		case StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS:
			if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::REACHED || (SerFlag)charflag == SerFlag::SCAN_RED_BALL))
			{
				upperlayer.send(charflag);
				if ((SerFlag)charflag == SerFlag::SCAN_RED_BALL)
					stageflag = StageFlag::WAIT_GET_RED_BALL;
				else
				{
					// 在'f''F''G''g'点观察开始计时
					start = std::chrono::high_resolution_clock::now();
					motionless = true;
					stageflag = StageFlag::FIGURE_ROUTE;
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
			else{
				FigureRobotPath(route, balls, R2Pos.robot_coord);
				if (route.size() != 0 && movable)
				{
					OVflag = 0;
					stageflag = StageFlag::MOVE_2_BALL;
				}
				else
				{
					if (motionless)
					{
						printf("————————————————MotionLess————————————————\n");
						now = std::chrono::high_resolution_clock::now();
						elapsed = std::chrono::duration<double>(now - start).count();
						printf("movable:%d\n ", movable);
						if (elapsed <= no_see_ball_time || movable == false){ // 设置每次看不到球的时间上限为1s
							stageflag = StageFlag::FIGURE_ROUTE;
							if (elapsed >= time4R1)
								movable = true;
						}
						else
						{
							if (OVflag % 3 == 0)
							{
								// printf("Waiting For Confirm to send 'F'[Enter]\n");
								// std::cin >> _tmp_input_flag;
								underpan.send('F');
								// is_down = true;
								stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
								OVflag++;
							
							}
							else if (OVflag % 3 == 1)
							{
								if (OVflag == 7){
									movable = false;
									upperlayer.send('m');
									std::this_thread::sleep_for(std::chrono::milliseconds(200));
									stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
									OVflag = 0;
								}
								else{
								underpan.send('G');
								stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
								OVflag++;
								}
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
					else
					{
						printf("————————————————Motion————————————————\n");
						if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now()
						 - ob_start).count() >= no_see_ball_time_motion)
						{
							if (is_boundary){
								stageflag = StageFlag::BACK_2_SAFE;
							}
							else{
								underpan.send('F');
								stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
							}
						}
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
			else{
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
			//!! 蓝区的左右边界需要调试确定，与底盘保持一致
			if (destination_red_ball[1] <= 50 || destination_red_ball[1] >= 3200)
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
			if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::high_resolution_clock::now() - 
			send_clock).count() >= send_gap)
				sendCoordColor();
#if NO_BREAK_FLOW == 0
			getchar();
			readinFlag = 0;
			readInCtrl.unlock();
#endif
		}
			break;


		case StageFlag::WAIT_TILL_MOVE_2_BALL:
			printf("WAIT_TILL_MOVE_2_BALL\n");
			if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::ARRIVE_BALL || (SerFlag)charflag == SerFlag::SCAN_RED_BALL))
			{
				upperlayer.send(charflag);
				// 在行进过程中就吃入红球
				if ((SerFlag)charflag == SerFlag::SCAN_RED_BALL)
					stageflag = StageFlag::WAIT_GET_RED_BALL;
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
			if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::RE_OBSERVE_BALL || (SerFlag)charflag == SerFlag::PUT_RED_BALL || (SerFlag)charflag == SerFlag::SCAN_RED_BALL || (SerFlag)charflag == SerFlag::CONFLICT))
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
						OVflag++;
					}
				}
				else if ((SerFlag)charflag == SerFlag::PUT_RED_BALL && puttingBalls)
				{
					puttingBalls = false;
					decision_count++;
					stageflag = StageFlag::MOVE_2_OBSERVE_BALL;
				}
				else if ((SerFlag)charflag == SerFlag::SCAN_RED_BALL && nextBallColor == 'r')
				{
					motionless = false;
					// if (is_boundary)
					// {
					// 	//!!
					// 	stageflag = StageFlag::WAIT_GET_RED_BALL;
					// 	// stageflag = StageFlag::BACK_2_SAFE;
					// 	// is_boundary = false;
					// }
					// else
					stageflag = StageFlag::WAIT_GET_RED_BALL;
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
		// RE_OBSERVE_BALL 已弃用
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
			// else if ((SerFlag)charflag == SerFlag::GET_RED_BALL)
			// 	stageflag = StageFlag::MOVE_2_OBSERVE_BUCKET;
			else if (upperlayer.receiveAsync(charflag) && ((SerFlag)charflag == SerFlag::REACHED || (SerFlag)charflag == SerFlag::SCAN_RED_BALL))
			{
				upperlayer.send(charflag);
				if ((SerFlag)charflag == SerFlag::SCAN_RED_BALL)
					stageflag = StageFlag::WAIT_GET_RED_BALL;
				else{
					if (is_conflict)
						stageflag = StageFlag::DECISION;
					else if (!motionless){
						underpan.send('F');
						stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS;
						OVflag = 1;
					}
					else 
						stageflag = StageFlag::WAIT_GET_RED_BALL;
				}
			}
			break;

		case StageFlag::WAIT_GET_RED_BALL:
			printf("WAIT_GET_RED_BALL\n");
			if (upperlayer.receiveAsync(charflag) && (SerFlag)charflag == SerFlag::GET_RED_BALL){
				upperlayer.send(charflag);
				if (is_boundary)
					stageflag = StageFlag::BACK_2_SAFE;
				else
					stageflag = StageFlag::MOVE_2_OBSERVE_BUCKET;
			}
			break;

		case StageFlag::MOVE_2_OBSERVE_BUCKET:
			printf("MOVE_2_OBSERVE_BUCKET\n");
			// 此处的预编译用于实现抓球后,先发'f'还是直接发框坐标
// #if PRE_MATCH == 1
			// stageflag = StageFlag::MOVE_2_BUCKET;
// #else
			underpan.send('f');
			stageflag = StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS;
// #endif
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
			{
				stageflag = StageFlag::DECISION;
				frameCounter = 0;
			}
			break;
		case StageFlag::DECISION:
			printf("DECISION\n");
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
			nextBucketIndex = predicit_decision[decision_count];
#endif
			printf("MOVE_2_BUCKET\n");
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
		// if( stageflag != StageFlag::WAIT_TILL_REACHED_OBSERVE_BUCKET_POS
		//  && stageflag != StageFlag::WAIT_TILL_REACHED_OBSERVE_BALL_POS
		//  && stageflag != StageFlag::FETCH && stageflag != StageFlag::DECISION)
		
		// if (stageflag == StageFlag::FIGURE_ROUTE  || stageflag == StageFlag::OBSERVE_BALL 
		// || stageflag == StageFlag::OBSERVE_BUCKET || stageflag == StageFlag::PREPARE || stageflag == StageFlag::WAIT_FOR_OPPONENT)
			MainWorkFlow();

		if ((SerFlag)charflag == SerFlag::RETRY){
			printf("————————————————————RETRY————————————————————\n");
			stageflag = StageFlag::PREPARE;
		}
		// else if ((SerFlag)charflag == SerFlag::SCAN_RED_BALL)
		// 	stageflag = StageFlag::WAIT_GET_RED_BALL;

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
cat /proc/uptime ; sudo ./app_yolov8_add_for_6_7_temp_retry 0 | tee ../src/app_yolov8_add_for_6_7_temp/log7.1.txt ; cat /proc/uptime
*/
// cat /proc/uptime 前后各执行一次，确定程序执行的时间区间，对应dmesg中的串口报错信息时间