#define SERIAL_DEBUG_ON 1
#include "FlexSerial.hpp"
#include <iostream>
#include <random>
#include <chrono>
#include <thread>
#include <cstdio>
#include <atomic>
using FSerial = FlexSerial::Serial;

namespace mt{
	std::random_device rd;
	std::mt19937 rand(rd());
}

// （+ 表示到位，#表示抓到球，%表示放球完成，*表示校验位出错，请求重发消息）
enum class SerFlag:char{
	IS_RED_BALL 	= 'r',
	IS_PURPLE_BALL 	= 'p',
	IS_IN_PLACE 	= '+',
	GOT_THE_BALL 	= '#',
	PLACED_THE_BALL = '%',
	NEXT_IS_BUCKET  = 't',
	NEXT_IS_BALL    = 'q'
};

int main()
{
	FSerial underpan("/dev/ttyUSB0");
	FSerial upperpan("/dev/ttyACM0");
	/*stage 1*/
	printf("visual prepared\n");
	getchar();

	float serX, serY, is_ball;	/*mm*/
	float robotposX, robotposY, robotToward; /*mm*/
	int ballcoord[] = {0, 0, 0}; /**/
	bool ColorFlag = 0;
	std::string recvtmp;
	std::thread(
	[&]{
		while(true)
		{
			printf("\t\t\t\t\t\tVI Recv UN:");
			underpan.receiveNewest(robotposX, robotposY, robotToward);
			printf("\t\t\t\t\t\tVI Unpack UN: robotPos[%.2f, %.2f, %.2f]\n", robotposX, robotposY, robotToward);
			std::this_thread::sleep_for(std::chrono::milliseconds(500));
		}
	}).detach();
	
	while(true)
	{
		printf("\n_________LOOP START__________\n");

		serX = 0, serY = 0, is_ball = 0;
		printf("\nSend underpan the next pos to reach\n");
		underpan.send('x', serX, 'y', serY, (char)(is_ball ? SerFlag::NEXT_IS_BALL : SerFlag::NEXT_IS_BUCKET), '%', '!');

		// printf("\n[Input] decide wether next ball is RED('r') or PURPLE(else)\n");
		// ColorFlag = getchar() == 'r';
		
		printf("\nwait till inplace signal\n");
		printf("VI Recv UP:");
		upperpan.receive(recvtmp);
		
		printf("\nSend Ball Color\n");
		printf("VI Send UP:");
		upperpan.send((char)(ColorFlag ? SerFlag::IS_RED_BALL:SerFlag::IS_PURPLE_BALL),"!");/*color%*/

		printf("\nwait till fetched signal\n");
		printf("VI Recv UP:");
		upperpan.receive(recvtmp);


	}
	/*stage 2*/

}
/* 
DEBUG:
clear && cd ~/Projects/yolov8/yolov8/bin && sudo ./serial_visual

*/