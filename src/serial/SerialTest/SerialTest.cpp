#define DEBUG_SERIAL_ON 1
#include "FlexSerial.hpp"
#include <iostream>
#include <random>
#include <chrono>
#include <thread>
using FSerial = FlexSerial::Serial;

namespace mt{
	std::random_device rd;
	std::mt19937 rand(rd());
}

void Test6Coms(){
	printf("____________TEST_6_COMS___________\n");
	std::string str;
	FSerial s1("/dev/ttyUSB0"), s2("/dev/ttyUSB1"), s3("/dev/ttyACM0"), s4("/dev/ttyACM1"), s5("/dev/ttyACM2"), s6("/dev/ttyACM3");

	s1.send("S1!");
	s2.receive(str); std::cout<<"S2 Recv S1:"<< str <<std::endl;
	s2.send("S1!");
	s1.receive(str); std::cout<<"S1 Recv S2:"<< str <<std::endl;

	s3.send("S3!");
	s4.receive(str); std::cout<<"S4 Recv S3:"<< str <<std::endl;
	s4.send("S3!");
	s3.receive(str); std::cout<<"S3 Recv S4:"<< str <<std::endl;

	s5.send("S5!");
	s6.receive(str); std::cout<<"S6 Recv S5:"<< str <<std::endl;
	s6.send("S5!");
	s5.receive(str); std::cout<<"S5 Recv S6:"<< str <<std::endl;
	printf("____________TEST_6_COMS___________\n");
}
void TestStreamSE()
{
	FSerial s1("/dev/ttyUSB0"), s2("/dev/ttyUSB1");
	std::thread(
	[&]{
		while(true)
		{
			printf("\t\t\t\t\t\t\t");
			s1.send("0.000000 0.000000 0.000000!");
			std::this_thread::sleep_for(std::chrono::milliseconds(50));
		}
	}).detach();
	while(true)
	{
		s2.receiveNewest();
		std::this_thread::sleep_for(std::chrono::milliseconds(500));
	}
}
int main()
{
	// Test6Coms();
	FSerial underpan("/dev/ttyUSB1", 9600U);
	std::thread(
	[&]{
		while(true)
		{
			printf("\t\t\t\t\t\t\t");
			underpan.receive();
		}
	}).detach();
	while(true)
	{
		// printf("Send:");
		// std::string s = "x1000y1000%";
		// // std::cin >> s;
		// underpan.send(s);
		// std::this_thread::sleep_for(std::chrono::milliseconds(100));
	}
}
/* 
DEBUG:
cd ~/Projects/yolov8/yolov8/bin && sudo ./SerialTest

查看串口设备号:
```~

*/