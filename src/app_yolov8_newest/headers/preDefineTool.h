#pragma once

/*preset Settings*/
const int RECENT_NUM = 10;	// 每次报告的最近帧数
const int SEG_= 20;			// 格式化输出中字段的宽度

// Timer
#ifndef TIME_IS_INCLUDED
#include<cstdio>
#include<chrono>
#include<time.h>
#include<functional>
#include<map>
#include<vector>

/// @brief 用于记录和计算时间的类
class TimeRecord
{
private:
    std::chrono::high_resolution_clock::time_point st, en;	//起始和结束时间点
    std::chrono::duration<double, std::micro> dura_micro;	// 持续时间（以毫秒为单位）

	double dur_all; 		// 记录的总时间

	/// @brief 计算时间的微秒数
	/// @return 微秒数
    double dur_micro(){dura_micro = en - st; return dura_micro.count();}

public:
	TimeRecord():dur_all(0){} 	/// 构造函数，初始化总时间为0
#if DEBUG_MYTIMER_ON == 1		/// 记录的总时间
	/// @brief 开始计时
    void start()
	{
		st = std::chrono::high_resolution_clock::now();
	}
	/// @brief 停止计时
    void end()
	{
		en = std::chrono::high_resolution_clock::now();
		dur_all += dur_micro();
	}
	/// @brief 返回总时间
	/// @return 总时间
	double operator() (){return dur_all;}

#else
	void start(){}
	void end(){}
	void dur(){}

#endif
};

/// @brief 存储多个计时器的容器
std::map<std::string, TimeRecord> Timers;

/// @brief 存储计时器名称的容器
std::vector<std::string> TimersNames;

#if DEBUG_MYTIMER_ON == 1
	/// @brief 定义一个宏，用于自动计时并执行代码
	#define TIMER_SMT(name, executed...) 						\
		if(Timers.count((std::string)name) == 0){			\
			Timers.insert(std::map<std::string, TimeRecord>::value_type((std::string)name, TimeRecord())); \
			TimersNames.push_back((std::string)name);		\
		}													\
		Timers.find((std::string)name)->second.start();		\
		executed;											\
		Timers.find((std::string)name)->second.end();
#else
	/// @brief 在计时器关闭的情况下直接执行代码
	#define TIMER_SMT(name, executed...) 	executed;
#endif 
#endif

/// @brief 格式化打印时间统计信息
/// @param s 计时器的名称
/// @param td 本次报告的时间
/// @param tl 总时间
void tformat(std::string s, double td, double tl){
	printf("%-*s %10.2lf(microsec) %6.2lf%%\n", SEG_, s.c_str(), td, td/tl*100);
}

/// @brief 用于报告消息的类
class Messager{
public:
	double t_rec_loop = 0; 		// 上一次记录的时间
	int fc;						// 记录的帧数
	Messager(){
		fc = 0;
		t_rec_loop = 0;
	}

	/// @brief 打印计时信息
	void message(){
	#if DEBUG_MYTIMER_ON_PRINT
		fc ++;
		double tloop = Timers.find(TimersNames.front())->second();
		if (fc % RECENT_NUM == 0)
		{
			printf("__________________Average Report_________________\n");
			for(auto p:TimersNames){
				double td = Timers.find(p)->second();
				tformat(p, td/fc, tloop/fc);
			}
			printf("__________________Recent Report__________________\n");
			printf("Processed frames        %d\n", fc);
			printf("FPS(last %d frames)     %lf\n", RECENT_NUM, RECENT_NUM*1e6/(tloop - t_rec_loop));
			t_rec_loop = tloop;
		}
	#endif
	}
};

#define TIME_IS_INCLUDED