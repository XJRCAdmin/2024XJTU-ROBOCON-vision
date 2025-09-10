#pragma once

/*preset Settings*/
const int RECENT_NUM = 10;
const int SEG_= 20;

// Timer
#ifndef TIME_IS_INCLUDED
#include<cstdio>
#include<chrono>
#include<time.h>
#include<functional>
#include<map>
#include<vector>

class TimeRecord
{
private:
    std::chrono::high_resolution_clock::time_point st, en;
    std::chrono::duration<double, std::micro> dura_micro;
	double dur_all;
    double dur_micro(){dura_micro = en - st; return dura_micro.count();}
public:
	TimeRecord():dur_all(0){}
#if DEBUG_MYTIMER_ON == 1
    void start()
	{
		st = std::chrono::high_resolution_clock::now();
	}
    void end()
	{
		en = std::chrono::high_resolution_clock::now();
		dur_all += dur_micro();
	}
	double operator() (){return dur_all;}

#else
	void start(){}
	void end(){}
	void dur(){}

#endif
};
std::map<std::string, TimeRecord> Timers;
std::vector<std::string> TimersNames;
#if DEBUG_MYTIMER_ON == 1
	#define TIMER_SMT(name, executed...) 						\
		if(Timers.count((std::string)name) == 0){			\
			Timers.insert(std::map<std::string, TimeRecord>::value_type((std::string)name, TimeRecord())); \
			TimersNames.push_back((std::string)name);		\
		}													\
		Timers.find((std::string)name)->second.start();		\
		executed;											\
		Timers.find((std::string)name)->second.end();
#else
#define TIMER_SMT(name, executed...) 	executed;
#endif 
#endif


void tformat(std::string s, double td, double tl){
	printf("%-*s %10.2lf(microsec) %6.2lf%%\n", SEG_, s.c_str(), td, td/tl*100);
}

class Messager{
public:
	double t_rec_loop = 0;
	int fc;
	Messager(){
		fc = 0;
		t_rec_loop = 0;
	}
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