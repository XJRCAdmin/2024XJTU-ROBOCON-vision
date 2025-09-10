#pragma once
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
#if DEBUG_MYTIMER_ON
	#define TIMER_SMT(name, executed...) 						\
		if(Timers.count((std::string)name) == 0){			\
			Timers.insert(std::map<std::string, TimeRecord>::value_type((std::string)name, TimeRecord())); \
			TimersNames.push_back((std::string)name);		\
		}													\
		Timers.find((std::string)name)->second.start();		\
		executed;											\
		Timers.find((std::string)name)->second.end();
#else
#define TIMER_SMT(name, executed) 	executed
#endif 
#endif
#define TIME_IS_INCLUDED