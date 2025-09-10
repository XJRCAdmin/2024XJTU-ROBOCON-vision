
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
	#if DEBUG_MYTIMER_ONPRINT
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