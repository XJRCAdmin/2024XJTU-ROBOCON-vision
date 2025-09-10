#include "FlexSerial.hpp"
#include "StaticSerial.hpp"
#include <thread>
#include <chrono>
#include <atomic>
using FSerial = FlexSerial::Serial;
using SSerial = StaticSerial::Serial;

FSerial visual("/dev/ttyUSB"), upperpan("/dev/ttyUSB");

void send_lc_to_shijue(float x ,float y ,float r){
	static uint8_t data_byte[15];
    data_byte[0]=0xBD;
    data_byte[5]=0xDE;
    data_byte[10]=0xEF;
	uint8_t* tmp1 = (uint8_t*)&x;
	data_byte[1] = tmp1[0]; 
	data_byte[2] = tmp1[1]; 
	data_byte[3] = tmp1[2];
	data_byte[4] = tmp1[3];
	uint8_t* tmp2 = (uint8_t*)&y;
	data_byte[6] = tmp2[0]; 
	data_byte[7] = tmp2[1];
	data_byte[8] = tmp2[2];
	data_byte[9] = tmp2[3];                                                                  
	uint8_t* tmp3 = (uint8_t*)&r;
	data_byte[11] = tmp3[0]; 
	data_byte[12] = tmp3[1];
	data_byte[13] = tmp3[2];
	data_byte[14] = tmp3[3];

	// HAL_UART_Transmit(&huart1, (uint8_t*)data_byte, 15,0xFFFF); 
    visual.send(std::ref(data_byte));
    printf("UN Send VI: length:15 \n");
    for(int i = 0; i < 15; i ++)
        printf("%3d", i);
    putchar('\n');
    for(int i = 0; i < 15; i ++)
        printf("%3X", data_byte[i]);
    putchar('\n');
}

void HAL_UART_RxCpltCallback(std::string str){
    static float ifdecimal=0;//小数
    static uint8_t iffud=0;  //负数
    static float recvtemp=0;//数据
    
    float Now_pos_yball, Now_pos_xball;
    uint8_t RxBuffer[1];
    for(auto p:str){
        RxBuffer[0] = p;
        if(RxBuffer[0]=='x')
        {
            recvtemp=0;
            iffud=0;
            ifdecimal=0;
        }
        else if(RxBuffer[0]=='y')
        {
            recvtemp=(iffud==0)?recvtemp:-recvtemp;
            Now_pos_xball=recvtemp;
            recvtemp=0;
            iffud=0;
            ifdecimal=0;
        }
        // else if(RxBuffer[0]=='z')
        // {
        //     recvtemp=(iffud==0)?recvtemp:-recvtemp;
        //     Now_pos_yball=recvtemp;
        //     recvtemp=0;
        //     iffud=0;
        //     ifdecimal=0;
        // }
        else if(RxBuffer[0]=='.')
        {		
            //如果接收到的字符是 '.'，则表示小数部分的开始
            ifdecimal=1;
        }
        else if(RxBuffer[0]=='-')
            {	
                //如果接收到的字符是 '-'，则表示接下来的数字是负数
                iffud=1;
            }
        else if(RxBuffer[0]>='0'&&RxBuffer[0]<='9'&&ifdecimal==0)
            {
                //如果接收到的字符是数字，并且小数部分为0，则将数字加到整数部分
                recvtemp*=10;
                recvtemp+=RxBuffer[0]-'0';
            }
        else if(RxBuffer[0]>='0'&&RxBuffer[0]<='9'&&ifdecimal!=0)
        {
            //如果接收到的字符是数字，并且小数部分不为0，则将数字加到小数部分
            ifdecimal/=10;
            recvtemp+=(RxBuffer[0]-'0')*ifdecimal;	
            //USART_printf("%.5f\n",recvtemp);
        }
        else if(RxBuffer[0]=='%')
        {
            // '%'，则表示接收完整的坐标参数，进行处理
            recvtemp=(iffud==0)?recvtemp:-recvtemp;
            Now_pos_yball=recvtemp;
            // USART_printf("xball:%.2f yball:%.5f",Now_pos_xball,Now_pos_yball);
            printf("xball:%.2f yball:%.5f\n",Now_pos_xball,Now_pos_yball);
        }
        //重新启动 UART 接收中断以等待下一个字符的接收
        // HAL_UART_Receive_IT(&huart1,(uint8_t *)RxBuffer,1);
    }
}
int main()
{
    printf("underpan prepared\n");
    getchar();
    std::atomic<bool> EndFlag(false);
    auto thread1=std::async(std::launch::async,
    [&]{
        while(!EndFlag){
            send_lc_to_shijue(0, 0, 0);
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
    }
    );
    std::string recvtmp;
    while(true)
    {
        recvtmp = visual.receive();
        printf("UN Recv VI:%3d %s\n", recvtmp.size(), recvtmp.c_str());
        HAL_UART_RxCpltCallback(recvtmp);
    }
    EndFlag.store(true);
    thread1.get();
}