#define DEBUG_SERIAL_ON 1
#include "FlexSerial.hpp"
#include <thread>
#include <chrono>
#include <cstdio>
#include <atomic>
using FSerial = FlexSerial::Serial;

FSerial visual("/dev/ttyACM0");
// FSerial upperpan("/dev/ttyACM2");

void send_lc_to_shijue(float x ,float y ,float r){
	char data_bytes[100];
    sprintf(data_bytes, "%f %f %f!", x, y, r);
	// HAL_UART_Transmit(&huart1, (uint8_t*)data_bytes, strlen(data_bytes),0xFFFF); 
    visual.send(std::string(data_bytes));
}

// if(huart->Instance==USART1){
//     if(RxBuffer[0]=='x')
// {
//     recvtemp=0;
//     iffud=0;
//     ifdecimal=0;
// }
// else if(RxBuffer[0]=='y')
// {
//     recvtemp=(iffud==0)?recvtemp:-recvtemp;
//     Now_pos_xball=recvtemp;
//     recvtemp=0;
//     iffud=0;
//     ifdecimal=0;
// }
// else if(RxBuffer[0]=='.')
//     {		
//         //如果接收到的字符是 '.'，则表示小数部分的开始
//         ifdecimal=1;
//     }
//     else if(RxBuffer[0]=='-')
//     {	
//         //如果接收到的字符是 '-'，则表示接下来的数字是负数
//         iffud=1;
//     }
//     else if(RxBuffer[0]>='0'&&RxBuffer[0]<='9'&&ifdecimal==0)
//     {
//         //如果接收到的字符是数字，并且小数部分为0，则将数字加到整数部分
//         recvtemp*=10;
//         recvtemp+=RxBuffer[0]-'0';
//     }
// else if(RxBuffer[0]>='0'&&RxBuffer[0]<='9'&&ifdecimal!=0)
//     {
//         //如果接收到的字符是数字，并且小数部分不为0，则将数字加到小数部分
//         ifdecimal/=10;
//         recvtemp+=(RxBuffer[0]-'0')*ifdecimal;	
//         //USART_printf("%.5f\n",recvtemp);
//     }
//     else if(RxBuffer[0]=='%')
//     {
//         // '%'，则表示接收完整的坐标参数，进行处理
//         recvtemp=(iffud==0)?recvtemp:-recvtemp;
//         Now_pos_yball=recvtemp;
//         USART_printf("xball:%.2f yball:%.5f",Now_pos_xball,Now_pos_yball);
        
//     if(Now_pos_yball<=-1000)
//     {
//     if_path_toball=1;
//     }
//     else if(Now_pos_yball>=0)
//     {
    
//     if_path_toball=0;
//     } 
//         if(Now_pos_xball>=0)
//     {
//     if_left=1;
//     }
//     else if(Now_pos_xball<0)
//     {
//     if_left=0;
//     }
//     if_start_path=1;if_get_vision_message=1;
//     }
//     //重新启动 UART 接收中断以等待下一个字符的接收
//     HAL_UART_Receive_IT(&huart1,(uint8_t *)RxBuffer,1);
// }

void RECV(std::string str){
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
            printf("UN Unpack VI: ball_pos[%.2f, %.5f]",Now_pos_xball,Now_pos_yball);
        }
        //重新启动 UART 接收中断以等待下一个字符的接收
        // HAL_UART_Receive_IT(&huart1,(uint8_t *)RxBuffer,1);
    }
}

int main()
{
    printf("underpan prepared\n");
    std::string recvtmp;
    // upperpan.receiveAsync(recvtmp);
    visual.receiveAsync(recvtmp);
    getchar();
    std::atomic<bool> EndFlag(false);
    std::thread(
    [&]{
        while(true){
            printf("\t\t\t\t\t\tUN Send VI:\n\t\t\t\t\t\t");
            send_lc_to_shijue(1450, 375, 0.1111);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }).detach();
    getchar();
    // recvtmp = "";
    // int is_bucket = 0;
    // while(true)
    // {
    //     printf("\n_________LOOP START__________\n");

    //     printf("\nReceive the next position to reach and wether it is a ball or a bucket\n");
    //     printf("UN Recv VI:");
    //     visual.receive(recvtmp);
    //     printf("UN Recv VI:");
    //     RECV(recvtmp);

    //     printf("\n[MOTION] Getting to the place\n");
    //     std::this_thread::sleep_for(std::chrono::seconds(1));
    //     printf("[MOTION] Done\n");

    //     printf("\nSend inplace flag and left or right flag\n");
    //     printf("UN Send UP");
    //     upperpan.send("I", is_bucket ? "x":"y", "!");

    // }
}
/* 
DEBUG:
clear && cd ~/Projects/yolov8/yolov8/bin && sudo ./serial_underpan

*/