#include "FlexSerial.hpp"
#include "StaticSerial.hpp"
using FSerial = FlexSerial::Serial;
using SSerial = StaticSerial::Serial;

struct BallPoint{
    float x,y,z;
}ball_point;

int main()
{

    FSerial visual("/dev/ttyUSB2"), underpan("/dev/ttyUSB3");
    uint8_t receive_ball_data[1];
    std::string recvtmp;
    printf("upperpan prepared\n");
    getchar();
    while(true)
    {
        recvtmp = visual.receive();
        printf("UP Recv VI:%3d %s\n",recvtmp.size(), recvtmp.c_str());
        for(const auto &p:recvtmp){
            receive_ball_data[0] = p;
            /*ORI CODES START FROM HERE */
            bool flag_purple = 0, flag_red = 0;
            static float receivedX=0;
            static float receivedY=0;
            static float receivedZ=0;
            if(receive_ball_data[0]=='p')//紫球
            {
                flag_purple=1;
            }
            if(receive_ball_data[0]=='r')//红球
            {
                flag_red=1;
            }
            static double need_data = 0;
            static int ifneg=0;
            static float ifdecimal=0;

            if(receive_ball_data[0] == '-') ifneg=1;
            else if (receive_ball_data[0] >= '0' && receive_ball_data[0] <= '9'&&ifdecimal==0)
                need_data = need_data * 10 + receive_ball_data[0] - '0';
            else if (receive_ball_data[0] == '.') 
                ifdecimal = 0.1; 
            else if(receive_ball_data[0] >= '0' && receive_ball_data[0] <= '9'&&ifdecimal!=0)
            {
                need_data+=(receive_ball_data[0]-'0')*ifdecimal;
                ifdecimal/=10;
            }

            else//格式为p300x200y100z0%,其中0为校验位，为x-y-z;
            {
                need_data=(ifneg==0)?need_data:-need_data;
                if(receive_ball_data[0]=='x')
                {
                    receivedX=need_data;
                }
                else if(receive_ball_data[0]=='y')
                {
                    receivedY=need_data;
                }
                else if(receive_ball_data[0]=='z')
                {
                    receivedZ=need_data;
                }
                else if(receive_ball_data[0]=='%')
                {
                    if(need_data==receivedX-receivedY-receivedZ)
                    {
                        //此处应该再加一个限位，需实际测定
                        ball_point.x=receivedX;
                        ball_point.y=receivedY;
                        ball_point.z=receivedZ;
                    }
                    else
                    {
                        receivedX=ball_point.x;//坐标不变
                        receivedY=ball_point.y;
                        receivedZ=ball_point.z;
                        
                        uint8_t datas[1];
                        datas[0]='*';
                        
                        printf("UP Send VI:  1 %c\n", (char)datas[0]);
                        visual.send(datas[0]);
                        // HAL_UART_Transmit(&huart3,datas,1,0xFFFF);//发送校验位出错，请求重新发送球的坐标的标志位给视觉/////////////////////////////////////
                    }
                }
                ifneg=0;
                ifdecimal=0;
                need_data=0;
            }
            // HAL_UART_Receive_IT(&huart3, (uint8_t*) receive_ball_data, 1);
        }
    }
}