/// @brief 存放配置信息与对应的类型定义的头文件
/// @brief 规定了坐标系的正方向

#pragma once 

/// 由于场地是镜像的，于是需要两份FieldInfo以便替换
struct FieldInfo{
    /// 五个框的水平面坐标
    float bucket_coord[5][2];
    /// 表示三区场地中可以放置合法球的绿色平面长方形
    /// 用水平面坐标表达 left(x)_top(y)_right(x)_bottom(y)
    float ground_area_ltrb[4];
};
struct CameraOnRobotInfo
{
    /// 摄像头在以机器人定位中心点为原点，机器人右手系中的坐标
    float camera_coord[3];
    /// camera_toward[0]: 绕x轴旋转， camera_toward[1]：绕z轴旋转
    /// 角度值：以y轴正方向为0度角，按照右手螺旋确定正负
    float camera_toward[3];
};
/// 从串口获取的实时机器人坐标与姿态信息
/// 从串口获取的信息是在底盘视觉坐标系
/// 由于从串口获取后就原位转换，
struct RobotPosture{
    /// 
    float robot_coord[3];
    float robot_toward;
};

struct CameraSightInfo
{
    float FOV[2];
};


//  ================================================================

const float PI=3.1415926f;

// gobal constants and preseted params
// 单位: 米
// 0.575    上球
// 0.385    中球
// 0.195    下球
constexpr float ballRadius          = 0.095;
constexpr float BucketHeight        = 0.625 + 0.2;  
constexpr float BucketRadius        = 0.125;
constexpr float BucketRadius_rate   = 1.66;
/// 用于规划到达目标红球的路径折线时，判定机器人 
constexpr float robot_half_width = 0.35; // 未确定，估计中

const FieldInfo Field{
    .bucket_coord = {
        {-0.5 ,0},
        {-1.25, 0},
        {-2, 0},
        {-2.75, 0},
        {-3.5 , 0}
    },
    .ground_area_ltrb = {-4. - 0.1, 6. + 0.15, 0. + 0.15, 3.75} //!! 
};
// 4140

/// R2机器人定义的前部的摄像头
/// 用来看框，安装在陀螺仪上方，向上仰视
/// 在安装到测试支架上的时候需要进行6cm高度增加
const CameraOnRobotInfo CamFrontLInfo{
    // .camera_coord = {0.13, -0.475, 0.365},
    .camera_coord = {0.13, -0.415, 0.365},
    .camera_toward = {-6.2 / 180.0 * PI, 0, (1+20.F/180.F)*PI}
},
CamFrontRInfo{
    // .camera_coord = {-0.06, -0.475, 0.365},
    .camera_coord = {-0.06, -0.415, 0.365},
    .camera_toward = {-3 / 180.0 * PI, 0, (1-20.F/180.F)*PI}
},
/// 
CamBackInfo{
    .camera_coord = {0.18384, -0.04669, 0.67},
    .camera_toward = {-33.0/180*PI, 0, 0}
};

const CameraSightInfo D435i_depth{
    .FOV = {87.*PI/180., 58.*PI/180}
};
const CameraSightInfo D435i_color{
    .FOV = {69.*PI/180., 42.*PI/180}
};

// global variants
RobotPosture R2Pos{
    .robot_coord = {-2, 2.5, 0},
    .robot_toward = 0
};

enum 
{
	BLUE,
	PURPLE,
	RED
};