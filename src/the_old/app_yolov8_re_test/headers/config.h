/*
struct Detection {
    cv::Rect_<float> bbox_tlwh;
    int class_id;
    float confidence;
    // float relative_coordinate[3];
    // float distance;
};
*/
struct Dis_Coord{
	int track_id;
	int class_id;
	float distance;
	float relative_coord[3];
	float absolute_coord[3];
};
struct Ball{
	float xyz[3];
	int class_id;
    Ball() = default;
	Ball(float coord[3], int id){
		for(int i = 0; i < 3; i ++)
			xyz[i] = coord[i];
		class_id = id;
	}
};
// map info
struct FieldInfo{
    float bucket_coord[5][2];
	float slope_lrtb[4]; // left_right_top_bottom
};
// camera info
/*camera_toward[0]: 绕x轴旋转， camera_toward[1]：绕z轴旋转，角度按照左手螺旋确定正负*/
struct CameraOnRobotInfo
{
   float camera_coord[3];
   float camera_toward[3];
};
// realtime robot info from serial
struct RobotPosture{
    float robot_coord[2];
    float robot_toward;
};

//  ================================================================


const float PI=3.1415926f;

// gobal constants and preseted params
// 单位: 米
constexpr float ballRadius      = 0.095;
constexpr float BucketHeight    = 0.425;  
constexpr float BucketRadius    = 0.125;
constexpr float robot_half_width = 0.6; // 未确定，估计中

const FieldInfo Field{
    .bucket_coord = {
        {0.5 ,0},
        {1.25, 0},
        {2, 0},
        {2.75, 0},
        {3.5 ,0}
    }
};


CameraOnRobotInfo FrontCam{
    .camera_coord = {-0.21384, 0.04669, 0.67},
    .camera_toward = {17./180*PI, 0, -PI}
},
BackCam{
    .camera_coord = {0.21384, 0.04669, 0.67},
    .camera_toward = {17./180*PI, 0, -PI}
};

// global variants

unsigned int buckets_state[5][3] = {};
RobotPosture R2Pos{
    .robot_coord = {0, 0},
    .robot_toward = 0
};