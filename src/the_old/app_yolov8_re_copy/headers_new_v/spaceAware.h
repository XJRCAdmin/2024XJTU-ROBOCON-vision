#pragma once

//需要保证tlwh的合法性
float getDistance(
	const std::vector<float>&   tlwh, 
	const rs2::depth_frame&     depth_frame
){
    float result = 0;
    int ltrb[4] = {static_cast<int>(tlwh[1]),
                  static_cast<int>(tlwh[0]), 
                  static_cast<int>(tlwh[1]+tlwh[2]),
                  static_cast<int>(tlwh[0]+tlwh[3])};
    for(int i = ltrb[0]; i <= ltrb[2]; i ++)
        for(int j = ltrb[1]; j <= ltrb[3]; j ++)
            result += depth_frame.get_distance(i > 639 ? 639 : i, j > 479 ? 479 : j);
    result /= static_cast<int>(tlwh[2]) * static_cast<int>(tlwh[3]);
    return result;
}

// 按照XYZ的顺序进行旋转
// 旋转方向是以逆时针方向为正方向
Eigen::Vector3d rotateXYZ(Eigen::Vector3d &cameraPosition, Eigen::Vector3d &cameraPoint, float angle[3]) 
{
    Eigen::AngleAxisd rotation_vector1(angle[0], Eigen::Vector3d(1, 0, 0));
    Eigen::AngleAxisd rotation_vector2(angle[1], Eigen::Vector3d(0, 1, 0));
    Eigen::AngleAxisd rotation_vector3(angle[2], Eigen::Vector3d(0, 0, 1));

    Eigen::Matrix3d rotation_matrix1 = rotation_vector1.matrix();
    Eigen::Matrix3d rotation_matrix2 = rotation_vector2.matrix();
    Eigen::Matrix3d rotation_matrix3 = rotation_vector3.matrix();

    return rotation_matrix3 * rotation_matrix2 * rotation_matrix1 * cameraPoint + cameraPosition;
}


// 右手系中球相对于摄像头与世界的三维坐标
// 是承载了视觉信息，深度信息与三维位置的类，可以表示一个物体空间中的所有需要知晓的信息
struct ObjCrd{
	int track_id;
	int class_id;
	float distance;
	float relative_coord[3];
	float absolute_coord[3];
};

class CoordGenerator{
    std::vector<ObjCrd> CoordinFrame;

    public:
    void generateRelativeCoordinates(
        std::vector<std::shared_ptr<Track>>&    tracks, 
        const rs2::depth_frame&                 depth_frame
    )
    {
        CoordinFrame.clear();
        float cam_coord[3];
        for (const std::shared_ptr<Track> &track: tracks) 
        {
            std::vector<float> bbox_tlwh = track->get_tlwh();
            // 将 bbox_tlwh 的平均的距离信息求出，然后利用 rs2_deproject_pixel_to_point 将 cam_coord 求解出来
            float centerxy[2] = {bbox_tlwh[1] + bbox_tlwh[2]/2, bbox_tlwh[0] + bbox_tlwh[3]/2};
            // float distance = getDistance(bbox_tlwh, depth_frame) - ballRadius;
            float distance = depth_frame.get_distance(centerxy[0], centerxy[1]) - ballRadius;
            rs2_intrinsics depth_intrin = depth_frame.get_profile().as<rs2::video_stream_profile>().get_intrinsics();
            rs2_deproject_pixel_to_point(cam_coord, &depth_intrin, centerxy, distance);
            // 求解出的 cam_coord 是相机坐标系（一种左手系）下的坐标，需要先转化到右手系中去
            CoordinFrame.emplace_back(
                (ObjCrd){
                    .track_id = track->track_id,
                    .class_id = track->get_class_id(),
                    .distance = distance,
                    .relative_coord = {
                        cam_coord[0],
                        cam_coord[2],
                        -cam_coord[1]
                    }
                }
            );
        }
    }

    void generateAbsoluteCoordinates(
        const RobotPosture&         robotInfo,
        const CameraOnRobotInfo&    camInfo
    ){
        Eigen::Vector3d total_coord(camInfo.camera_coord[0] + robotInfo.robot_coord[0],
                                    camInfo.camera_coord[1] + robotInfo.robot_coord[1],
                                    camInfo.camera_coord[2]);
        float toward_angle[3] = {
            -camInfo.camera_toward[0],
            0,
            -(camInfo.camera_toward[2] + robotInfo.robot_toward)
        };
        for(auto& SingleCoord: CoordinFrame){
            Eigen::Vector3d relative_coord(SingleCoord.relative_coord[0], SingleCoord.relative_coord[1], SingleCoord.relative_coord[2]);
            Eigen::Vector3d world_coord = rotateXYZ(total_coord, relative_coord, toward_angle);
            SingleCoord.absolute_coord[0] = world_coord.x();
            SingleCoord.absolute_coord[1] = world_coord.y();
            SingleCoord.absolute_coord[2] = world_coord.z();
        }
    }
    
    std::vector<ObjCrd> &get_result(){
        return this->CoordinFrame;
    }
};

void plot_info()
{

}

bool existed(Ball& ball, std::vector<Ball> &balls, float overlap_thresh = 0.3125){
	float r = ballRadius;
	for (const auto& p: balls){
		float d = sqrt(pow((p.xyz[0] - ball.xyz[0]), 2) + pow((p.xyz[1] - ball.xyz[1]), 2) + pow((p.xyz[2] - ball.xyz[2]), 2));
		float h = (float)ballRadius - d/2;
		float overlap = h * h * (3 * r - h) / (2 * r * r * r);
		if(overlap >= overlap_thresh)
			return true;
	}                     
	return false;
}

void checkNewBall(Ball&& ball, std::vector<Ball>& balls)
{
	if(!existed(ball, balls))
		balls.push_back(ball);
}

struct Ball{
	float xy[2];
	int class_id;
    Ball() = default;
	Ball(float coord[2], int id){
		for(int i = 0; i < 2; i ++)
			xy[i] = coord[i];
		class_id = id;
	}
};

class FieldSpaceSensor{
    std::vector<Ball> groundBalls;
    unsigned int buckets_state[5][3] = {};

    std::vector<Ball> &get_roundBalls(){
        return this->groundBalls;
    }
    void update(std::vector<ObjCrd> &CoordinFrame)
    {
        
    }
    // void get_bucket_state(std::vector<Ball> &dis_coords)
    // {
    //     std::vector<int> ball_in_buckets[5];
    //     int i = 0;
    //     for(auto &ball:dis_coords)
    //     {
    //         i ++;
    //         for(int j = 0; j < 5; j ++)
    //             if( std::sqrt(
    //                     std::pow(Field.bucket_coord[j][0] - ball.xyz[0], 2)+
    //                     std::pow(Field.bucket_coord[j][1] - ball.xyz[1], 2)+
    //                     std::pow(Field.bucket_coord[j][2] - ball.xyz[2], 2)
    //                 ) < BucketRadius)
    //             {
    //                 ball_in_buckets[j].push_back(i);
    //                 break;
    //             }
    //     }
    //     for(int j = 0; j < 5; j ++)
    //     {
    //         std::sort(
    //             ball_in_buckets[i].begin(),
    //             ball_in_buckets[i].end(), 
    //             [&dis_coords](int a, int b)->bool{
    //                 return dis_coords[a].xyz[3] < dis_coords[b].xyz[3];
    //         });
    //         for(int k = 0; j < 3; k ++)
    //             buckets_state[j][k] = dis_coords[ball_in_buckets[j][k]].class_id;
    //     }
    // }
    std::string export_bucket_state()
    {
        std::string result;
        for(int i = 0; i < 5; i ++){
            for(int j = 0; j < 3; j ++)
                result += std::to_string(bucket_state[i][j]);
            result += "+"
        }
        result += "0+0+0+0+0+1+1.2+1.33+1.666";
        return result;
    }
};




