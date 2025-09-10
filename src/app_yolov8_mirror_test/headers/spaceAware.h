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

struct ColorFilterRange{
    uint16_t Hrange[2];
    uint8_t Srange[2];
    uint8_t Vrange[2];
    bool inRange(uint16_t H, uint8_t S, uint8_t V) const
    {
        return ( (Hrange[0] < Hrange[1]) ? (H >= Hrange[0] && H <= Hrange[1]) : (H >= Hrange[0] || H <= Hrange[1])) &&
            (S >= Srange[0] && S <= Srange[1]) &&
            (V >= Vrange[0] && V <= Vrange[1]);
    }
};
// 阈值确定的来源： https://www.rapidtables.org/zh-CN/web/color/color-picker.html
constexpr ColorFilterRange CFRs[3]{
    // blue
    {
        .Hrange = {209, 260},
        .Srange = {70, 255},
        .Vrange = {70, 255}
    },
    // purple
    {
        .Hrange = {260, 314},
        .Srange = {70, 255},
        .Vrange = {70, 255}
    },
    // red
    {
        .Hrange = {314, 8},
        .Srange = {70, 255},
        .Vrange = {70, 255}
    }
};

/// @param BGR [0,255]
/// @param H [0,360)
/// @param SV [0,255]
/// @refitem https://zhuanlan.zhihu.com/p/116426192
void nativeBGR3HSV(uchar B, uchar G, uchar R, uint16_t &H, uint8_t &S, uint8_t &V)
{
    uchar max = 0, min = 255;
    if(max < B) max = B;
    if(max < G) max = G;
    if(max < R) max = R;
    if(min > B) min = B;
    if(min > G) min = G;
    if(min > R) min = R;
    if(min == max)
        H = 0;
    else if(min == B)
        H = 60.F*(G-R)/(max-min) + 60;
    else if(min == R)
        H = 60.F*(B-G)/(max-min) + 180;
    else
        H = 60.F*(R-B)/(max-min) + 300;
    S = max - min;
    V = max;
}

/// @brief Advanced getDistance() version 1
/// @param tlwh  top(y) left(x) width(x) height(y)
/// @param depth_frame rs2 depth_frame
/// @param color 0:blue 1:purple 2:red {ColorFlag}
/// @return the depth calculated according to filtered data
/// @refitem 指针访问cv::Mat https://blog.csdn.net/qq_31073871/article/details/109009100
float getDistanceA1(
    const std::vector<float>&   tlwh,
    const rs2::depth_frame&     depth_frame,
    const cv::Mat&              frame,
    int                         color
){
    assert(color >= 0 && color < 3);

    auto _limited = [](auto x, auto limit) { return x >= 0 ? (x <= limit -1 ? x : limit -1 ) : 0; };
    float result = 0, depth;
    int counter = 0;
    int ltrb[4] = {static_cast<int>(_limited(tlwh[1], frame.cols)),
                  static_cast<int>(_limited(tlwh[0], frame.cols)), 
                  static_cast<int>(_limited(tlwh[1]+tlwh[2], frame.rows)),
                  static_cast<int>(_limited(tlwh[0]+tlwh[3], frame.rows))};
    uchar *lt_p = frame.data + ltrb[1] * frame.step + ltrb[0] * 3;
    uchar *curp = lt_p;
    for(int row = ltrb[1]; row < ltrb[3]; ++row){
        for(int col = ltrb[0]; col < ltrb[2]; ++col)
        {
            uint16_t H;
            uint8_t S, V;
            nativeBGR3HSV(*curp, *(curp+1), *(curp+2), H, S, V);
            if(CFRs[color].inRange(H, S, V) == true)
            // calculate the average of the depth value
            {
                depth = depth_frame.get_distance(col, row);
                if(depth != 0)
                    result += depth;
                // printf("[%3d,%3d,%3d]|[%3d,%3d,%3d]", (int)*curp, (int)*(curp+1), (int)*(curp+2), (int)H, (int)S, (int)V);
                // printf("%f\n",  depth_frame.get_distance(col, row));
                counter ++;
            }
            curp += 3;
        }
        lt_p += frame.step;
        curp = lt_p;
    }
    result /= counter;
    return result;
}


// 按照XYZ的顺序进行旋转
// 旋转方向是以逆时针方向为正方向
//// 内旋(绕固定的轴，所以用左乘)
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

// each camera with different posture and Camerasight has a different CoordGenerator
struct CoordGenerator{
    const CameraOnRobotInfo camPos;     // cameraPosture for different Camera
    const CameraSightInfo   camSight;    // cameraSightInfo for different Camera

    RobotPosture    robotPos;           // volitate variant for robot

    std::vector<ObjCrd>     CoordinFrame;// generated info : output
    
    CoordGenerator(const CameraOnRobotInfo &pos, const CameraSightInfo &sight)
        :camPos(pos), camSight(sight)
    {}

    void generateRelativeCoordinates(
        const std::vector<std::shared_ptr<Track>>  &tracks,
        const rs2::depth_frame&                     depth_frame,
        const cv::Mat&                              frame
    )
    {
        CoordinFrame.clear();
        float cam_coord[3];
        for (const std::shared_ptr<Track> &track: tracks) 
        {
            std::vector<float> bbox_tlwh = track->get_tlwh();

            // 将 bbox_tlwh 的平均的距离信息求出，然后利用 rs2_deproject_pixel_to_point 将 cam_coord 求解出来

            // native one
            float centerxy[2] = {bbox_tlwh[1] + bbox_tlwh[2]/2, bbox_tlwh[0] + bbox_tlwh[3]/2};
            float distance = depth_frame.get_distance(centerxy[0], centerxy[1]) + ballRadius;
            // advanced version 1   
            // float distance = getDistanceA1(bbox_tlwh, depth_frame, frame, track->get_class_id()) + ballRadius/2;

            rs2_intrinsics depth_intrin = depth_frame.get_profile().as<rs2::video_stream_profile>().get_intrinsics();
            rs2_deproject_pixel_to_point(cam_coord, &depth_intrin, centerxy, distance);

            // 为了方便调试，以下代码仅用于显示摄像头坐标系
            // printf("The ball in camera cood(right hand coord):<%f %f %f>\n", cam_coord[0], cam_coord[1], cam_coord[2]);

            // 求解出的 cam_coord 是相机坐标系（一种左手系）下的坐标，需要先转化到右手系中去
            //// deh：求解出的坐标就在右手系中，下述操作变为了另一个更好看的右手系，
            //// 此时把摄像头当作人眼，x正方向是右，y正方向是竖直向下，z正方向是正前方）
            //// 转换后的坐标：x正反向是右，y正方向是前，z正方向是上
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

    void generateAbsoluteCoordinates(const RobotPosture& robotPos){
        Eigen::Vector3d total_coord(camPos.camera_coord[0] + robotPos.robot_coord[0],
                                    camPos.camera_coord[1] + robotPos.robot_coord[1],
                                    camPos.camera_coord[2]);
        float toward_angle[3] = {
            camPos.camera_toward[0],
            camPos.camera_toward[1],
            camPos.camera_toward[2] + R2Pos.robot_toward
        };
        for(auto& SingleCoord: CoordinFrame){
            Eigen::Vector3d relative_coord(SingleCoord.relative_coord[0], SingleCoord.relative_coord[1], SingleCoord.relative_coord[2]);
            Eigen::Vector3d world_coord = rotateXYZ(total_coord, relative_coord, toward_angle);
            SingleCoord.absolute_coord[0] = world_coord.x();
            SingleCoord.absolute_coord[1] = world_coord.y();
            SingleCoord.absolute_coord[2] = world_coord.z();

            // 视觉坐标系
            // printf("The ball in visual coord(right hand):<\t%f \t%f \t%f>\n", world_coord.x(), world_coord.y(), world_coord.z());
        }
    }
};

struct Ball{
	float x, y, z;
	int class_id, track_id;
};

const float percent = 0.7;
bool ball_existed(const Ball &ball, int x, int y, int z) // rising tone
{
    float d = std::sqrt(
            std::pow(ball.x - x, 2) + std::pow(ball.y - y, 2) + std::pow(ball.z - z, 2)
        );
    if(d < percent * ballRadius)
        return true;
    return false;
}

const float h_believe_precent = 1.0,
            w_believe_percent = 1.0;
const float MaxDis = 10.;
// [w_believe_precent * w,  h_believe_precent * h] is considered the believed sight
bool included_in_sight(const Ball &ball, CoordGenerator &CG) // as well
{
    Eigen::Vector3d O{CG.camPos.camera_coord[0] + CG.robotPos.robot_coord[0],
                    CG.camPos.camera_coord[1] + CG.robotPos.robot_coord[1],
                    CG.camPos.camera_coord[2] + CG.robotPos.robot_coord[2]};
    const float a_xOy = CG.camPos.camera_toward[2];
    const float fy = CG.camPos.camera_toward[0] + CG.robotPos.robot_toward;
    Eigen::Vector3d T{ std::sin(a_xOy) * std::cos(fy),
                    std::cos(a_xOy) * std::cos(fy),
                    std::sin(fy)};
    // printf("<%f %f %f>", std::cos(a_xOy) * std::cos(fy),
    //                 std::sin(a_xOy) * std::cos(fy),
    //                 std::sin(fy));
    Eigen::Vector3d r{ball.x - O[0], ball.y - O[1], ball.z - O[2]};
    Eigen::Vector3d P = r - T * r.dot(T) / T.norm() / r.norm();
    static Eigen::Vector3d NULLVEC;
    static float ANGLE[3]={(float)T[0], (float)T[1], (float)T[2]};
    Eigen::Vector3d v = rotateXYZ(NULLVEC, P, ANGLE);
    //printf("V[0] V[2] %f %f", v[0], v[2]);
    if(std::abs(v[0]) < std::tan(CG.camSight.FOV[0] / 2) * MaxDis * w_believe_percent 
    && std::abs(v[2]) < std::tan(CG.camSight.FOV[1] / 2) * MaxDis * h_believe_precent)
        return true;
    return false;
}

struct UpdateUnit{

    std::vector<Ball> List;
    std::vector<int> updated;
    std::map<int, int> trackid_index;

    UpdateUnit()
    {
        // List.reserve(20);
        // updated.reserve(20);
    }

    void pre_update()
    {
        for(auto &el:updated)
            el = 0;
    }

    // update a sigle ball to the ball list
    void updateSingle(const ObjCrd &obj){
        const float   &x = obj.absolute_coord[0],
                &y = obj.absolute_coord[1],
                &z = obj.absolute_coord[2];

        // judge if is the same ball according to track_id
        // 重要前提：trackid不会重复出现！！！ trackid不会重复出现！！！ trackid不会重复出现！！！ 
        auto pair_res = trackid_index.find(obj.track_id);
        // printf("[%d]", pair_res->second);
        if(pair_res != trackid_index.end()) // found
            // replace the old ball with new info
        {
            List[pair_res->second] = (Ball){x, y, z, obj.class_id, obj.track_id};
            updated[pair_res->second] = 1;
            return ;
        }
        // find if there is already been a ball
        bool flag_ = false;
        for(const auto &el: List)
            if(ball_existed(el, x, y, z) == true)
                flag_ = true;
        if(flag_ == false){
            List.emplace_back((Ball){x, y, z, obj.class_id, obj.track_id});
            updated.push_back(1);
            trackid_index[obj.track_id] = List.size() - 1;
        }
    }
    
    // check the ground to see in the camera's sight if all the ball are existed
    // balls that recently updated will not be checked
    template<typename ...Fx>
    void delOld(Fx &&... CGS)
    {
        auto update_iter = updated.begin();
        for(auto &&iter = List.begin(); iter != List.end();)
            // if it was not updated in the last loop 
            if(*update_iter == 0)
            {
                bool _flag = true;
                // del it, when the current sight should include it while actually not
                (void)std::initializer_list<int>{([&]{
                if(included_in_sight(*iter, CGS) == true)
                {
                    printf("|");
                    for(const auto &obj: CGS.CoordinFrame)
                    {
                        printf("-");
                        if(ball_existed(*iter, obj.absolute_coord[0],obj.absolute_coord[1],obj.absolute_coord[2]) == true)
                        {
                            printf(">");
                            _flag = false;
                            break;
                        }
                    }
                }}()
                , _flag)...
                };
                if(_flag == true){
                    auto del = trackid_index.find(iter->track_id);
                    if(del != trackid_index.end()){
                        printf("\n-----------------delete-------------------\n");
                        printf("[{%d}%d<%f %f %f>]\n",iter->track_id, iter->class_id, iter->x, iter->y, iter->z);
                        trackid_index.erase(del);
                    }else{
                        printf("\n-----------------ERROR-------------------\n");
                        printf("[{%d}%d<%f %f %f>]\n",iter->track_id, iter->class_id, iter->x, iter->y, iter->z);
                    }
                    iter = List.erase(iter);
                    update_iter = updated.erase(update_iter);
                }
                else{
                    ++ iter;
                    ++ update_iter;
                }
            }
        else{
            ++ iter;
            ++ update_iter;
        }
    }
    void clear()
    {
        List.clear();
        updated.clear();
        trackid_index.clear();
    }
};

namespace FieldSpaceSensor{
    UpdateUnit groundBalls;
    UpdateUnit bucketBalls[5];
    unsigned int buckets_state[5][3] = {};
    FieldInfo Field;
    
    void loadFieldInfo(const FieldInfo &fieldinfo)
    {
        Field = fieldinfo;
    }
    
    void clear()
    {
        groundBalls.clear();
        for(auto &p: bucketBalls)
            p.clear();
    }
    void update1CG(CoordGenerator &CG)
    {
        std::vector<ObjCrd> &CoordinFrame = CG.CoordinFrame;
        printf("%ld:", CoordinFrame.size());
        for(const auto &obj: CoordinFrame){
            const float &x = obj.absolute_coord[0],
                    &y = obj.absolute_coord[1],
                    &z = obj.absolute_coord[2];
            // if the ball is on the ground
		    printf("[{%d}%d<%f %f %f>]\n",obj.track_id, obj.class_id, x, y, z);
            if(x >= Field.ground_area_ltrb[0] && x <= Field.ground_area_ltrb[2]
            && y >= Field.ground_area_ltrb[3] && y <= Field.ground_area_ltrb[1])
            // update the groundBalls
            {
                printf("update");
                groundBalls.updateSingle(obj);
            }
            else{
                // judge if the ball is in the bucket
                for(int i = 0; i < 5; i ++)
                {
                    // if inside update the state
                    if(std::sqrt(
                        std::pow(Field.bucket_coord[i][0] - x, 2)+
                        std::pow(Field.bucket_coord[i][1] - y, 2)
                    ) < BucketRadius
                    && z <= BucketHeight && z >= 0)
                    // inside bucket[i]
                    {
                        bucketBalls[i].updateSingle(obj);
                    }
                }
            }
        }
    }
    template<typename ...Fx>
    void update(Fx &&...CGS)
    {
        groundBalls.pre_update();
        for(auto &p: bucketBalls)
            p.pre_update();
        (void)std::initializer_list<int>{(update1CG(CGS), 0)...};
        groundBalls.delOld(std::forward<Fx>(CGS)...);
        for(auto &p: bucketBalls)
            p.delOld(std::forward<Fx>(CGS)...);
    }

    void update_bucket_state()
    {
        for(int i = 0; i < 5; i ++)
        {
            std::sort(
                bucketBalls[i].List.begin(),
                bucketBalls[i].List.end(),
                [](auto a, auto b){
                    return a.z < b.z;
                }
            );
            int j = 0;
            for(const auto& el: bucketBalls[i].List){
                buckets_state[i][j] = el.class_id;
                ++ j;
            }
        }
    }

    std::string export_bucket_state()
    {
        update_bucket_state();
        std::string result;
        for(int i = 0; i < 5; i ++){
            for(int j = 0; j < 3; j ++)
                result += std::to_string(buckets_state[i][j] == 0 ? 1 : 2) + "+";
        }
        result += "0+0+0+0+0+1+1.2+1.33+1.666";
        return result;
    }
};

