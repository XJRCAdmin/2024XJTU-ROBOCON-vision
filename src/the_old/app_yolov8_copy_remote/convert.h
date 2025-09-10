#define PI 3.1415926
void BoxesToDetections(const std::vector<std::vector<utils::Box>> &&objects, std::vector<Detection> &detects)
{
	detects.clear();
	for(const auto& objs_batch:objects)
		for(const auto& obj:objs_batch)
			detects.emplace_back(
			(Detection){
				cv::Rect_<float>(obj.top, obj.left, (obj.right-obj.left), (obj.bottom-obj.top)), 
				obj.label, 
				obj.confidence
			});
}

auto white = CV_RGB(255,255,255);
// void draw_boxes(cv::Mat image,const std::vector<std::vector<utils::Box>> &boxes){
// 	for(const auto& box1: boxes)
// 		for(const auto &box: box1)
// 			cv::rectangle(image, cv::Point(box.left, box.top), cv::Point(box.right, box.bottom), white, 2);
// }

void plot_tracks(cv::Mat &frame, std::vector<Detection> &detections, std::vector<std::shared_ptr<Track>> &tracks, const rs2::depth_frame& depth_frame) {
    static std::map<int, cv::Scalar> track_colors;
    cv::Scalar detection_color = white;
    // for (const auto &det: detections) {
    //     cv::rectangle(frame, det.bbox_tlwh, detection_color, 2);
    // }

    for (const std::shared_ptr<Track> &track: tracks) {
        std::vector<float> bbox_tlwh = track->get_tlwh();
        cv::Scalar color = cv::Scalar(rand() % 255, rand() % 255, rand() % 255);

        if (track_colors.find(track->track_id) == track_colors.end()) {
            track_colors[track->track_id] = color;
        } else {
            color = track_colors[track->track_id];
        }

        cv::rectangle(frame,
                      cv::Rect(static_cast<int>(bbox_tlwh[1]),
                               static_cast<int>(bbox_tlwh[0]),
                               static_cast<int>(bbox_tlwh[2]),
                               static_cast<int>(bbox_tlwh[3])),
                      color,
                      2);
		float depth=0;
		getDepth_tlwh(bbox_tlwh, depth_frame, depth);
        // cv::putText(frame,
        //             std::to_string(track->track_id) +"|"+std::to_string(depth),
        //             cv::Point(static_cast<int>(bbox_tlwh[1]), static_cast<int>(bbox_tlwh[0])),
        //             cv::FONT_HERSHEY_SIMPLEX,
        //             0.75,
        //             color,
        //             2);
        cv::putText(frame,
                    std::to_string(track->get_score())+"|"+std::to_string(track->get_class_id()),
                    cv::Point(static_cast<int>(bbox_tlwh[1]), static_cast<int>(bbox_tlwh[0])),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    2);

        cv::rectangle(frame, cv::Rect(10, 10, 20, 20), detection_color, -1);
        cv::putText(frame, "Detection", cv::Point(40, 25), cv::FONT_HERSHEY_SIMPLEX, 0.75, detection_color, 2);
    }
}

float getDepth_tlwh(
	const std::vector<float> tlwh, 
	const cv::Mat& depth_frame,
    bool isRandom,
    int num_points
){
	float depth = -1;
	int x_start = std::max(static_cast<int>(tlwh[1]), 0);
    int y_start = std::max(static_cast<int>(tlwh[0]), 0);
    int width = std::min(static_cast<int>(tlwh[2]), depth_frame.size().width - x_start);
    int height = std::min(static_cast<int>(tlwh[3]), depth_frame.size().width - y_start);

    std::vector<float> depths;
    depths.reserve(isRandom ? num_points : width * height);

    if (isRandom) {
        std::mt19937 rng(cv::getTickCount()); // 使用更高效的随机数生成器
        std::uniform_int_distribution<int> dist_x(x_start, x_start + width - 1);
        std::uniform_int_distribution<int> dist_y(y_start, y_start + height - 1);

        for (int i = 0; i < num_points; ++i) {
            int x = dist_x(rng);
            int y = dist_y(rng);
            depths.push_back(depth_frame.(x, y));
        }
    } else {
        for (int x = x_start; x < x_start + width; ++x) {
            for (int y = y_start; y < y_start + height; ++y) {
                depths.push_back(depth_frame.get_distance(x, y));
            }
        }
    }

    // 使用选择的统计方法计算深度值：中值
    if (!depths.empty()) {
        size_t n = depths.size() / 2;
        std::nth_element(depths.begin(), depths.begin() + n, depths.end());
        output = depths[n];
	}
	return depth;
}

void plot_tracks(cv::Mat &frame, std::vector<Detection> &detections, std::vector<std::shared_ptr<Track>> &tracks, const cv::Mat& depth_frame) {
    static std::map<int, cv::Scalar> track_colors;
    cv::Scalar detection_color = white;
    // for (const auto &det: detections) {
    //     cv::rectangle(frame, det.bbox_tlwh, detection_color, 2);
    // }

    for (const std::shared_ptr<Track> &track: tracks) {
        std::vector<float> bbox_tlwh = track->get_tlwh();
        cv::Scalar color = cv::Scalar(rand() % 255, rand() % 255, rand() % 255);

        if (track_colors.find(track->track_id) == track_colors.end()) {
            track_colors[track->track_id] = color;
        } else {
            color = track_colors[track->track_id];
        }

        cv::rectangle(frame,
                      cv::Rect(static_cast<int>(bbox_tlwh[1]),
                               static_cast<int>(bbox_tlwh[0]),
                               static_cast<int>(bbox_tlwh[2]),
                               static_cast<int>(bbox_tlwh[3])),
                      color,
                      2);
		float depth=0;
		getDepth_tlwh(bbox_tlwh, depth_frame, depth);
        // cv::putText(frame,
        //             std::to_string(track->track_id) +"|"+std::to_string(depth),
        //             cv::Point(static_cast<int>(bbox_tlwh[1]), static_cast<int>(bbox_tlwh[0])),
        //             cv::FONT_HERSHEY_SIMPLEX,
        //             0.75,
        //             color,
        //             2);
        cv::putText(frame,
                    std::to_string(track->get_score())+"|"+std::to_string(track->get_class_id()),
                    cv::Point(static_cast<int>(bbox_tlwh[1]), static_cast<int>(bbox_tlwh[0])),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    2);

        cv::rectangle(frame, cv::Rect(10, 10, 20, 20), detection_color, -1);
        cv::putText(frame, "Detection", cv::Point(40, 25), cv::FONT_HERSHEY_SIMPLEX, 0.75, detection_color, 2);
    }
}

struct Dis_Coord{
	int track_id;
	int class_id;
	float distance;
	float relative_coord[3];
	float absolute_coord[3];
};

class Tran{
public:
	float camera_coord[3];
	float camera_toward[3];
	Tran(float coord[3], float toward[2])
	{
		camera_coord[0] = coord[0];
		camera_coord[1] = coord[1];
		camera_coord[2] = coord[2];
		camera_toward[0] = toward[0];
		camera_toward[2] = toward[1];
	}
	void tran(std::vector<Dis_Coord> &coords, float robot_coord[2], float robot_toward)
	{
		Eigen::Vector3d total_coord(camera_coord[0]+robot_coord[0], camera_coord[1]+robot_coord[1], camera_coord[2]);
		float total_toward[3] = {-camera_toward[0], 0, -camera_toward[2]-robot_toward};
		for(auto &p:coords){
			Eigen::Vector3d relative_coord(p.relative_coord[0], p.relative_coord[1], p.relative_coord[2]);
			Eigen::Vector3d world_coord = rc_convert::convert(total_coord, relative_coord, total_toward, 0);
			p.absolute_coord[0] = world_coord.x();
			p.absolute_coord[1] = world_coord.y();
			p.absolute_coord[2] = world_coord.z();
		}
	}
};
// 球的半径
float ballRadius = 0.095; //单位 米

std::vector<Dis_Coord> track_dis_coord(
	std::vector<Detection> &detections,
	std::vector<std::shared_ptr<Track>> &tracks, 
	const rs2::depth_frame& depth_frame
){
	std::vector<Dis_Coord> rets;
	Dis_Coord temp;
	float relative_coord[3];
    for (const std::shared_ptr<Track> &track: tracks) {
		
        std::vector<float> bbox_tlwh = track->get_tlwh();
		const float centerxy[2] = {bbox_tlwh[1] + bbox_tlwh[2]/2, bbox_tlwh[0] + bbox_tlwh[3]/2};
		// float depth = getDepth_tlwh(bbox_tlwh, depth_frame);
        float depth = depth_frame.get_distance(centerxy[0], centerxy[1]);
		depth += ballRadius;
        rs2_intrinsics depth_intrin = depth_frame.get_profile().as<rs2::video_stream_profile>().get_intrinsics();
        rs2_deproject_pixel_to_point(relative_coord, &depth_intrin, centerxy, depth);
		// depth, relativecoord
		temp.track_id = track->track_id;
		temp.class_id = track->get_class_id();
		temp.distance = depth;
		temp.relative_coord[0] = relative_coord[0];
		temp.relative_coord[1] = relative_coord[2];
		temp.relative_coord[2] = -relative_coord[1];
		rets.push_back(temp);
    }
	return rets;
}

struct Bucket{
	float xyz[3];
	float r;
	float h;
}buckets;
struct Ball{
	float xyz[3];
	int class_id;
	Ball(float coord[3], int id){
		for(int i = 0; i < 3; i ++)
			xyz[i] = coord[i];
		class_id = id;
	}
};
	

bool existed(Ball& ball, std::vector<Ball> &balls,float overlap_thresh = 0.3125){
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

  
// 选择红球的两种策略
enum RedBallSelection {
    NEAREST_DISTANCE,
    MIN_PURPLE_BALLS
};

// 选择红球的函数
Dis_Coord selectRedBall(std::vector<Dis_Coord>& balls, const float (&robot_coord)[2], RedBallSelection selection = NEAREST_DISTANCE, const float& limit = 2 * ballRadius) {
    if (balls.empty()) {
        return {};
    }

    Dis_Coord selectedRedBall = balls[0];
    int minPurpleBallsCount = std::numeric_limits<int>::max();
    float min_distance_to_robot = std::numeric_limits<float>::max();
    for (auto& ball : balls) {
        // 以红球为目标
        if (ball.class_id != 0) {
            continue;
        }
        // 计算球与机器人的距离
        if (selection == NEAREST_DISTANCE){
            float distance_to_robot = std::sqrt(
            std::pow(ball.absolute_coord[0] - robot_coord[0], 2) +
            std::pow(ball.absolute_coord[1] - robot_coord[1], 2));
            // 选择最近的红球
            if (distance_to_robot < min_distance_to_robot){
                selectedRedBall = ball;
            }
        }     


        // 选择与机器人之间的紫球数量最少的红球
        if (selection == MIN_PURPLE_BALLS) {
            // 统计紫球数量
            int purpleBallsCount = 0;
            for (const auto& otherBall : balls) {
                if (otherBall.class_id != 2)
                    continue;
                float purpleBallRobotDistance = std::fabs(
                                                    (otherBall.absolute_coord[1] - robot_coord[1]) * (ball.absolute_coord[0] - robot_coord[0]) -
                                                    (otherBall.absolute_coord[0] - robot_coord[0]) * (ball.absolute_coord[1] - robot_coord[1])) /
                                                (float)std::sqrt((float)(
                                                    std::pow(ball.absolute_coord[0] - robot_coord[0], 2) +
                                                    std::pow(ball.absolute_coord[1] - robot_coord[1], 2)));
                // 判断紫球是否在机器人和红球之间，默认距离容限0.2米
                if (purpleBallRobotDistance <= limit)
                    purpleBallsCount++;
            }
            // 更新最小紫球数量
            if (purpleBallsCount < minPurpleBallsCount) {
                minPurpleBallsCount = purpleBallsCount;
                selectedRedBall = ball;
            }
        }
    }

    return selectedRedBall;
}