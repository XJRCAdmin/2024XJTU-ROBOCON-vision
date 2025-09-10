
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
	Ball(float coord[3], int id);
};


struct Tran{
	inline static const float camera_coord[3] = {};
	inline static const float camera_toward[3] = {};
	Tran(float coord[3], float toward[2]);
    static void tranXYZ2XY(float xyz[3], float xy[2]){}
    static void tranXY2XYZ(float xy[2], float xyz[3]){}
};


// const std::vector<std::vector<utils::Box>> &&objects
/// @brief mainline
void BoxesToDetections(const std::vector<std::vector<utils::Box>> &&objects, std::vector<Detection> &detectsF, std::vector<Detection> &detectsB)
/// @brief mainline debug tool
void plot_tracks(cv::Mat &frame, std::vector<Detection> &detections, std::vector<std::shared_ptr<Track>> &tracks, const rs2::depth_frame& depth_frame) {

/// @brief get depth info and classid from tracks and depth frame for each ball
std::vector<Dis_Coord> track_dis_coord(
	std::vector<std::shared_ptr<Track>> &tracks, 
	const rs2::depth_frame& depth_frame
)

/// @brief part of check new ball
bool existed(Ball& ball, std::vector<Ball> &balls,float overlap_thresh = 0.3125){

/// @brief  add new ball to ball list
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

int selectRedBall(std::vector<Ball>& balls, const float (&robot_coord)[2], RedBallSelection selection = NEAREST_DISTANCE, const float& limit = 2 * ballRadius) {

std::vector<int> FigureRobotPath(std::vector<int> &passing_balls_index, std::vector<Ball> &balls, int selectedRedBallIndex, float robot_coord[2])


void get_bucket_state(std::vector<Ball> &&dis_coords)

