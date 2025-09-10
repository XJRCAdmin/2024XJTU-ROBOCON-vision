
void BoxesToDetections(const std::vector<std::vector<utils::Box>> &&objects, std::vector<Detection> &detectsF)
{
	detectsF.clear();
    // detectsB.clear();
    for(const auto& obj:objects[0])
        detectsF.emplace_back(
        (Detection){
            cv::Rect_<float>(obj.top, obj.left, (obj.right-obj.left), (obj.bottom-obj.top)), 
            obj.label, 
            obj.confidence
        });
    // for(const auto& obj:objects[1])
    //     detectsF.emplace_back(
    //     (Detection){
    //         cv::Rect_<float>(obj.top, obj.left, (obj.right-obj.left), (obj.bottom-obj.top)), 
    //         obj.label, 
    //         obj.confidence
    //     });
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
                    std::to_string(track->get_score()) + "|" + std::to_string(depth),
                    cv::Point(static_cast<int>(bbox_tlwh[1]), static_cast<int>(bbox_tlwh[0])),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    2);

        cv::rectangle(frame, cv::Rect(10, 10, 20, 20), detection_color, -1);
        cv::putText(frame, "Detection", cv::Point(40, 25), cv::FONT_HERSHEY_SIMPLEX, 0.75, detection_color, 2);
    }
}


std::vector<Dis_Coord> track_dis_coord(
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
        if(depth <= 0.000001 && depth >= -0.000001)
            continue;
        depth += ballRadius;
        // printf("[[Depth1:%f Depth2:%f]]", depth, depth2);
        rs2_intrinsics depth_intrin = depth_frame.get_profile().as<rs2::video_stream_profile>().get_intrinsics();
        rs2_deproject_pixel_to_point(relative_coord, &depth_intrin, centerxy, depth);
        if(relative_coord[2] <= 0.000001 && relative_coord[2] >= -0.000001)
            continue;
        printf("[[relative_coord[2]:%f]]", relative_coord[2]);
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


bool existed(Ball& ball, std::vector<Ball> &balls,float overlap_thresh = 0.00){
    if(ball.xyz[1] < -3.)
        return true;
	float r = ballRadius;
	for (const auto& p: balls){            
		float d = sqrt(pow((p.xyz[0] - ball.xyz[0]), 2) + pow((p.xyz[1] - ball.xyz[1]), 2) + pow((p.xyz[2] - ball.xyz[2]), 2));
		if(d <= 2 * r)
            return true;
        // float h = (float)ballRadius - d/2;
		// float overlap = h * h * (3 * r - h) / (2 * r * r * r);
		// if(overlap <= overlap_thresh)
		// 	return true;
	}                     
	return false;
}

void checkNewBall(Ball&& ball, std::vector<Ball>& balls)
{
	if(!existed(ball, balls))
		balls.push_back(ball);
}
