#pragma once


auto boxText = [](std::shared_ptr<Track> &track, ObjCrd &object)
{
    std::string str;
    str = std::to_string(track->track_id)+"|"+std::to_string(track->get_class_id())+"|"+std::to_string(track->get_score());
    return str;
};

template<typename Fx>
void plot_tracks(cv::Mat image, std::vector<std::shared_ptr<Track>> &tracks, std::vector<ObjCrd> &objects, Fx BoxText = boxText){
    static std::map<int, cv::Scalar> track_colors;
    cv::Scalar detection_color = CV_RGB(255,255,255);
    for (int i = 0; i < tracks.size(); i ++) {
        std::vector<float> bbox_tlwh = tracks[i]->get_tlwh();
        cv::Scalar color = cv::Scalar(rand() % 255, rand() % 255, rand() % 255);

        if (track_colors.find(tracks[i]->track_id) == track_colors.end()) {
            track_colors[tracks[i]->track_id] = color;
        } else {
            color = track_colors[tracks[i]->track_id];
        }

        cv::rectangle(image,
                        cv::Rect(static_cast<int>(bbox_tlwh[1]),
                                static_cast<int>(bbox_tlwh[0]),
                                static_cast<int>(bbox_tlwh[2]),
                                static_cast<int>(bbox_tlwh[3])),
                        color,
                        2);
        cv::rectangle(image, cv::Rect(10, 10, 20, 20), detection_color, -1);
        cv::putText(image, "Detection", cv::Point(40, 25), cv::FONT_HERSHEY_SIMPLEX, 0.75, detection_color, 2);
		 cv::putText(frame,
                    BoxText(tracks[i], objects[i]),
                    cv::Point(static_cast<int>(bbox_tlwh[1]), static_cast<int>(bbox_tlwh[0])),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    2);
    }

}