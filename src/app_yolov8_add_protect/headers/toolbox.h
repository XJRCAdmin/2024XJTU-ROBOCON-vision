#pragma once

auto boxText = [](std::shared_ptr<Track> &track, ObjCrd &object)
{
    std::string str;
    str = std::to_string(track->track_id)+"|"+std::to_string(track->get_class_id())+"|"+std::to_string(track->get_score());
    return str;
};

template<typename Fx>
void plot_tracks(cv::Mat &image, std::vector<std::shared_ptr<Track>> &tracks, std::vector<ObjCrd> &objects, Fx &&BoxText){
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
		 cv::putText(image,
                    BoxText(tracks[i], objects[i]),
                    cv::Point(static_cast<int>(bbox_tlwh[1]), static_cast<int>(bbox_tlwh[0])),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    2);
    }

}

namespace ShowGroundBalls{

cv::Scalar  scalar_[3] = {CV_RGB(0,0,255), CV_RGB(163,73,164), CV_RGB(255,0,0)},
            scalar_green = CV_RGB(63,164,58);
auto &balls = FieldSpaceSensor::groundBalls.List;
float ShowRatio = 100;
float actualW = 4, actualH = 2.25;
int IMGW = actualW * ShowRatio, IMGH = actualH * ShowRatio;
cv::Mat imageBackgroud(IMGH, IMGW, CV_8UC3, scalar_green);

int Xcvtr(float x){ return (actualW+x)*ShowRatio;}
int Ycvtr(float y){ return (actualH-(y-3.75))*ShowRatio; }
/// relocate itself
cv::Mat showGroundBalls(CoordGenerator &CGB)
{
    cv::Mat image = imageBackgroud.clone();

    
    // auto drawLine = [&](cv::Point &P, float angle){
    //     cv::Point endPoint;
    //     // endPoint在上边缘?
    //     if(angle <= PI / 2 && angle >= -PI / 2)
    //     if(P.x - P.y * tan(angle) >= 0 && P.x - P.y * tan(angle) <= IMGW)
    //     {
    //         endPoint = cv::Point(P.x);
    //     }`
    // };
    // // plot camaras' Sight
    // auto drawSight = [&](CoordGenerator &CG){
    //     cv::Point CamP(Xcvtr(CG.camPos.camera_coord[0]+CG.robotPos.robot_coord[0]), Ycvtr(CG.camPos.camera_coord[1]+CG.robotPos.robot_coord[1]));
    //     drawLine(CamP, CG.robotPos.robot_toward-CG.camSight.FOV[0]/2);
    //     drawLine(CamP, CG.robotPos.robot_toward+CG.camSight.FOV[0]/2);
    // };
    // drawSight(CGF);
    // drawSight(CGB);

    // plot balls
    for(const auto&ball: balls)
    {
        printf("------%d %d------- \n", Xcvtr(ball.x), Ycvtr(ball.y));
        cv::circle(image,
                    cv::Point(Xcvtr(ball.x), Ycvtr(ball.y)),
                    ballRadius*ShowRatio,
                    scalar_[ball.class_id], -1);
        cv::putText(image, 
                    std::to_string(ball.track_id), 
                    cv::Point(Xcvtr(ball.x), Ycvtr(ball.y)),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.5,
                    CV_RGB(255,255,255),
                    1);
    }
    return image;
}

}
