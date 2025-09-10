/*BotSort's Needs*/
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <cstdio>
#include <opencv2/core/types.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

/*BotSort_unique*/
#include "BoTSORT.h"
#include "DataType.h"
#include "GlobalMotionCompensation.h"
#include "track.h"

/*DEBUG or TEST options*/
#define DEBUG_MYTIMER_ON 1

// #define 

/*Personal DEBUG Header*/
#include "MyTimer.h"

/*Static Global Config*/
const static int rswidth = 480, rsheight= 640;


class VideoStream
{
    int stream_type;
    /*
        = 0  default camera
        = 1  Realsense camera
        = 2  video
    */
    // char vid_name[1000];
    cv::VideoCapture cap;
    rs2::pipeline pipe;
    
    int pipe_start;
    rs2::frameset data;
    rs2::frame color;
public:
    VideoStream(std::string src):pipe_start(0){
        if(src == "df"){stream_type = 0;
            cap = cv::VideoCapture(0);
        }else if(src == "rs"){stream_type = 1;
        }else{stream_type = 2;
            // strcpy_s(vid_name, src.c_str(), 1000);
            cap = cv::VideoCapture(src.c_str());
        }
    }
    bool read(cv::Mat &frame){
        if(stream_type == 0 | stream_type == 2){
            cap.read(frame);
        }else if(stream_type == 1){
            if(pipe_start == 0){
                pipe.start();
                pipe_start = 1;
            }   
            data = pipe.wait_for_frames();
            color = data.get_color_frame();
            const int w = color.as<rs2::video_frame>().get_width();
            const int h = color.as<rs2::video_frame>().get_height();
            /*DEBUG*/ printf("realsense stream image size:(%d,%d)", w, h);
            // "const static int rswidth = 480, rsheight= 640" should be rewrite after the one-time-test
            frame = Mat(Size(w, h), CV_8UC3, (void*)color.get_data(), Mat::AUTO_STEP) // shallow clone
        }
        return 1;
    }
};
class YoloDetect{
public:

};
void YoloDetectToBotSortDetect(){
    /*
        ___________BotSort____________
        struct Detection {
        cv::Rect_<float> bbox_tlwh;
        int class_id;
        float confidence;
        };
    */

}
int main(){
    vs = VideoStream("df");
    cv::Mat frame;
    int frame_counter = 0;
    
    Timer t_imgrdin, t_detect, t_track; 
    while(vs.read(frame)){
        t_imgrdin.end();
        if(DEBUG_MYTIMER_ON) printf("Image Readin Time:%lf(ms)", t_track.dur_micro());

        t_detect.start();
        t_detect.end();
        if(DEBUG_MYTIMER_ON) printf("Detection Time:%lf(ms)  ", t_detect.dur_micro());

        t_track.start();
        std::vector<Detection> detections = read_detections_from_file(detection_file, frame.cols, frame.rows);
        std::vector<std::shared_ptr<Track>> tracks = tracker->track(detections, frame);
        t_track.end();
        if(DEBUG_MYTIMER_ON) printf("Traker Time:%lf(ms)  ", t_track.dur_micro());


        frame_counter ++;
        if (frame_counter % 100 == 0) {
            std::cout << "Processed " << frame_counter << " frames\t";
            std::cout << "Tracker FPS (last 100 frames): " << 100 / tracker_time_sum << std::endl;
            tracker_time_total += tracker_time_sum;
            tracker_time_sum = 0;
        }
        if(cv::waitKey(1) == 27){
            break;
        }
        t_imgrdin.start();
    }
    
}