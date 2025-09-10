#include <iostream>
#include <cstdlib>

#include <librealsense2/rs.hpp> // Include RealSense Cross Platform API
#include <opencv2/opencv.hpp>   // Include OpenCV API
#include <opencv2/imgproc.hpp>

#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <map>
#include <memory>
#include <opencv2/core/types.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/videoio.hpp>
#include <sstream>
#include <string>

#include "BoTSORT.h"
#include "DataType.h"
#include "GlobalMotionCompensation.h"
#include "track.h"

#include <vector>
#include <openvino/openvino.hpp> 
#include <dirent.h>  
#include <stdio.h> 
#include <time.h>
#include <unistd.h>

/*DEBUG or TEST options*/
#define DEBUG_MYTIMER_ON 1
#define DEBUG_MYTIMER_ONPRINT 1

/*Personal DEBUG Header*/
#include "MyTimer.h"

/*Static Global Config*/
const static int rswidth = 1280, rsheight = 720;
using namespace cv;
using namespace dnn;

constexpr int compile_digits( char const* s)
{
    return ('\0' == s[0]) ? 1 : (s[0] <= '9' && s[0] >= '0') ? compile_digits(s + 1) : 0;
}

#define __STR_MARCRO_T(str) #str
#define __STR_MARCRO(str) __STR_MARCRO_T(str)


#define MODE_REALSENSE -1
#define VIDEOSTREAM_MODE  0
#define VIDEO_CAP  0
const int RECENT_NUM = 10;

class VideoStream
{   
    #if VIDEOSTREAM_MODE == MODE_REALSENSE
        rs2::pipeline pipe;
        rs2::frameset data;
        rs2::frame color;
        int pipe_start;
    #else
        cv::VideoCapture cap;
    #endif
public:
    VideoStream(){
        #if VIDEOSTREAM_MODE != MODE_REALSENSE
            if constexpr(compile_digits(__STR_MARCRO(VIDEO_CAP)))
                cap = cv::VideoCapture(VIDEO_CAP, cv::CAP_V4L2);
            else cap = cv::VideoCapture(__STR_MARCRO(VIDEO_CAP));
        #else 
            pipe_start = 0;
        #endif
    }
    bool read(cv::Mat &frame){
        #if VIDEOSTREAM_MODE != MODE_REALSENSE
            cap.read(frame);
        #else
            if(pipe_start == 0){
                pipe.start();
                pipe_start = 1;
            }   
            data = pipe.wait_for_frames();
            color = data.get_color_frame();
            frame = cv::Mat(cv::Size(rswidth, rsheight), CV_8UC3, (void*)color.get_data(), cv::Mat::AUTO_STEP); // shallow clone
        #endif
        return 1;
    }
};

std::vector<cv::Scalar> colors = { cv::Scalar(0, 0, 255) , cv::Scalar(0, 255, 0) , cv::Scalar(255, 0, 0) ,
								   cv::Scalar(255, 100, 50) , cv::Scalar(50, 100, 255) , cv::Scalar(255, 50, 100) };
 
const std::vector<std::string> class_names = {
	"person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
	"fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
	"elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
	"skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
	"tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
	"sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
	"potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
	"microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
	"hair drier", "toothbrush" };

Mat letterbox(const cv::Mat& source)
{
	int col = source.cols;
	int row = source.rows;
	int _max = MAX(col, row);
	Mat result = Mat::zeros(_max, _max, CV_8UC3);
	source.copyTo(result(Rect(0, 0, col, row)));
	return result;
}

void plot_tracks(cv::Mat &frame, std::vector<Detection> &detections, std::vector<std::shared_ptr<Track>> &tracks) {
    static std::map<int, cv::Scalar> track_colors;
    cv::Scalar detection_color = cv::Scalar(0, 0, 0);
    for (const auto &det: detections) {
        cv::rectangle(frame, det.bbox_tlwh, detection_color, 1);
    }

    for (const std::shared_ptr<Track> &track: tracks) {
        std::vector<float> bbox_tlwh = track->get_tlwh();
        cv::Scalar color = cv::Scalar(rand() % 255, rand() % 255, rand() % 255);

        if (track_colors.find(track->track_id) == track_colors.end()) {
            track_colors[track->track_id] = color;
        } else {
            color = track_colors[track->track_id];
        }

        cv::rectangle(frame,
                      cv::Rect(static_cast<int>(bbox_tlwh[0]),
                               static_cast<int>(bbox_tlwh[1]),
                               static_cast<int>(bbox_tlwh[2]),
                               static_cast<int>(bbox_tlwh[3])),
                      color,
                      2);
        cv::putText(frame,
                    std::to_string(track->track_id),
                    cv::Point(static_cast<int>(bbox_tlwh[0]), static_cast<int>(bbox_tlwh[1])),
                    cv::FONT_HERSHEY_SIMPLEX,
                    0.75,
                    color,
                    2);

        cv::rectangle(frame, cv::Rect(10, 10, 20, 20), detection_color, -1);
        cv::putText(frame, "Detection", cv::Point(40, 25), cv::FONT_HERSHEY_SIMPLEX, 0.75, detection_color, 2);
    }
}


int main(){
    VideoStream vs;
    cv::Mat img;

    clock_t start, end;
    char   buffer[100]="/home/pyh/桌面/openvino/newproject/src/model";
    ov::Core core;
    // core.set_property("CPU", ov::hint::execution_mode(ov::hint::ExecutionMode::PERFORMANCE));
    ov::CompiledModel compiled_model;
    String model_path = String(buffer) + "/yolov8n.xml";
    String model_weight = String(buffer) + "/yolov8n.bin";
    std::cout << "model_path:\t" << model_path << std::endl;
    // auto model = core.read_model(model_path, model_weight);
    // auto Premodel = ov::preprocess::PrePostProcessor(model);
    // Premodel.input().tensor().set_element_type(ov::element::u8).set_layout(ov::Layout("NHWC")).set_color_format(ov::preprocess::ColorFormat::BGR);
    // Premodel.input().preprocess().convert_element_type(ov::element::f32).convert_color(ov::preprocess::ColorFormat::RGB);
    // model = Premodel.build();
    // Premodel.input().model().set_layout(ov::Layout("NCHW"));
    // Premodel.output(0).tensor().set_element_type(Type.f32);
    std::vector<std::string> availableDevices = core.get_available_devices();
    std::string all_devices;
    for (auto && device : availableDevices) {
        all_devices += device;
        all_devices += ((device == availableDevices[availableDevices.size()-1]) ? "" : ",");
    }
    // compiled_model = core.compile_model(model_path, "MULTI", ov::device::priorities(all_devices));
    
    std::cout<<"all_devices:"<<all_devices<<std::endl;
    try {
		compiled_model = core.compile_model(model_path,"CPU");
	}
	catch (std::exception& e) {
		std::cout << "Compile the Model 异常:" << e.what() << std::endl;
		return 0;
	}
    ov::InferRequest infer_request = compiled_model.create_infer_request();
    std::unique_ptr<BoTSORT> tracker;
    tracker = std::make_unique<BoTSORT>((std::string)"/home/pyh/桌面/openvino/newproject/config");
    // auto proc = PrePostProcessor(function);
    
    // proc.input().preprocess()
    //                     .mean(0.2f)     // Subtract 0.2 from each element
    //                     .scale(2.3f));   // then divide each element to 2.3
    // auto layout = ov::Layout("NCHW");
    // std::cout << layout.to_string();





    // Time analysis Initialization Region
    int fc = 0;
    TimeRecord t_imgrdin, t_loop;
    long double t_rec_loop=0;
    t_loop.start();
    t_imgrdin.start();
    // main t_loop
    while(vs.read(img)){
    t_imgrdin.end();
    TIMER_SMT("Detection:",
        // Preprocess the image -> READIN HERE
        TIMER_SMT("  imgcopying:",
        Mat letterbox_img = letterbox(img);
        )
        float scale = letterbox_img.size[0] / 640.0;
        TIMER_SMT("  imgtransforming:",
        Mat blob = blobFromImage(letterbox_img, 1.0 / 255.0, Size(640, 640), Scalar(), true);
        )
        // -------- Step 5. Feed the blob into the input node of the Model -------
        // std::cout << "5. Feed the blob into the input node of the Model" << std::endl;
        // Get input port for model with one input
        auto input_port = compiled_model.input();
        // std::cout<<"input tensor shape"<<input_port.get_shape()<<std::endl;
        // Create tensor from external memory
        TIMER_SMT("  Tensoring:",
        ov::Tensor input_tensor(input_port.get_element_type(), input_port.get_shape(), blob.ptr(0));
        )
        // Set input tensor for model with one input
        
        infer_request.set_input_tensor(input_tensor);
        // start = clock();
        // -------- Step 6. Start inference --------
        // std::cout << "6. Start inference" << std::endl;
        TIMER_SMT("  Infering:",
        infer_request.infer();
        )
        // end = clock();
        // std::cout << "inference time = " << double(end - start) << "us" << std::endl;
    
        // -------- Step 7. Get the inference result --------
        // std::cout << "7. Get the inference result" << std::endl;
        auto output = infer_request.get_output_tensor(0);
        auto output_shape = output.get_shape();
        // std::cout << "The shape of output tensor:\t" << output_shape << std::endl;
        int rows = output_shape[2];        //8400
        int dimensions = output_shape[1];  //84: box[cx, cy, w, h]+80 classes scores

        // std::cout << "8. Postprocess the result " << std::endl;
        // -------- Step 8. Postprocess the result --------
        float* data = output.data<float>();
        Mat output_buffer(output_shape[1], output_shape[2], CV_32F, data);
        transpose(output_buffer, output_buffer); //[8400,84]
        float score_threshold = 0.25;
        float nms_threshold = 0.50;
        std::vector<int> class_ids;
        std::vector<float> class_scores;
        std::vector<Rect> boxes;

        // Figure out the bbox, class_id and class_score
        TIMER_SMT("  figureing:",
        for (int i = 0; i < output_buffer.rows; i++) {
            Mat classes_scores = output_buffer.row(i).colRange(4, 84);
            Point class_id;
            double maxClassScore;
            minMaxLoc(classes_scores, 0, &maxClassScore, 0, &class_id);
    
            if (maxClassScore > score_threshold) {
                class_scores.push_back(maxClassScore);
                class_ids.push_back(class_id.x);
                float cx = output_buffer.at<float>(i, 0);
                float cy = output_buffer.at<float>(i, 1);
                float w = output_buffer.at<float>(i, 2);
                float h = output_buffer.at<float>(i, 3);
    
                int left = int((cx - 0.5 * w) * scale);
                int top = int((cy - 0.5 * h) * scale);
                int width = int(w * scale);
                int height = int(h * scale);
    
                boxes.push_back(Rect(left, top, width, height));
            }
        }
        )
        //NMS
        TIMER_SMT("  NMS:",
        std::vector<int> indices;
        NMSBoxes(boxes, class_scores, score_threshold, nms_threshold, indices);
        )

        std::vector<Detection> detections;
        Detection detect_tmp;
        TIMER_SMT("  copying",
        // -------- Visualize the detection results -----------
        for (size_t i = 0; i < indices.size(); i++) {
            int index = indices[i];
            int class_id = class_ids[index];
            // rectangle(img, boxes[index], colors[class_id % 6], 2, 8);
            // std::string label = class_names[class_id] + ":" + std::to_string(class_scores[index]).substr(0, 4);
            // Size textSize = cv::getTextSize(label, FONT_HERSHEY_SIMPLEX, 0.5, 1, 0);
            // Rect textBox(boxes[index].tl().x, boxes[index].tl().y - 15, textSize.width, textSize.height + 5);
            // cv::rectangle(img, textBox, colors[class_id % 6], FILLED);
            // putText(img, label, Point(boxes[index].tl().x, boxes[index].tl().y - 5), FONT_HERSHEY_SIMPLEX, 0.5, Scalar(255, 255, 255));

            detect_tmp.bbox_tlwh=boxes[index];
            detect_tmp.class_id=class_id;
            detect_tmp.confidence=class_scores[index];
            detections.push_back(detect_tmp);
        }
        )
        // cv::imwrite("detection.png", img);
        // std::cout << "detect success" << std::endl;
    )

    TIMER_SMT("Tracker:",
        std::vector<std::shared_ptr<Track>> tracks = tracker->track(detections, img);
    )
    TIMER_SMT("Plot&Show",
        plot_tracks(img, detections, tracks);
        cv::imshow("window",img);
    )
    
    fc ++; // frame counter ++;
    t_loop.end();

    if constexpr(DEBUG_MYTIMER_ONPRINT)\
    {
        if (fc % RECENT_NUM == 0)
        {
            printf("__________________Average Report_________________\n");
            tformat("Image Readin:", t_imgrdin()/fc, t_loop()/fc);
            AverTimePrint(fc, t_loop());
            tformat("Total Time:", t_loop()/fc, t_loop()/fc);
            printf("__________________Recent Report__________________\n");
            printf("Processed frames        %d\n", fc);
            printf("FPS(last %d frames)     %Lf\n", RECENT_NUM, RECENT_NUM*1e6/(t_loop() - t_rec_loop));
            t_rec_loop = t_loop();
        }
    }
    if(cv::waitKey(1) == 27) break;

    t_loop.start();
    t_imgrdin.start();
    }
    
}
