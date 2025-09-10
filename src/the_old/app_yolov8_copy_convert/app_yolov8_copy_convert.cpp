#include "yolo.h"
#include "yolov8.h"
#include "logger.cpp"
#include <librealsense2/rs.hpp> // Include RealSense Cross Platform API
#include <opencv2/opencv.hpp>   // Include OpenCV API
#include <opencv2/imgproc.hpp>
#include "BoTSORT.h"

/*DEBUG or TEST options*/
#define DEBUG_MYTIMER_ON 1
#define DEBUG_MYTIMER_ONPRINT DEBUG_MYTIMER_ON & 1


/*Timer Header*/
#include "MyTimer.h"

/*Coordinate Convert Header*/
#include "rc_convert.h"

/*Static Global Config*/
/*	messager Settings*/
const int RECENT_NUM = 10;
/*	realsense settings*/
const int	RSW = 640,
			RSH = 480,
			RSFR = 30; // realsense frame rate

#define CATCH_RSERROR() \
catch (const rs2::error & e) \
{\
    std::cerr << "RealSense error calling " << e.get_failed_function() << "(" << e.get_failed_args() << "):\n    " << e.what() << std::endl;\
    return EXIT_FAILURE;\
}\
catch (const std::exception& e)\
{\
    std::cerr << e.what() << std::endl;\
    return EXIT_FAILURE;\
}
#define REALSENSE_INIT()																				\
	rs2::pipeline pipe;																					\
	rs2::config config;																					\
	config.enable_stream(rs2_stream::RS2_STREAM_COLOR, RSW, RSH, rs2_format::RS2_FORMAT_BGR8, RSFR);	\
	config.enable_stream(rs2_stream::RS2_STREAM_DEPTH, RSW, RSH, rs2_format::RS2_FORMAT_Z16, RSFR);		\
	rs2::pipeline_profile pipe_profile = pipe.start(config);											\
	rs2::align aligned(RS2_STREAM_COLOR);/*Static Global Config*/


#define REALSENSE_READ(cframe, dframe)																	\
	rs2::frameset data = pipe.wait_for_frames();														\
	rs2::frameset aligned_frames = aligned.process(data);												\
	rs2::frame color = aligned_frames.get_color_frame();												\
	rs2::depth_frame dframe = aligned_frames.get_depth_frame();											\
	cv::Mat cframe(cv::Size(RSW, RSH), CV_8UC3, (void*)color.get_data());								

const int SEG_=20;
void tformat(std::string s, double td, double tl){
	printf("%-*s %10.2lf(microsec) %6.2lf%%\n", SEG_, s.c_str(), td, td/tl*100);
}
class Messager{
public:
	double t_rec_loop = 0;
	int fc;
	Messager(){
		fc = 0;
		t_rec_loop = 0;
	}
	void message(){
	#if DEBUG_MYTIMER_ONPRINT
		fc ++;
		double tloop = Timers.find(TimersNames.front())->second();
		if (fc % RECENT_NUM == 0)
		{
			printf("__________________Average Report_________________\n");
			for(auto p:TimersNames){
				double td = Timers.find(p)->second();
				tformat(p, td/fc, tloop/fc);
			}
			printf("__________________Recent Report__________________\n");
			printf("Processed frames        %d\n", fc);
			printf("FPS(last %d frames)     %lf\n", RECENT_NUM, RECENT_NUM*1e6/(tloop - t_rec_loop));
			t_rec_loop = tloop;
		}
	#endif
	}
};

utils::InitParameter SetParam()
{
	utils::InitParameter initParameters;
	initParameters.class_names = utils::dataSets::threeball;
	initParameters.num_class = 3;
	initParameters.src_h = RSH;
	initParameters.src_w = RSW;
	initParameters.batch_size = 1;
	initParameters.dst_h = 640;
	initParameters.dst_w = 640;
	initParameters.input_output_names = { "images",  "output0" };
	initParameters.conf_thresh = 0.6f;
	initParameters.iou_thresh = 0.45f;
	initParameters.save_path = "";
	return initParameters;
}

void BoxesToDetections(const std::vector<std::vector<utils::Box>> &&objects, std::vector<Detection> &detects)
{
	detects.clear();
	for(const auto& objs_batch:objects)
		for(const auto& obj:objs_batch)
			detects.emplace_back(
			(Detection){
				cv::Rect_<float>(obj.left, obj.top, (obj.right-obj.left), (obj.bottom-obj.top)), 
				obj.label, 
				obj.confidence
			});
}

void task(YOLOV8& yolo, std::vector<cv::Mat>& imgsBatch)
{
	TIMER_SMT("task:copy", 
	yolo.copy(imgsBatch);)
	TIMER_SMT("task:preprocess", 
	yolo.preprocess(imgsBatch);)
	TIMER_SMT("task:infer",
	yolo.infer();)
	TIMER_SMT("task:postprocess",
	yolo.postprocess(imgsBatch);)
}
auto white = CV_RGB(255,255,255);
void draw_boxes(cv::Mat image,const std::vector<std::vector<utils::Box>> &boxes){
	for(const auto& box1: boxes)
		for(const auto &box: box1)
			cv::rectangle(image, cv::Point(box.left, box.top), cv::Point(box.right, box.bottom), white, 2);
}
/**
 * @brief Plot tracks on the frame
 * 
 * @param frame Input frame
 * @param detections Detections
 * @param tracks Tracks
 */
void plot_tracks(cv::Mat &frame, std::vector<Detection> &detections, std::vector<std::shared_ptr<Track>> &tracks) {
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

int main(int argc, char** argv)try
{
	// config
	std::string model_path = "trtmodel/best.trt";

	// yolo
	auto param = SetParam();
	YOLOV8 yolo(param);
	std::vector<unsigned char> trt_file = utils::loadModel(model_path);
	if (trt_file.empty())
	{
		sample::gLogError << "trt_file is empty!" << std::endl;
		return -1;
	}
	// init model
	if (!yolo.init(trt_file))
	{
		sample::gLogError << "initEngine() ocur errors!" << std::endl;
		return -1;
	}
	yolo.check();
	std::vector<cv::Mat> imgs_batch;
	imgs_batch.reserve(param.batch_size);
	sample::gLogInfo << imgs_batch.capacity() << std::endl;

	// BotSORT
	std::unique_ptr<BoTSORT> tracker = std::make_unique<BoTSORT>("./config");
	std::vector<Detection> detections;
    
	// messager
	Messager ms;
	
	//todo by deh
	//done on 12/18/2023

	//parameters of camera 
	float camera_coordinate[3] = {0.0, 0.0, 94.2};	// camera's coordinates
	float ang[3] = {0.0, 0.0, 0.0};  				// yaw, pitch and roll angles, 
	float R = 93.2;									// camera rotation radius

	para_convert cmr_para;
	for(int i = 0; i < 3; i++)
	{
		cmr_para.camera_points[i] = camera_coordinate[i];
		cmr_para.angles[i] = ang[i];
		cmr_para.R = R;
	}

	// coordinates of objects -- balls
	int ball_coordinate[3];								// Coordinates of the objects predicted by YOLO, in the camera coordinate system

	// outputs
	//"outputs" was previously used to declare the data to be transmitted over the serial port, not yet(12/18/2023)
	// std::string ball_coordinate_string;
	
	// Using the Eigen library for convenient coordinate calculations
	Eigen::Vector3d cameraPose(cmr_para.camera_points[0], cmr_para.camera_points[1], cmr_para.camera_points[2]);	// perform a format conversion to use the eigen library
	Eigen::Vector3d camera_Point(0.0, 0.0, 0.0);		// Coordinates of the object in the camera coordinate system
	Eigen::Vector3d worldPoint(0.0, 0.0, 0.0);			// Coordinates of the object in the world coordinate system
	

	// realsense camera
	REALSENSE_INIT()
	while(cv::waitKey(1) != 27)
	{
		TIMER_SMT("Total Time:",
			TIMER_SMT("Image Readin:",
			REALSENSE_READ(img_color, dframe);)
			TIMER_SMT("Batch Load:",
			imgs_batch.clear();
			imgs_batch.emplace_back(img_color.clone());)
			TIMER_SMT("task:",
			task(yolo, imgs_batch);)
			TIMER_SMT("BoxesToDetections:", 
			BoxesToDetections(yolo.getObjectss(), detections);)
			TIMER_SMT("track:",
			auto tracks = tracker->track(detections, img_color.clone());) //tracking result
			TIMER_SMT("PlotTracks:",
			plot_tracks(imgs_batch[0], detections, tracks);)
			cv::imshow("realsense", imgs_batch[0]);
		)
			// angle[0] = cmr_para.x_ang();
			camera_Point << ball_coordinate[0], ball_coordinate[1], ball_coordinate[2];
			worldPoint = rc_convert::convert(cameraPose, camera_Point, cmr_para.angles);
			printf("Point in world coordinates: \t%f\t%f\t%f\n", worldPoint(0), worldPoint(1), worldPoint(2));
			yolo.reset();
		
		ms.message();
	}
	return  0;
}CATCH_RSERROR();
