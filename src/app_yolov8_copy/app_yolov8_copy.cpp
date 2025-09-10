#include "yolo.h"
#include "yolov8.h"
#include "logger.cpp"
#include <librealsense2/rs.hpp> // Include RealSense Cross Platform API
#include <opencv2/opencv.hpp>   // Include OpenCV API
#include <opencv2/imgproc.hpp>
#include "BoTSORT.h"			// tracker's Algorithmn
#include <cmath>

/*DEBUG or TEST options*/
#define DEBUG_MYTIMER_ON  		1
#define DEBUG_MYTIMER_ONPRINT 	1	
#define DETECTION_ON_SHOW 		1

/*messager Settings*/
const int RECENT_NUM = 10;
const int SEG_=20;

/*Personal Header*/
#include "MyTimer.h"
#include "message.h"
#include "get_depth.h"
#include "rc_convert.h"
#include "convert.h"
#include "FlexSerial.hpp"
using Serial = FlexSerial::Serial;

/*realsense settings*/
// https://www.cnblogs.com/AsanoLy/p/15049084.html
const int	RSW = 640,
			RSH = 480,
			RSFR = 30; // realsense frame rate

#define REALSENSE_INIT()																				\
	rs2::pipeline pipe;																					\
	rs2::config config;																					\
	/* config.enable_device("233622073892");			*/												\
	config.enable_stream(rs2_stream::RS2_STREAM_COLOR, 640, 480, rs2_format::RS2_FORMAT_BGR8, RSFR);	\
	config.enable_stream(rs2_stream::RS2_STREAM_DEPTH, 640, 480, rs2_format::RS2_FORMAT_Z16, RSFR);		\
	rs2::pipeline_profile pipe_profile = pipe.start(config);											\
	rs2::align aligned(RS2_STREAM_COLOR);																

#define REALSENSE_READ(cframe, dframe)																	\
	rs2::frameset data = pipe.wait_for_frames();														\
	rs2::frameset aligned_frames = aligned.process(data);												\
	rs2::frame color = aligned_frames.get_color_frame();												\
	rs2::depth_frame dframe = aligned_frames.get_depth_frame();											\
	cv::Mat cframe(cv::Size(RSW, RSH), CV_8UC3, (void*)color.get_data());								



utils::InitParameter SetParam()
{
	utils::InitParameter initParameters;
	initParameters.class_names = utils::dataSets::threeball;
	initParameters.num_class = 3;
	initParameters.src_w = RSW;
	initParameters.src_h = RSH;
	initParameters.batch_size = 1;
	initParameters.dst_w = 640;
	initParameters.dst_h = 640;
	initParameters.input_output_names = { "images",  "output0" };
	initParameters.conf_thresh = 0.6f;
	initParameters.iou_thresh = 0.45f;
	initParameters.save_path = "";
	return initParameters;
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

int main(int argc, char** argv)try
{
	// config
	std::string model_path = "trtmodel/yolov8m_5_18.trt";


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
	
	// realsense camera
	REALSENSE_INIT()
	if(DETECTION_ON_SHOW) cv::namedWindow("realsense", cv::WINDOW_AUTOSIZE);

	// Coordinate Trans
	float camera_coord[3] = {0., 0., 0.}, camera_toward[2] = {0, PI/2};
	/*camera_toward[0]: 绕x轴旋转， camera_toward[1]：绕z轴旋转，角度按照左手螺旋确定正负*/
	Tran converter(camera_coord, camera_toward);

	// Serial 
	// Serial serial("/dev/ttyUSB0");

	// ball infos
	std::vector<Ball> balls;
	while(true)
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
			if(DETECTION_ON_SHOW){
			TIMER_SMT("PlotTracks:",
				plot_tracks(imgs_batch[0], detections, tracks, dframe);
				cv::imshow("realsense", imgs_batch[0]);
				if(cv::waitKey(1) == 27)
					break;
			)}
			TIMER_SMT("Trans Coords:", 
			auto dis_coords = track_dis_coord(detections, tracks, dframe);
			float robot_coord[2] = {0., 0.}, robot_toward = 0;
			// serial.read(is_at_pos,robot_coord[0], robot_coord[1],robot_toward);
			/*robot_toward 绕x轴旋转*/
			converter.tran(dis_coords, robot_coord, robot_toward);
			int i = 0;
			// for(auto &p: dis_coords){
			//	i++;
			//	printf("Number of Track:%d track_id:%d\n rela:(%f,%f,%f) abs:(%f,%f,%f)\n", i,p.track_id, p.relative_coord[0], p.relative_coord[1], p.relative_coord[2], p.absolute_coord[0], p.absolute_coord[1], p.absolute_coord[2]);
			//  serial.write(p.relative_coord[0], p.relative_coord[1], p.relative_coord[2]);
			// 	checkNewBall(Ball(p.absolute_coord, p.class_id), balls);
			// }
			// printf("---------------------------------------------------\n");
			// for(auto &p:balls)
			// 	printf("xyz:%f %f %f class_id:%d\n", p.xyz[0], p.xyz[1], p.xyz[2], p.class_id);
			// printf("________________________________________\n");
			)
			yolo.reset();
		)
		ms.message();
	}

	return  0;
}
/*CATCH_Realsense ERRORS*/
catch (const rs2::error & e) 
{
    std::cerr << "RealSense error calling " << e.get_failed_function() << "(" << e.get_failed_args() << "):\n    " << e.what() << std::endl;
    return EXIT_FAILURE;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << std::endl;
    return EXIT_FAILURE;
};