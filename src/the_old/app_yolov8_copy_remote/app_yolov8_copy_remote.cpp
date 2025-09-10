#include "yolo.h"
#include "yolov8.h"
#include "logger.cpp"
#include <librealsense2/rs.hpp> // Include RealSense Cross Platform API
#include <opencv2/opencv.hpp>   // Include OpenCV API
#include <opencv2/imgproc.hpp>
#include "BoTSORT.h"			// tracker's Algorithmn
#include <cmath>
// socket

#include <iostream>
#include <opencv2/opencv.hpp>
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <cstring>

#define BUFSIZE 65508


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
const int	RSW = 640,
			RSH = 480,
			RSFR = 30; // realsense frame rate

#define REALSENSE_INIT()																				\
	rs2::pipeline pipe;																					\
	rs2::config config;																					\
	config.enable_stream(rs2_stream::RS2_STREAM_COLOR, RSW, RSH, rs2_format::RS2_FORMAT_BGR8, RSFR);	\
	config.enable_stream(rs2_stream::RS2_STREAM_DEPTH, RSW, RSH, rs2_format::RS2_FORMAT_Z16, RSFR);		\
	rs2::pipeline_profile pipe_profile = pipe.start(config);											\
	rs2::align aligned(RS2_STREAM_COLOR);																

#define REALSENSE_READ(cframe, dframe)																	\
	rs2::frameset data = pipe.wait_for_frames();														\
	rs2::frameset aligned_frames = aligned.process(data);												\
	rs2::frame color = aligned_frames.get_color_frame();												\
	rs2::depth_frame dframe = aligned_frames.get_depth_frame();											\
	cv::Mat cframe(cv::Size(RSW, RSH), CV_8UC3, (void*)color.get_data());								


class SocketReceiveFrame{
	public:
	int sockfd;																							
    struct sockaddr_in serverAddr, clientAddr;															
    char buffer[BUFSIZE];																				
    socklen_t addr_size;	
	SocketReceiveFrame()
	{
		addr_size = sizeof(clientAddr);	
		if ((sockfd = socket(AF_INET, SOCK_DGRAM, 0)) < 0) {												
			std::cerr << "Socket creation failed" << std::endl;												
			exit(EXIT_FAILURE);																				
		}																			
		/*填充server信息*/																					 
		memset(&serverAddr, 0, sizeof(serverAddr));															
		serverAddr.sin_family = AF_INET; /* IPv4 */															
		serverAddr.sin_addr.s_addr = INADDR_ANY; /* 接受任何来源*/											  
		serverAddr.sin_port = htons(5005); /* 端口号 */													     
		/* 绑定socket到IP / 端口	 */																		  
		if (bind(sockfd, (const struct sockaddr *)&serverAddr, sizeof(serverAddr)) < 0) {					
			std::cerr << "Bind failed" << std::endl;														
			exit(EXIT_FAILURE);																				
		}
	}
	void socket_receive(cv::Mat &img_color, cv::Mat &img_depth){
		bool is_color;
		bool color_first = true;
		int coler_and_depth = 0;
		while(true)
		{
			int len, n;
			n = recvfrom(sockfd, (char *)buffer, BUFSIZE, MSG_WAITALL, (struct sockaddr *) &clientAddr, &addr_size);
			if (n == 8) { // 如果收到的是数据大小信息
				int data_flag;
				memcpy(&data_flag, buffer, sizeof(data_flag));
				
				if(buffer[0] == 'C') 
				{
					is_color = true;
					color_first = true;
				}
				else {
					is_color = false;
					color_first = false;
				}
				coler_and_depth ++;

				std::cout << "is Color Image or not " << is_color << std::endl;


				int data_size;
				memcpy(&data_size, buffer+4, sizeof(data_size));
				std::cout << "Data size: " << data_size << std::endl;

				int recv_times = data_size / BUFSIZE + (data_size % BUFSIZE != 0);
				std::cout << "Recv times: " << recv_times << std::endl;

				std::vector<uchar> data_total;
				int recvd_size = 0;
				for (int i = 0; i < recv_times; i++) {
					n = recvfrom(sockfd, (char *)buffer, BUFSIZE, MSG_WAITALL, (struct sockaddr *) &clientAddr, &addr_size);
					recvd_size += n;
					data_total.insert(data_total.end(), buffer, buffer + n);
				}
				if (recvd_size != data_size) {
					std::cout << "Received data mismatch, continue." << std::endl;
					continue;
				}
				std::cout << "Received!" << std::endl;

				// 将接收到的数据转换为OpenCV图像
				if(is_color)
				{
					img_color = cv::imdecode(cv::Mat(data_total), cv::IMREAD_COLOR);
					// if (!img_color.empty())
					// 	cv::imshow("RealSense client Color", img_color);
				}else if(color_first && coler_and_depth == 1){
					cv::Mat img_depth = cv::imdecode(cv::Mat(data_total), cv::IMREAD_GRAYSCALE);
					if (!img_depth.empty()) 
						cv::imshow("RealSense client Depth", img_depth);
				}
			} else {
				std::cout << "Non-struct header, continue." << std::endl;
			}
		}
		
	}
};

#include <librealsense2/rs.hpp> // Include RealSense Cross Platform API
#include <opencv2/opencv.hpp>   // Include OpenCV API

int main(int argc, char * argv[]) try
{
    // Declare depth colorizer for pretty visualization of depth data
    rs2::colorizer color_map;

    // Declare RealSense pipeline, encapsulating the actual device and sensors
    rs2::pipeline pipe;
    // Start streaming with default recommended configuration
    pipe.start();

    using namespace cv;
    const auto window_name = "Display Image";
    namedWindow(window_name, WINDOW_AUTOSIZE);

    // Create custom processing block and its output queue:
    rs2::frame_queue q;
    rs2::processing_block pb(
        [](rs2::frame f, rs2::frame_source& src)
    {
        // For each input frame f, do:

        const int w = f.as<rs2::video_frame>().get_width();
        const int h = f.as<rs2::video_frame>().get_height();

        // frame --> cv
        Mat image(Size(w, h), CV_16UC1, (void*)f.get_data(), Mat::AUTO_STEP);
        // do some (silly) processing
        cv::GaussianBlur(image, image, cv::Size(0, 0), 3);

        // Allocate new frame. Copy all missing data from f.
        // This assumes the output is same resolution and format
        // if not true, need to specify parameters explicitly
        auto res = src.allocate_video_frame(f.get_profile(), f);

        // copy from cv --> frame
        memcpy((void*)res.get_data(), image.data, w * h * 2);

        // Send the resulting frame to the output queue
        src.frame_ready(res);
    });
    pb.start(q); // Bind output of the processing block to be enqueued into the queue

    while (waitKey(1) < 0 /*cvGetWindowHandle(window_name)*/)
    {
        rs2::frameset data = pipe.wait_for_frames(); // Wait for next set of frames from the camera
        rs2::frame depth = data.get_depth_frame();

        // Send depth frame for processing
        pb.invoke(depth);
        // Wait for results
        depth = q.wait_for_frame();

        // Continue with the new frame
        depth = depth.apply_filter(color_map);

        // Query frame size (width and height)
        const int w = depth.as<rs2::video_frame>().get_width();
        const int h = depth.as<rs2::video_frame>().get_height();

        // Create OpenCV matrix of size (w,h) from the colorized depth data
        Mat image(Size(w, h), CV_8UC3, (void*)depth.get_data(), Mat::AUTO_STEP);

        // Update the window with new data
        imshow(window_name, image);
    }

    return EXIT_SUCCESS;
}
catch (const rs2::error & e)
{
    std::cerr << "RealSense error calling " << e.get_failed_function() << "(" << e.get_failed_args() << "):\n    " << e.what() << std::endl;
    return EXIT_FAILURE;
}
catch (const std::exception& e)
{
    std::cerr << e.what() << std::endl;
    return EXIT_FAILURE;
}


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
	std::string model_path = "trtmodel/yolov8m_v3.trt";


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
	SocketReceiveFrame SRF;
	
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
		cv::Mat img_color, img_depth;		
		TIMER_SMT("Total Time:",
			TIMER_SMT("Image Readin:",
				SRF.socket_receive(img_color, img_depth);
			)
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
				cv::imshow("realsense", img_color);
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