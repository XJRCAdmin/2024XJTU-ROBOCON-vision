#pragma once
#include <librealsense2/rs.hpp> // Include RealSense Cross Platform API
#include <opencv2/opencv.hpp>   // Include OpenCV API
#include <opencv2/imgproc.hpp>
#include <tuple>



class Realsense2{
	rs2::pipeline pipe;
	rs2::config config;
	rs2::align aligned;
public:
	Realsense2(const char *serial)
		:aligned(RS2_STREAM_COLOR)
	{
		std::string s = serial;
		config.enable_device(s);
		config.enable_stream(rs2_stream::RS2_STREAM_COLOR, RSW, RSH, rs2_format::RS2_FORMAT_BGR8, RSFR);
		config.enable_stream(rs2_stream::RS2_STREAM_DEPTH, RSW, RSH, rs2_format::RS2_FORMAT_Z16, RSFR);
		rs2::pipeline_profile pipe_profile = pipe.start(config);
	}
	Realsense2()
		:aligned(RS2_STREAM_COLOR)
	{
		config.enable_stream(rs2_stream::RS2_STREAM_COLOR, RSW, RSH, rs2_format::RS2_FORMAT_BGR8, RSFR);
		config.enable_stream(rs2_stream::RS2_STREAM_DEPTH, RSW, RSH, rs2_format::RS2_FORMAT_Z16, RSFR);
		rs2::pipeline_profile pipe_profile = pipe.start(config);
	}
	auto read(){
		rs2::frameset data = pipe.wait_for_frames();
		rs2::frameset aligned_frames = aligned.process(data);
		rs2::frame color = aligned_frames.get_color_frame();
		// rs2::depth_frame dframe = aligned_frames.get_depth_frame();
		// cv::Mat cframe(cv::Size(RSW, RSH), CV_8UC3, (void*)color.get_data());
		return std::tuple(cv::Mat(cv::Size(RSW, RSH), CV_8UC3, (void*)color.get_data()), aligned_frames.get_depth_frame());
	}
	static void print_camera_serial()
	{
		rs2::context                          ctx;
		std::vector<std::string>              serials;
		for (auto&& dev : ctx.query_devices()){
			serials.push_back(dev.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER));
			std::cout<<serials.back()<<std::endl;
		}
	}
};

/*
    rs2::sensor sensor = pipe.get_active_profile().get_device().first<rs2::depth_sensor>();
    sensor.set_option(RS2_OPTION_EXPOSURE, 100); // 设置快门时间为 100 毫秒
*/