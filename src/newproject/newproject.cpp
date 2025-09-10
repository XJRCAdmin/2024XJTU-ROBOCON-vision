#include "yolo.h"
#include "yolov8.h"
#include "logger.cpp"
#include <librealsense2/rs.hpp> // Include RealSense Cross Platform API
#include <opencv2/opencv.hpp>   // Include OpenCV API
#include <opencv2/imgproc.hpp>
#include "BoTSORT.h"
int main(){
  rs2::config cfg;
  std::string serialNumber = "xxxxxxxx"; // 设备序列号，指的是设备在出厂时的生产编号，是单个设备的唯一标记，用来区分指定设备
  cfg.enable_device(serialNumber); // 选择开启该设备
  // 启动颜色视频流，分辨率为frame_width*frame_height, 帧率为frame_rate
  config.enable_stream(rs2_stream::RS2_STREAM_COLOR, frame_width, frame_height, rs2_format::RS2_FORMAT_BGR8, frame_rate);
  // 启动深度视频流，分辨率为frame_width*frame_height, 帧率为frame_rate
  config.enable_stream(rs2_stream::RS2_STREAM_DEPTH, frame_width, frame_height, rs2_format::RS2_FORMAT_Z16, frame_rate);

  // 对齐器，指定向颜色帧对齐
	rs2::align aligned(rs2_stream::RS2_STREAM_COLOR);

  rs2::pipeline pipe;
  rs2::pipeline_profile pipe_profile = pipe.start(config);

  // 图像中心点在像素坐标系下的坐标
  int pixel_point[2] = {frame_width / 2, frame_height / 2};
  while(true)
  {
    // 得到一个图像的集合
    rs2::frameset data = pipe.wait_for_frames();
    // 对齐，得到一个对齐的图像的集合
    rs2::frameset aligned_frames = aligned.process(data);
    // 取出颜色图
		rs2::frame color = aligned_frames.get_color_frame();
    // 取出深度图
    rs2::depth_frame depth_frame.get_depth_frame()
    // 获取该点处的深度
    float distance = depth_frame.get_distance(pixel_point[0], pixel_point[1]);
    // 获取depth 内参
    rs2_intrinsics depth_intrin = depth_frame.get_profile().as<rs2::video_stream_profile>().get_intrinsics();
    // 转换坐标系，从像素(pixel)坐标转换到摄像头空间三维坐标系中的点(point)，本质上是一个逆透视变换(透视变换的英文：projection transform)。
    rs2_deproject_pixel_to_point(cam_coord, &depth_intrin, pixel_point, distance);
	  }
}
