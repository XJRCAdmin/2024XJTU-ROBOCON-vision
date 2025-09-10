#pragma once
#include <iostream>
#include <eigen3/Eigen/Dense>
// #include <Eigen/Dense>
#include <opencv2/opencv.hpp>
#include "select_points.h"

struct OutputSeg {
	int id;             //结果类别id
	float confidence;   //结果置信度
	cv::Rect box;       //矩形框
	cv::Mat boxMask;       //矩形框内mask，节省内存空间和加快速度
};

bool isWhiteColor(const cv::Mat& image, cv::Point point) {
    const int channels = image.channels();

    cv::Vec3b pixel = image.at<cv::Vec3b>(point.y, point.x);
    int white_threshold = 200; // 可以根据实际需要调整阈值
    if (pixel[0] > white_threshold && pixel[1] > white_threshold && pixel[2] > white_threshold) {
        return true;
    }

    return false;
}

void splitOutput(
    std::vector<cv::Rect>& rectangles, 
    std::vector<cv::Mat>& masks, 
    const std::vector<OutputSeg> result)
    {
        for(int size_t = 0; size_t != result.size(); ++size_t)
        {
            rectangles.push_back(result[size_t].box);
            masks.push_back(result[size_t].boxMask);
        }
    }

void processPoints(
    cv::Mat& inputImage, 
    std::vector<Eigen::Vector3d>& result,
    const std::vector<cv::Rect>& rectangles, 
    const std::vector<cv::Mat>& masks,
    const rs2::depth_frame &depth_frame,
    const int numble_points,
    const int percentage)                   
    {

    cv::RNG rng(cv::getTickCount());


    for (size_t i = 0; i < rectangles.size(); ++i) 
    {
        std::vector<cv::Point> points;
        //随机取点 
        for (int j = 0; j < numble_points; ++j) 
        {
            int x = rectangles[i].x + rng.uniform(0, rectangles[i].width);
            int y = rectangles[i].y + rng.uniform(0, rectangles[i].height);
            cv::Point point(x, y);
            points.push_back(point);
        }
        std::vector<float> depths= {};  
        std::vector<cv::Point> selected_points; 
        //判断点是否在mask中，并且在原图中画出以标明
        for (const auto& point : points) 
        {
            bool found = false;
            for (size_t k = 0; k < masks.size(); ++k) {
                if (masks[k].at<uchar>(point) > 0 && !   isWhiteColor(inputImage, point)) 
                {
                    std::cout << "Point (" << point.x << ", " << point.y << ") is inside mask " << k << " of rectangle " << i << "." << std::endl;
                    cv::circle(inputImage, point, 2, cv::Scalar(0, 255, 0), -1); // Green color
                    selected_points.push_back(point);
                    found = true;
                    //todo
                    float depth_value = depth_frame.get_distance(point.x, point.y);
                    depths.push_back(depth_value);
                    //break;
                    continue;
                }
            }
            if (!found) {
                cv::circle(inputImage, point, 2, cv::Scalar(0, 0, 255), -1); // Red color
            }
        }
        // todo

        // 求mask物体的平均深度
        std::sort(depths.begin(), depths.end());
        int size = depths.size();
        int start = size * (1 - percentage) / 2; // 起始位置
        int end = size * (1 + percentage) / 2;   // 结束位置
        float sum = 0.0f;
        for (int i = start; i < end; ++i)
            sum += depths[i];
        float average_depth = sum / (end - start);

        // 求mask中物体像素坐标系的平均坐标
        float average_point[2] = {};
        for (const auto &value : selected_points){
            average_point[0] += value.x/selected_points.size();
            average_point[1] += value.y/selected_points.size();
        }

        // 得到mask中物体在相机坐标系中的三维坐标，并打印
        rs2::video_stream_profile depth_profile = depth_frame.get_profile().as<rs2::video_stream_profile>();
        rs2_intrinsics depth_intrin = depth_profile.get_intrinsics();
        float camera_coordinate[3];
        float depth_pixel[2] = {average_point[0], average_point[1]};
        rs2_deproject_pixel_to_point(camera_coordinate, &depth_intrin, depth_pixel, average_depth);
        camera_coordinate[1] = -camera_coordinate[1];
        std::cout.precision(4);
        if (camera_coordinate[0] != 0 || camera_coordinate[1] != 0||camera_coordinate[2]!=0)
            std::cout << "(X, Y, Z): (" << camera_coordinate[0] << " m, " << camera_coordinate[1] << " m, " << camera_coordinate[2] << " m)" << std::endl;

        // 回传
        Eigen::Vector3d v(camera_coordinate[0], camera_coordinate[1], camera_coordinate[2]);
        result.push_back(v);
    }
}

void processPoints(
    cv::Mat& inputImage, 
    const std::vector<cv::Rect>& rectangles, 
    const std::vector<cv::Mat>& masks,
    const rs2::depth_frame &depth_frame,
    const int numble_points,
    const int percentage)                   
    {

    cv::RNG rng(cv::getTickCount());


    for (size_t i = 0; i < rectangles.size(); ++i) 
    {
        std::vector<cv::Point> points;
        //随机取点 
        for (int j = 0; j < numble_points; ++j) 
        {
            int x = rectangles[i].x + rng.uniform(0, rectangles[i].width);
            int y = rectangles[i].y + rng.uniform(0, rectangles[i].height);
            cv::Point point(x, y);
            points.push_back(point);
        }
        std::vector<float> depths= {};  
        std::vector<cv::Point> selected_points; 
        //判断点是否在mask中，并且在原图中画出以标明
        for (const auto& point : points) 
        {
            bool found = false;
            for (size_t k = 0; k < masks.size(); ++k) {
                if (masks[k].at<uchar>(point) > 0 && !   isWhiteColor(inputImage, point)) 
                {
                    std::cout << "Point (" << point.x << ", " << point.y << ") is inside mask " << k << " of rectangle " << i << "." << std::endl;
                    cv::circle(inputImage, point, 2, cv::Scalar(0, 255, 0), -1); // Green color
                    selected_points.push_back(point);
                    found = true;
                    //todo
                    float depth_value = depth_frame.get_distance(point.x, point.y);
                    depths.push_back(depth_value);
                    //break;
                    continue;
                }
            }
            if (!found) {
                cv::circle(inputImage, point, 2, cv::Scalar(0, 0, 255), -1); // Red color
            }
        }
        // todo

        // 求mask物体的平均深度
        std::sort(depths.begin(), depths.end());
        int size = depths.size();
        int start = size * (1 - percentage) / 2; // 起始位置
        int end = size * (1 + percentage) / 2;   // 结束位置
        float sum = 0.0f;
        for (int i = start; i < end; ++i)
            sum += depths[i];
        float average_depth = sum / (end - start);

        // 求mask中物体像素坐标系的平均坐标
        float average_point[2] = {};
        for (const auto &value : selected_points){
            average_point[0] += value.x/selected_points.size();
            average_point[1] += value.y/selected_points.size();
        }

        // 得到mask中物体在相机坐标系中的三维坐标，并打印
        rs2::video_stream_profile depth_profile = depth_frame.get_profile().as<rs2::video_stream_profile>();
        rs2_intrinsics depth_intrin = depth_profile.get_intrinsics();
        float camera_coordinate[3];
        float depth_pixel[2] = {average_point[0], average_point[1]};
        rs2_deproject_pixel_to_point(camera_coordinate, &depth_intrin, depth_pixel, average_depth);
        camera_coordinate[1] = -camera_coordinate[1];
        std::cout.precision(4);
        if (camera_coordinate[0] != 0 || camera_coordinate[1] != 0||camera_coordinate[2]!=0)
            std::cout << "(X, Y, Z): (" << camera_coordinate[0] << " m, " << camera_coordinate[1] << " m, " << camera_coordinate[2] << " m)" << std::endl;

        // 回传
        Eigen::Vector3d v(camera_coordinate[0], camera_coordinate[1], camera_coordinate[2]);
    }
}