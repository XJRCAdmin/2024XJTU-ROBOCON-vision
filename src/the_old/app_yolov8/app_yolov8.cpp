#include "yolo.h"
#include "yolov8.h"

#include "logger.h"
#include "logger.cpp"
#include <librealsense2/rs.hpp> // Include RealSense Cross Platform API
#include <opencv2/opencv.hpp>	// Include OpenCV API
#include <opencv2/imgproc.hpp>

#include <math.h>
#include <Eigen/Dense>
#define pi 3.1415926

// #include <serial.h>

class para_convert
{
private:
	float _camera_coordinate[3]; // camera_position, 3D coordinates(mm)
	float _ang;					 // transform angles ,2 angles(rad);
								 // 1st is yaw angle, 2nd is pitch angle
	float _R;					 // (mm)
public:
	para_convert(float *camera_coordinate, float &ang, float &R)
	{
		for (int i = 0; i < 3; i++)
			this->_camera_coordinate[i] = camera_coordinate[i];
		this->_ang = ang;
		this->_R = R;
	}
	float x()
	{
		return this->_camera_coordinate[0];
	}
	float y()
	{
		return this->_camera_coordinate[1];
	}
	float z()
	{
		return this->_camera_coordinate[2];
	}
	float yaw_ang()
	{
		return this->_ang;
	}
	float R()
	{
		return this->_R;
	}
};

void setParameters(utils::InitParameter &initParameters)
{
	initParameters.class_names = utils::dataSets::redball1;

	initParameters.num_class = 1; // for redball

	initParameters.src_h = 480;
	initParameters.src_w = 640;
	initParameters.batch_size = 1;
	initParameters.dst_h = 640;
	initParameters.dst_w = 640;
	initParameters.input_output_names = {"images", "output0"};
	initParameters.conf_thresh = 0.6f;
	initParameters.iou_thresh = 0.45f;
	initParameters.save_path = "";
}

void task(YOLOV8 &yolo, const utils::InitParameter &param, std::vector<cv::Mat> &imgsBatch, const int &delayTime,
//  const int &batchi,
		  const bool &isShow, const bool &isSave, const rs2::depth_frame &depth_frame, char &status, int *coordinate)
{
	utils::DeviceTimer d_t0;
	yolo.copy(imgsBatch);
	float t0 = d_t0.getUsedTime();
	utils::DeviceTimer d_t1;
	yolo.preprocess(imgsBatch);
	float t1 = d_t1.getUsedTime();
	utils::DeviceTimer d_t2;
	yolo.infer();
	float t2 = d_t2.getUsedTime();
	utils::DeviceTimer d_t3;
	yolo.postprocess(imgsBatch);
	float t3 = d_t3.getUsedTime();

	// sample::gLogInfo <<
	//	"copy time = \t" << t0 / param.batch_size << "; "
	//	"preprocess time = \t" << t1 / param.batch_size << "; "
	//	"infer time = \t" << t2 / param.batch_size << "; "
	//	"postprocess time = \t" << t3 / param.batch_size <<","
	//	"fps_task = \t" << (int)(1000 / (t0 + t1 + t2 + t3)) << " \t "
	//	<< std::endl;

	if (isShow)
		utils::show(yolo.getObjectss(), param.class_names, delayTime, imgsBatch, depth_frame);
	// if (isSave)
	// 	utils::save(yolo.getObjectss(), param.class_names, param.save_path, imgsBatch, param.batch_size, batchi);
	yolo.reset();
}

int main(int argc, char **argv)
{
	// todo
	char flag_status = '!'; //!

	// parameters of camera
	float camera_coordinate[3] = {0.0, 0.0, 94.2}; // camera's coordinates
	float ang = 0.0;							   // paw & pitch angles,
	float R = 93.2;

	para_convert cmr_para(camera_coordinate, ang, R);

	// outputs
	int ball_coordinate[3];
	std::string ball_coordinate_string;

	// modelpath
	std::string model_path = "trtmodel/best.trt";

	// real main
	utils::InitParameter param;
	setParameters(param);

	// std::string model_path = "C:/Users/86159/Desktop/yolov8n.trt";
	//  std::string video_path = "C:/Users/86159/Desktop/redball/test_redball/video.mp4";
	//  std::string image_path = "C:/Users/86159/Desktop/redball/test_redball/test.jpg";
	//  camera' id
	//  int camera_id = 0;

	// get input
	utils::InputStream source;
	// source = utils::InputStream::IMAGE;
	// source = utils::InputStream::VIDEO;
	source = utils::InputStream::CAMERA;

	// update params from command line parser
	int size = 640; // w and h
	param.dst_h = param.dst_w = size;
	// ������������intel�ٷ������ܴﵽ60fps����߷ֱ���

	int batch_size = 1;
	param.batch_size = batch_size;

	bool is_show = true;
	bool is_save = false;

	int total_batches = 0;
	int delay_time = 1;

	// �����Դ�����ͷ���ô���
	// auto capture = cv::VideoCapture(camera_id);
	// if (!setInputStream(source, image_path, video_path, camera_id,
	//	capture, total_batches, delay_time, param))
	//{
	//	sample::gLogError << "read the input data errors!" << std::endl;
	//	return -1;
	//}

	YOLOV8 yolo(param);

	// read model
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
	/************************************************************************************************
	 * recycle
	 *************************************************************************************************/
	cv::Mat frame;
	std::vector<cv::Mat> imgs_batch;
	imgs_batch.reserve(param.batch_size);
	sample::gLogInfo << imgs_batch.capacity() << std::endl;
	int i = 0; // debug
	// int batchi = 0;

	// realsense init
	rs2::pipeline pipe;
	rs2::config config;
	config.enable_stream(rs2_stream::RS2_STREAM_COLOR, 640, 480, rs2_format::RS2_FORMAT_BGR8, 30);
	config.enable_stream(rs2_stream::RS2_STREAM_DEPTH, 640, 480, rs2_format::RS2_FORMAT_Z16, 30);
	rs2::pipeline_profile pipe_profile = pipe.start(config);

	rs2::align align_to_color(RS2_STREAM_COLOR);
	rs2::align aligned(align_to_color);
	system("cls");

	Eigen::Vector3d cameraPose(cmr_para.x(), cmr_para.y(), cmr_para.z());
	Eigen::Vector3d camera_Point(0.0, 0.0, 0.0);
	double angle[3] = {0.0, pi / 2, 0.0};

	// Eigen::AngleAxisd rotation_vector1(angle[0], Eigen::Vector3d(1, 0, 0));
	// Eigen::AngleAxisd rotation_vector2(angle[1], Eigen::Vector3d(0, 1, 0));
	// Eigen::AngleAxisd rotation_vector3(pi / 2, Eigen::Vector3d(0, 1, 0));

	Eigen::Matrix3d rotation_matrix1;
	Eigen::Matrix3d rotation_matrix2;
	Eigen::Matrix3d rotation_matrix3;

	Eigen::Vector3d worldPoint(0.0, 0.0, 0.0);

	while (char(cv::waitKey(1) != 27))
	{
		utils::DeviceTimer d_t_total;
		// std::cout << "\033[H";

		rs2::frameset data = pipe.wait_for_frames();
		rs2::frameset aligned_frames = aligned.process(data);
		rs2::frame color = aligned_frames.get_color_frame();
		rs2::depth_frame depth_frame = aligned_frames.get_depth_frame();
		const int w = color.as<rs2::video_frame>().get_width();
		const int h = color.as<rs2::video_frame>().get_height();
		cv::Mat image(cv::Size(w, h), CV_8UC3, (void *)color.get_data());

		// frame = image;
		// imgs_batch.emplace_back(frame.clone());

		// task(yolo, param, imgs_batch, delay_time, batchi, is_show, is_save, depth_frame,flag_status, ball_coordinate);
		// imgs_batch.clear();
		if (imgs_batch.size() < param.batch_size) // get input
		{
			frame = image;
			if (frame.empty())
			{
				sample::gLogWarning << "no more video or camera frame" << std::endl;
				break;
			}
			else
			{
				imgs_batch.emplace_back(frame.clone());
			}
		}
		else // infer
		{
			task(yolo, param, imgs_batch, delay_time, 
			// batchi, 
			is_show, is_save, depth_frame,flag_status, ball_coordinate);
			imgs_batch.clear(); // clear
			sample::gLogInfo << imgs_batch.capacity() << std::endl;
			// batchi++;
		}

		angle[0] = cmr_para.yaw_ang();
		camera_Point << ball_coordinate[0], ball_coordinate[1], ball_coordinate[2];
		cameraPose << Eigen::Vector3d((R * cos(angle[0]) + 13.7), (R * sin(angle[0]) + 35), (cmr_para.z() + 12));

		Eigen::AngleAxisd rotation_vector1(angle[0], Eigen::Vector3d(1, 0, 0));
		Eigen::AngleAxisd rotation_vector2(angle[1], Eigen::Vector3d(0, 1, 0));
		Eigen::AngleAxisd rotation_vector3(angle[2], Eigen::Vector3d(0, 0, 1));

		rotation_matrix1 = rotation_vector1.matrix();
		rotation_matrix2 = rotation_vector2.matrix();
		rotation_matrix3 = rotation_vector3.matrix();

		worldPoint = rotation_matrix3 * rotation_matrix2 * rotation_matrix1 * camera_Point + cameraPose;
		printf("Point in world coordinates: \t%f\t%f\t%f\n", worldPoint(0), worldPoint(1), worldPoint(2));

		// for (int i = 0; i < 3; i++)
		// {
		// 	ball_coordinate_string += std::to_string(ball_coordinate[i]);
		// 	if (i == 0)
		// 		ball_coordinate_string += "x";
		// 	if (i == 1)
		// 		ball_coordinate_string += "y";
		// 	if (i == 2)
		// 		ball_coordinate_string += "z%";
		// }
		// std::cout << ball_coordinate_string << std::endl;

		// fpsprint
		ball_coordinate_string.clear();
		float t_total = d_t_total.getUsedTime();
		std::cout << std::fixed;
		std::cout.precision(2);
		std::cout << "fps = " << (float)(1000 / t_total) << " \t " << std::endl;
		std::cout << "status:" << flag_status << std::endl;
	}
	return 0;
}

// if (imgs_batch.size() < param.batch_size) // get input
// {
// 	frame = image;
// 	if (frame.empty())
// 	{
// 		sample::gLogWarning << "no more video or camera frame" << std::endl;
// 		task(yolo, param, imgs_batch, delay_time, batchi, is_show, is_save, depth_frame);
// 		imgs_batch.clear(); // clear
// 		// sample::gLogInfo << imgs_batch.capacity() << std::endl;
// 		batchi++;
// 		break;
// 	}
// 	else
// 	{
// 		imgs_batch.emplace_back(frame.clone());
// 	}
// }
// else // infer
// {
// 	task(yolo, param, imgs_batch, delay_time, batchi, is_show, is_save, depth_frame);
// 	imgs_batch.clear(); // clear
// 	sample::gLogInfo << imgs_batch.capacity() << std::endl;
// 	batchi++;
// }