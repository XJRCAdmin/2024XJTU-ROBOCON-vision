#pragma once

#include<cassert>

namespace trackFlow{
	using track_ptr = std::shared_ptr<Track>;
	std::vector<cv::Mat> imgsBatch;
	class trackFlow{
		YOLOV8 yolo;
		std::vector<unsigned char> trt_file;
		size_t batch_size;
		std::vector<std::unique_ptr<BoTSORT>> trackers;
		int t_i;
	public:
		trackFlow(const trackFlow &trackFlow) = delete;
		trackFlow(const trackFlow &&trackFlow) = delete;
		trackFlow(
			utils::InitParameter param,
			std::string model_path,
			std::string BoTSortConfigFilePath
		):
			yolo(param)
		{
			batch_size = param.batch_size;
			printf("Start To Init YOLO\n");
			// init trt_engine for yolo
			trt_file = utils::loadModel(model_path);
			if (trt_file.empty())
			{
				sample::gLogError << "trt_file is empty!" << std::endl;
				exit(1);
			}
			// init model
			if (!yolo.init(trt_file))
			{
				sample::gLogError << "initEngine() ocur errors!" << std::endl;
				exit(1);
			}
			yolo.check();
			imgsBatch.reserve(param.batch_size);
			sample::gLogInfo << imgsBatch.capacity() << std::endl;
			printf("Initialization of YOLO finished\n");

			// init tracker for each camera
			assert(batch_size >= 0);
			printf("Start To Init BotSORT Tracker\n");
			for(int i = 0; i < batch_size; i ++)
				trackers.emplace_back(std::make_unique<BoTSORT>(BoTSortConfigFilePath));
			printf("Initialization of BotSORT Tracker finished\n");
		}
		void yolo_task(){
			// TIMER_SMT("task:copy", 
			yolo.copy(imgsBatch);
			// )
			// TIMER_SMT("task:preprocess", 
			yolo.preprocess(imgsBatch);
			// )
			// TIMER_SMT("task:infer",
			yolo.infer();
			// )s
			// TIMER_SMT("task:postprocess",
			yolo.postprocess(imgsBatch);
			// )
		}
		
		std::vector<Detection> BoxesToDetections(std::vector<utils::Box> &OEF)
		{
			std::vector<Detection> detections;
			/*
				OEF: Object Each Frame
				objects are wrapped in two vector
				the first vector: "std::vector<utils::Box>"(OEF) is the objects tjat appeared in each frame in "img_batches" (updated in main cpp code)
			*/
			for(const auto &obj: OEF)
				detections.emplace_back(
					(Detection){
					cv::Rect_<float>(obj.top, obj.left, (obj.right-obj.left), (obj.bottom-obj.top)), 
					obj.label, 
					obj.confidence
				});
			return detections;
		}
		// run detection and track on sigle frame
		auto run(cv::Mat &img)
		{
			yolo.reset();
			imgsBatch.clear();
			imgsBatch.emplace_back(img);
			yolo_task();
			auto &&objectss=yolo.getObjectss();
			auto &&detections = BoxesToDetections(objectss[0]);
			return trackers[t_i]->track(detections, img.clone());
		}
		// run on multiple frams
		template<typename ...T>
		auto run(T && ...imgs)
		{
			t_i = -1;
			assert(sizeof...(T) <= trackers.size());
			return std::tuple((++t_i, run(imgs))...);
			t_i = 0;
		}
		template<typename ...T>
		auto run_multi(T &&...imgs)
		{
			assert(sizeof...(imgs) == batch_size);
			yolo.reset();
			imgsBatch.clear();
			(void)std::initializer_list<int>{
				(imgsBatch.emplace_back(imgs.clone()), 0)...
			}
			yolo_task();
			auto &&objectss=yolo.getObjectss();
			for(int i = 0; i < batch_size; i ++){
				auto &&detections = BoxesToDetections(objectss[i]);
				tracker[i]->track(detections, imgsBatch[i]);
			}
			return tracker;
		}
	};
	
};

// trackFlow::trackFlow track_flow(SetParam(), std::string("trtmodel/yolov8m_v3.trt"), std::string("./config"));
