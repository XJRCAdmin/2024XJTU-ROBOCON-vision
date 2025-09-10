#pragma once

namespace trackFlow{
	using track_ptr = std::shared_ptr<Track>;
	std::vector<cv::Mat> imgsBatch;
	std::vector<std::vector<Detection>> detectionss;
	class trackFlow{
		YOLOV8 yolo;
		std::vector<unsigned char> trt_file;
		std::unique_ptr<BoTSORT> tracker;
		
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

			printf("Start To Init BotSORT Tracker\n");
			tracker = std::make_unique<BoTSORT>(BoTSortConfigFilePath);
			printf("Initialization of BotSORT Tracker finished\n");
		}
		void yolo_task(){
			TIMER_SMT("task:copy", 
			yolo.copy(imgsBatch);)
			TIMER_SMT("task:preprocess", 
			yolo.preprocess(imgsBatch);)
			TIMER_SMT("task:infer",
			yolo.infer();)
			TIMER_SMT("task:postprocess",
			yolo.postprocess(imgsBatch);)
		}
		
		std::vector<Detection> BoxesToDetections(std::vector<utils::Box> &OEF)
		{
			std::vector<Detection> detections;
			detections.clear();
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

		template<typename ...Fx>
		auto run(Fx &&...imgs)
		->std::vector<std::vector<track_ptr>>
		{
			imgsBatch.clear();
			imgsBatch.emplace_back(imgs...);
			yolo.reset();
			yolo_task();
			auto &&objectss=yolo.getObjectss();
			detectionss.clear();
			for(int i = 0; i < objectss.size(); i ++)
				detectionss.emplace_back(BoxesToDetections(objectss[i]));
			std::vector<std::vector<track_ptr>> trackss;
			for(int i = 0; i < objectss.size(); i ++)
				trackss.emplace_back(tracker->track(detectionss[i], imgsBatch[i].clone()));
			return trackss;
		}
	};
	
};

// trackFlow::trackFlow track_flow(SetParam(), std::string("trtmodel/yolov8m_v3.trt"), std::string("./config"));
