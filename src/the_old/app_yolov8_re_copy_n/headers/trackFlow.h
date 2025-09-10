#pragma once

namespace trackFlow{
	using track_ptr = std::shared_ptr<Track>;
	std::vector<cv::Mat> imgsBatch;
	std::vector<std::vector<Detection>> detectionss;
	class trackFlow{
		YOLOV8 yolo;
		std::vector<unsigned char> trt_file;
		std::unique_ptr<BoTSORT> trackerF, trackerB;
		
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
			trackerF = std::make_unique<BoTSORT>(BoTSortConfigFilePath);
			trackerB = std::make_unique<BoTSORT>(BoTSortConfigFilePath);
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
		auto run(cv::Mat &imgF, cv::Mat &imgB)
		{
			// front yolo
			yolo.reset();
			imgsBatch.clear();
			imgsBatch.emplace_back(imgF);
			yolo_task();
			auto &&objectssF=yolo.getObjectss();
			// back yolo
			yolo.reset();
			imgsBatch.clear();
			imgsBatch.emplace_back(imgB);
			yolo_task();
			auto &&objectssB=yolo.getObjectss();
			
			auto detectionsF = BoxesToDetections(objectssF[0]);
			auto detectionsB = BoxesToDetections(objectssB[0]);
			auto tracksF = trackerF->track(detectionsF, imgF.clone());
			auto tracksB = trackerB->track(detectionsB, imgB.clone());
			return std::tuple(tracksF, tracksB);
		}
	};
	
};

// trackFlow::trackFlow track_flow(SetParam(), std::string("trtmodel/yolov8m_v3.trt"), std::string("./config"));
