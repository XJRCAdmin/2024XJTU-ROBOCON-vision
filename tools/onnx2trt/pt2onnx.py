from ultralytics import YOLO
YOLO("/home/rc/Projects/yolov8/yolov8/tools/onnx2trt/model/pt/yolov8m_7_10_last.pt").export(format="onnx")