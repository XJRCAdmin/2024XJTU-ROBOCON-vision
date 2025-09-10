from ultralytics import YOLO

# Initialize the YOLO model
model = YOLO("/openbayes/home/Projects/yolov8/yolov8m.pt")

# Tune hyperparameters on COCO8 for 30 epochs
model.tune(data="/openbayes/home/Projects/yolov8/2024rc_yolov8_od_v2-9/data.yaml", epochs=30, iterations=300, optimizer="AdamW", plots=False, save=False, val=False)