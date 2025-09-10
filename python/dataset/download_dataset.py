from roboflow import Roboflow
rf = Roboflow(api_key="l0ZQJ66F2MISxr3o8gWX")
project = rf.workspace("yolov8-inuiq").project("2024rc_yolov8_od_v2")
version = project.version(8)
dataset = version.download("yolov8")