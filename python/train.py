from ultralytics import YOLO

model = YOLO("./runs/detect/train3/weights/last.pt")
results = model.train(data="/home/rc/Projects/yolov8/yolov8/python/dataset/2024rc_yolov8_od_v2-8/data.yaml", epochs=300, imgsz=640, batch=32, save=True, save_period=30, weight_decay=0.005, resume=True) # train the model
# metrics = model.val()  # evaluate model performance on the validation set
# results = model("/home/deh/下载/yolov8/MakeDataset/splited_complex/train/images/redball_complex4.png")  # predict on an image
path = model.export(format="onnx")  # export the model to ONNX format

"""——————————————————————————————————————————训练参数调整——————————————————————————————————————————"""
# data, epochs, imgsz, batch, save, save_period, resume(配合save/save_period使用)
# ——————————————————————————————————————————以下是可以尝试的参数
## weight_decay(=0.0005) —————— L2 正则化项，对大权重进行惩罚，以防止过度拟合。

"""——————————————————————————————————————————终端命令——————————————————————————————————————————"""
# 在主机上训练时请使用命令，这样的训练过程的终端将会输出在同目录output.log下
# nohup python3 ./train.py > train_output.log 2>&1 &

# 在训练时实时查看训练过程
# tail -f train_output.log

