### 功能说明
|文件|功能|
|:-:|:-|
|record.py | 录制视频，保存视频，切分出图像，命名数据名称，放置于对应的图像源文件夹中 |
|label.py  | yolov8模型辅助下，为图像源文件夹中的图像打标签，并且导出为txt，放置于同级目录label文件夹中|
|divide.py | 选择一个或多个“图像-标签”文件夹，划分成训练集，测试集，预测集（可选），并且命名为数据集|
|train.py  | 选择一组数据集，进行训练，生成onnx，并利用控制台命令再次转为trt|
<!-- |log.txt   | 记录所有数据集是分别基于哪几个“图像-标签”文件夹产生的| -->
### 数据目录结构
> 文件夹与video名称在生成前指定，label.txt与image.jpg名称是初始切分时的时间戳
```
    dataset
        -video
            -vid1.mp4
            -...
        -img_lbl
            -name1
                -images
                    -pics1.jpg
                    -...
                -labels
                    -label.txt
                    -...
        -dateset
            -name1
                -train
                    -images
                        -pics1.jpg
                        -...
                    -labels
                        -label.txt
                        -...
                -test
                -infer
            -name2
            -...
            <!-- -log.txt -->
        -model
            -onnx
            -trt
```
