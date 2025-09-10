# ROBOCON 23rd "颗粒归仓" 赛项视觉代码

## 项目简介

本项目为 ROBOCON 2023 “颗粒归仓” 赛项的视觉处理代码，主要实现了基于深度学习的目标检测、追踪、串口通信等功能，适用于机器人视觉系统。项目包含数据采集、标注、训练、推理、以及与机器人控制系统的集成。

## 主要依赖库及版本

- **OpenCV**：4.8.0
- **Eigen3**：推荐3.4及以上
- **TensorRT**：8.5.1.7
- **realsense2**：官方Linux SDK
- **CUDA Toolkit**：11.8
- **Boost**：1.83.0
- **Python**：3.11.5（部分辅助脚本和模型训练/推理）
- **Ultralytics YOLO**：用于辅助图像标注和模型训练

## 主要文件夹功能

- **src/**：C++主程序源码，包括视觉处理、串口通信、控制逻辑等。
- **include/**：头文件及通用模块，包含算法、数据结构、串口等相关定义。
- **python/**：Python工具脚本，包括数据采集、标注、分割、训练等辅助功能。
  - `record.py`：录制视频并切分为图像，保存到指定文件夹。
  - `label.py`：辅助图像标注，结合YOLO模型自动标注和人工修正。
  - `divide.py`：将标注好的数据集划分为训练集、测试集、推理集等。
  - `train.py`：训练YOLO模型并导出ONNX模型。
- **3rdparty/**：第三方库，如OpenCV、Eigen、TensorRT、Boost等的本地构建或安装目录。
- **dataset/**：数据集存放目录，包含原始视频、图像、标签、分割后的数据集等。
- **tools/**：CMake工具链及模型转换工具等。
- **build/**：CMake构建输出目录。

## CMakeLists.txt 主要配置说明

- 设置C++17标准，支持CUDA编译。
- 配置OpenCV、Eigen3、TensorRT、realsense2等第三方库的查找与链接。
- 支持Python3嵌入式调用（如需要）。
- 自动递归添加 `include/` 和 `src/` 下的所有子目录作为构建目标。
- 输出二进制文件到 `bin/` 目录，安装相关文件到 `lib/`、`include/` 等目录。


