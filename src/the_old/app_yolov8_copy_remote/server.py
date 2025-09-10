# import pyrealsense2 as rs
# import socket
# import cv2
# import numpy as np
# import struct
 
# # 配置 RealSense 相机
# pipeline = rs.pipeline()
# config = rs.config()
# config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
 
# # 开始捕获视频
# pipeline.start(config)
 
# # 配置 UDP 服务器
# UDP_IP = "127.0.0.1"  # 目标计算机的 IP 地址
# UDP_PORT = 5005
# sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
 
# while True:
#     # 获取帧
#     frames = pipeline.wait_for_frames()
#     color_frame = frames.get_color_frame()

#     # 将帧转换为 OpenCV 图像
#     color_image = np.asanyarray(color_frame.get_data())
 
#     # 显示图像
#     cv2.imshow('RealSense server', color_image)
 
#     # 将图像转换为字符串并发送到目标计算机
#     # data = color_image.tostring()
 
#     # 将图像转换为JPEG格式
#     _, jpeg_image = cv2.imencode('.jpg', color_image)
#     data = jpeg_image.tobytes()
#     # 【定义文件头、数据】
#     fread = struct.pack('i', len(data))
#     # 【发送文件头、数据】
#     sock.sendto(fread, (UDP_IP, UDP_PORT))
#     # 每次发送x字节，计算所需发送次数
#     pack_size = 65507
#     send_times = len(data) // pack_size + 1
#     for count in range(send_times):
#         if count < send_times - 1:
#             sock.sendto(data[pack_size * count:pack_size * (count + 1)], (UDP_IP, UDP_PORT))
#         else:
#             sock.sendto(data[pack_size * count:],(UDP_IP, UDP_PORT))
#     # sock.sendto(data, (UDP_IP, UDP_PORT))
 
#     # 按下 ESC 键退出循环
#     if cv2.waitKey(1) == 27:
#         break
 
# # 停止捕获视频并关闭窗口
# pipeline.stop()
# cv2.destroyAllWindows()
# # 请修改这段python代码，按照代码中color_image的图像传输方法传输深度图

import pyrealsense2 as rs
import socket
import cv2
import numpy as np
import struct
import numpy as np

# 配置 RealSense 相机
pipeline = rs.pipeline()
config = rs.config()
# 启用颜色流和深度流
config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)

# 开始捕获视频
profile = pipeline.start(config)

# 配置 UDP 服务器
UDP_IP = "127.0.0.1"  # 目标计算机的 IP 地址
UDP_PORT = 5005
sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

while True:
    # 获取帧
    frames = pipeline.wait_for_frames()
    align = rs.align(rs.stream.color)
    aligned_frames = align.process(frames)
    color_frame = aligned_frames.get_color_frame()
    depth_frame = aligned_frames.get_depth_frame()
    
    if not color_frame or not depth_frame:
        continue

    # 将颜色帧转换为 OpenCV 图像
    color_image = np.asanyarray(color_frame.get_data())
    # 将深度帧转换为伪彩色图像，以便可视化和传输
    # depth_color_frame = rs.colorizer().colorize(depth_frame)
    depth_color_image = np.asanyarray(depth_frame.get_data())
    print(depth_color_image)

    # 显示图像
    # cv2.imshow('RealSense Color Image', color_image)
    # cv2.imshow('RealSense Depth Image', depth_color_image)

    # 对颜色和深度图像进行JPEG压缩
    _, jpeg_color_image = cv2.imencode('.jpg', color_image)
    _, jpeg_depth_image = cv2.imencode('.jpg', depth_color_image)
    
    # 为颜色和深度图像创建单独的数据包
    color_data = jpeg_color_image.tobytes()
    depth_data = jpeg_depth_image.tobytes()
    
    # 分别为颜色和深度数据发送头信息
    color_fread = struct.pack('ii', ord('C'), len(color_data))
    depth_fread = struct.pack('ii', ord('D'), len(depth_data))
    
    # 发送颜色数据
    sock.sendto(color_fread, (UDP_IP, UDP_PORT))
    pack_size = 65507
    send_times = len(color_data) // pack_size + 1
    for count in range(send_times):
        start = pack_size * count
        end = start + pack_size
        sock.sendto(color_data[start:end if count < send_times - 1 else None], (UDP_IP, UDP_PORT))
    
    # 发送深度数据
    sock.sendto(depth_fread, (UDP_IP, UDP_PORT))
    send_times = len(depth_data) // pack_size + 1
    for count in range(send_times):
        start = pack_size * count
        end = start + pack_size
        sock.sendto(depth_data[start:end if count < send_times - 1 else None], (UDP_IP, UDP_PORT))

    print(len(color_data), len(depth_data))
    # 按下 ESC 键退出循环
    if cv2.waitKey(1) == 27:
        break

# 停止捕获视频并关闭窗口
pipeline.stop()
cv2.destroyAllWindows()
