import time 
import pyrealsense2 as rs
import numpy as np
import cv2
from divide import *

class Camera(object):
    '''
    realsense相机处理类
    '''
    def __init__(self, width=1280, height=720, fps=30):
        self.width = width
        self.height = height
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, fps)
        self.pipeline.start(self.config)  # 开始连接相机

    def get_frame(self):
        frames = self.pipeline.wait_for_frames() # 获得frame (包括彩色，深度图)
        color_frame = frames.get_color_frame()
        color_image = np.asanyarray(color_frame.get_data())
        return color_image
 
    def release(self):
        self.pipeline.stop()

if __name__=='__main__':
    # 图像文件所在路径
    fname=input('请输入切分出图像文件文件夹名称')
    src_videofolder = '/home/rc/Projects/yolov8/yolov8/python/dataset/img_label/'+fname+'/'
    clear_folder(src_videofolder)
    # 指定每几帧采集一次图像 fps/framrate = 每秒采集的图像数量
    framcounter = 0
    # 初始化参数
    fps, w, h = 30, 1280, 720
    cam = Camera(w, h, fps)
    print('录制请按s, 暂停或继续请按p, 完成录制请按q, 放弃录制请按Esc')
    flag_V = 0
    cv2.namedWindow('RealSense', cv2.WINDOW_AUTOSIZE)
    
    # 定义视频写入对象
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter('output.mp4', fourcc, fps, (w, h))

    while True:
        color_image = cam.get_frame() # 读取RGB图
        framcounter += 1
        key = cv2.waitKey(1)
        if key & 0xFF == ord('s'):
            print('...录制视频中...')
            flag_V = 1
        elif key & 0xFF == ord('p'):
            print('...录制暂停...')
            if flag_V == 2:
                flag_V = 1
            else:
                flag_V = 2
        elif key & 0xFF == ord('q'):
            print('...录制结束...')
            cv2.destroyAllWindows()
            break
        elif key & 0xFF == 27:
            print('...放弃录制...')
            exit(0)
        
        img_onshow=color_image.copy()
        Notes = ""
        if flag_V == 1:
            Notes = "RECORDING"
            out.write(color_image)  # 将每一帧写入视频
        elif flag_V == 2:
            Notes = "PAUSE"
        elif flag_V == 0:
            Notes = "record:S pause:P finish:Q abandon:Esc"
        retval, baseLine = cv2.getTextSize(Notes, cv2.FONT_HERSHEY_SIMPLEX, 1, 1)
        topleft = (40, 40-retval[1])
        bottomright = (topleft[0] + retval[0], topleft[1] + retval[1])
        cv2.rectangle(img_onshow, (topleft[0], topleft[1] - baseLine), bottomright,thickness=-1, color=(255,255,255))
        cv2.putText(img_onshow, Notes, (40,40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,0,0), 1, cv2.LINE_AA)
        cv2.imshow('RealSense', img_onshow)
    cam.release()
    out.release()  # 释放视频写入对象
