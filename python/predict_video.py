from ultralytics import YOLO
import pyrealsense2 as rs
import numpy as np
import cv2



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
        self.config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16,  fps)
        # self.align = rs.align(rs.stream.color) # depth2rgb
        self.pipeline.start(self.config)  # 开始连接相机
 
 
    def get_frame(self):
        frames = self.pipeline.wait_for_frames() # 获得frame (包括彩色，深度图)
        # 创建对齐对象
        align_to = rs.stream.color            # rs.align允许我们执行深度帧与其他帧的对齐
        align = rs.align(align_to)            # “align_to”是我们计划对齐深度帧的流类型。
        aligned_frames = align.process(frames)
        # 获取
        depth_frame = aligned_frames.get_depth_frame()  # aligned_depth_frame是对齐的深度图
        color_frame = aligned_frames.get_color_frame()
        #colorizer = rs.colorizer()
        depth_image = np.asanyarray(depth_frame.get_data())
        color_image = np.asanyarray(color_frame.get_data())
        #colorizer_depth = np.asanyarray(colorizer.colorize(aligned_depth_frame).get_data())
        return color_image, depth_image                         #,colorizer_depth
 
    def release(self):
        self.pipeline.stop()

if __name__=='__main__':
    fps, w, h = 30, 1280, 720
    cam = Camera(w, h, fps)
    # model = YOLO("/home/rc/Projects/yolov8/yolov8/python/dataset/model/best.pt")
    model = YOLO("/home/rc/Projects/yolov8/yolov8/python/this_is_a_Pt.pt")
    while True:
        color_image, depth_image = cam.get_frame() # 读取图像帧，包括RGB图和深度图
        results = model.predict(source=color_image)

        # x = 0
        # y = 0
        # for result in results:
        #     xywhs = result.boxes.xywh
        #     if len(xywhs) != 0:
        #         for xywh in xywhs:
        #             x = int(xywh[0])
        #             y = int(xywh[1])
        #             w = int(xywh[2])
        #             h = int(xywh[3])
                
        #             cv2.circle(color_image, (x, y), 5, (0,255,0), -1)
        #             color_image = cv2.rectangle(color_image, (int(x-w/2), int(y-h/2)), (int(x+w/2), int(y+h/2)), (0, 255, 0))
        #             cv2.putText(color_image, 'x:'+str(x)+' y:'+str(y), (x+10,y+10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,255,255), 1, cv2.LINE_AA)
        #             cv2.putText(color_image, "Distance/cm:"+str(depth_image[y, x]), (x-10, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, [255, 0, 255])
        #     else:
        #         pass
        cv2.imshow('RealSense', color_image)

        key = cv2.waitKey(1)
        if key & 0xFF == 27:
            cv2.destroyAllWindows()
            break
    # cam.release()
 