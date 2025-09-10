import os
import cv2
from ultralytics import YOLO
from divide import *

label_color=[(255,255,255), (255,0,0), (255,0,255), (0,0,255)] # Scalar:(B,G,R)
label_name = ['white', 'blue_ball', 'purple_ball', 'red_ball']
def draw_rect_label(img, label_index, rect):
    cv2.rectangle(img, rect[0], rect[1], color=(label_color[label_index]), thickness=2)
    cv2.putText(img, str(label_index)+':'+label_name[label_index], (rect[0][0], rect[0][1]-10 if rect[0][1]-10 > 0 else 0),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7,label_color[label_index], 1, cv2.LINE_AA)

# ORects 表示在一张图像上显示的所有矩形框，附带显示颜色与标签的控制，以及
class Orects:
    def __init__(self, typenum:int=9):
        self.typenum = typenum
        self.rects = [list() for i in range(self.typenum)]
    def reset(self):
        self.rects = [list() for i in range(self.typenum)]
    def addrect(self, type:int, el:list): # element [[x1, y1], [x2, y2]]
        if type >= self.typenum:
            print('不存在的标注类型')
            return 
        if el[0][0] > el[1][0]:
            el[0][0], el[1][0] = el[1][0], el[0][0]
        if el[0][1] > el[1][1]:
            el[0][1], el[1][1] = el[1][1], el[0][1]
        print(f"add:{type} {el}")
        self.rects[type].append(el)
    def if_inside_del(self, x, y):
        for i in range(self.typenum):
            j = 0
            while j < len(self.rects[i]):
                rect = self.rects[i][j]
                if x >= rect[0][0] and x <= rect[1][0] and y >= rect[0][1] and y <= rect[1][1]:
                    print("del:", self.rects[i].pop(j))
                else:
                    j += 1
    def draw(self, img):
        for i, types in enumerate(self.rects):
            for rect in types:
                draw_rect_label(img, i, rect)

    def ToLabels(self, imgw:int, imgh:int) -> str:
        labels = ""
        for type, types in enumerate(self.rects):
            for rect in types:
                labels += "{:d} {:.6f} {:.6f} {:.6f} {:.6f}\n".format(
                    type,
                    1.*(rect[0][0] + rect[1][0])/2/imgw,
                    1.*(rect[0][1] + rect[1][1])/2/imgh,
                    1.*(rect[1][0] - rect[0][0])/imgw,
                    1.*(rect[1][1] - rect[0][1])/imgh)
        return labels
    def load_from_txt(self, imgw:int, imgh:int, label_file:str):
        with open(label_file) as ifl:
            while True:
                line = ifl.readline()
                if not line:
                    break
                lbl, cx, cy, w, h = (float(s) for s in line.split(' '))
                self.rects[int(lbl)].append([[
                    int((cx-w/2)*imgw), int((cy-h/2)*imgh)],[
                    int((cx+w/2)*imgw), int((cy+h/2)*imgh)]])
                print(int(lbl), self.rects[int(lbl)][-1])
        
class Marker:
    """
    Global
    """
    with_yolo = 1       
    label_type = 0      # 正在进行标注的标签类别
    is_modified = 0     # 标记是否被改变
    """
    Image Window
    """
    winname = ""
    img_path = ""
    label_path= ""
    w, h = 0, 0
    img_base = None     # 原图像
    img_marked = None   # 标记结果对应的图像
    selectRect = Orects()    # yolo标记的图像或者之前标注过的图像，只可删减，不可增加
    markRect = Orects()      # 主动标记的图象，可增可删
    
    # load_img() 属于Image Window，但被放置在public interface中
    
    @staticmethod
    def update():
        __class__.img_marked = __class__.img_base.copy()
        __class__.selectRect.draw(__class__.img_marked)
        __class__.markRect.draw(__class__.img_marked)
        cv2.imshow(__class__.winname, __class__.img_marked)
    """
    Mouse Event Control
    """
    img_onshow = None                   # 实时显示的图像
    state = 0                           # 标记状态，0表示不在标记，1表示已经标记了一个点，正在标记
    cache_rect = [[0, 0], [0, 0]]                 # 记录正在标记的rect

    @staticmethod
    def MouseEventCtrl(event, x, y, flags, param): # 监听MouseEvent
        # 记录rect
        if event == cv2.EVENT_FLAG_LBUTTON:
            if __class__.state == 0:
                    __class__.state = 1
                    __class__.cache_rect[0] = [x, y]
            elif __class__.state ==  1:
                    __class__.state = 0
                    __class__.cache_rect[1] = [x, y]
                    __class__.markRect.addrect(__class__.label_type, __class__.cache_rect.copy())
                    draw_rect_label(__class__.img_marked, __class__.label_type, __class__.cache_rect)
                    __class__.is_modified = 1
        elif event == cv2.EVENT_FLAG_RBUTTON:
            if __class__.state == 1:
                __class__.state = 0
            elif __class__.state == 0:
                __class__.img_marked = __class__.img_base.copy()
                __class__.selectRect.if_inside_del(x, y)
                __class__.markRect.if_inside_del(x, y)
                __class__.update()
                __class__.is_modified = 1
        # real-time 显示
        __class__.img_onshow = __class__.img_marked.copy() # flushing image based on marked image
        if __class__.state == 0:
            cv2.line(__class__.img_onshow, (x, __class__.h), (x, 0), color=(255, 255, 255), thickness=2)
            cv2.line(__class__.img_onshow, (__class__.w, y), (0, y), color=(255, 255, 255), thickness=2)
            cv2.putText(__class__.img_onshow, str(__class__.label_type)+':'+label_name[__class__.label_type], (x, y-10 if y-10 > 0 else 0),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, label_color[__class__.label_type], 1, cv2.LINE_AA)
        elif __class__.state == 1:
            draw_rect_label(__class__.img_onshow, __class__.label_type, [__class__.cache_rect[0], [x, y]])
        cv2.imshow(__class__.winname, __class__.img_onshow)
    """
    Yolo Model
    """
    model = None    # yolov8 模型
    
    # load_model() 属于Yolo Model，但被放置在public interface中
    
    @staticmethod
    def infer() -> Orects:
        ret = Orects()
        results = __class__.model.predict(__class__.img_base)
        for result in results:
            # print(result.boxes)
            for i in range(len(result.boxes.xywh)):
                x = int(result.boxes.xywh[i,0])
                y = int(result.boxes.xywh[i,1])
                w = int(result.boxes.xywh[i,2])
                h = int(result.boxes.xywh[i,3])
                ret.addrect(int(result.boxes.cls[i])+1, [[int(x-w/2), int(y-h/2)], [int(x+w/2), int(y+h/2)]])
        return ret
    """
    public interfaces
    """
    
    @staticmethod
    def load_model(path_to_model) -> None:
        print("Loading yolov8 model...")
        __class__.model = YOLO(path_to_model)
        print("..Done")
    
    @staticmethod
    def load_img(img_path) -> None:
        __class__.img_path = img_path
        __class__.winname = fsys(img_path).n()
        __class__.img_base = cv2.imread(img_path)
        __class__.h, __class__.w = __class__.img_base.shape[:2]
        __class__.img_marked = __class__.img_base.copy()
        cv2.namedWindow(Marker.winname, cv2.WINDOW_GUI_NORMAL | cv2.WINDOW_FULLSCREEN)
        cv2.imshow(Marker.winname, __class__.img_marked)
        cv2.setMouseCallback(Marker.winname, Marker.MouseEventCtrl)
        __class__.is_modified = 0
        __class__.label_path = f'{fsys(__class__.img_path).pf().pf().p}/labels/{fsys(__class__.winname).nws()}.txt'
        print(__class__.winname+':')
        if os.path.isfile(__class__.label_path):
            __class__.with_yolo = 0
            print(f'检测到{__class__.winname}有对应标签文件，加载标签文件')
            print('yolo模型辅助预测关闭')
            __class__.selectRect.load_from_txt(__class__.w,__class__.h, __class__.label_path)
            __class__.update()
        else:
            if __class__.with_yolo == 1:
                __class__.selectRect = __class__.infer()
                __class__.update()

    @staticmethod
    def yolo_on_off():
        __class__.with_yolo = 0 if __class__.with_yolo == 1 else 1
        if __class__.with_yolo == 1:
            print('yolo模型辅助预测开启')
            __class__.selectRect = __class__.infer()
            __class__.update()
        else:
            print('yolo模型辅助预测关闭')
            __class__.selectRect = Orects()
            __class__.update()
    
    @staticmethod
    def write_label():
        if __class__.is_modified == 1:
            with open(__class__.label_path, "w") as ofl:
                ofl.write(__class__.selectRect.ToLabels(__class__.w, __class__.h) + 
                        __class__.markRect.ToLabels(__class__.w, __class__.h))
        else:
            print(f'未改动{Marker.winname}')

if __name__ == '__main__':
    Marker.load_model("/home/rc/Projects/yolov8/yolov8/tools/onnx2trt/model/pt/yolov8m_5_9.pt")            #加载Marker中的yolov8模型
    img_label_path = "/home/rc/Projects/yolov8/yolov8/python/dataset/imgs"            #图像/标注文件存放的路径
    All_Source = FolderFile(img_label_path)             #从路径中读取出所有文件夹
    print('可以标定的图像文件夹')
    for folder in All_Source.files:
        print(folder)
    ToMark = input("请输入欲标定的数据文件名称")
    # ToMark = 'FLASH'
    path_img = f"{img_label_path}/{ToMark}/images/"      #存放待标注图像文件的路径
    path_mark = f"{img_label_path}/{ToMark}/labels/"     #存放标注txt文件的路径
    FF_img = FolderFile(path_img)                        #读取等待标注的图像文件
    iter_i = 0
    while True:
        if iter_i >= FF_img.num:                        #终止条件：所有图像均标注完成，或者按Esc退出
            print("所有图像均标注完成")
            break
        # 设置cv2窗口图像为正在标定的图像名称                    载入图像
        Marker.load_img(FF_img.files[iter_i])
        # 监听全局键盘输入
        KeyBoardInput = 0
        while True:
            KeyBoardInput = cv2.waitKey(0) & 0xFF
            if KeyBoardInput == 27:                      # Esc:退出标注
                exit(0)
            elif KeyBoardInput == 114:                   # 'r’:重做此张图像
                Marker.load_img(FF_img.files[iter_i])
            elif KeyBoardInput == 115:                   # 's':保存此张图像
                Marker.write_label()
            elif KeyBoardInput == 97:                    # 'a':上一张
                if iter_i == 0:
                    continue
                iter_i -= 2
                break
            elif KeyBoardInput == 100:                   # 'd':下一张图像
                break
            elif KeyBoardInput == 119:                   # ‘w':打开/关闭yolov8辅助，后续增强为打开/关闭基于原有标签
                Marker.yolo_on_off()
            else:                     # 按数字输入标签数0-9
                if KeyBoardInput >= ord('0') and KeyBoardInput <= ord('9'):
                    Marker.label_type = KeyBoardInput - ord('0')
        # 将所得写入标签文件
        Marker.write_label()
        cv2.destroyAllWindows()
        iter_i += 1
