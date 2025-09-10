import os
import shutil
import random

class FolderFile:
    def __init__(self, path=""):
        if path == "":
            self.files=[]
            self.num=0
            return
        self.files = os.listdir(path)
        self.files.sort()
        self.num = len(self.files)
        for i in range(self.num):
            self.files[i] = f'{path}/{self.files[i]}'
    def append(self, ano):
        self.files += ano.files
        self.files.sort()
        self.num = len(self.files)

class fsys:
    def __init__(self, path) -> None:
        self.p = path # path
    def n(self): #name
        return self.p[self.p.rfind('/')+1:]
    def s(self)->str: #suffix
        return self.p[self.p.rfind('.')+1:]
    def nws(self): # name without suffix
        return self.p[self.p.rfind('/')+1:self.p.rfind('.')]
    def f(self): #current folder
        return self.p[:self.p.rfind('/')]
    def pf(self): #parent folder
        if self.p.rfind('/') == len(self.p)-1:
            self.p = self.p[:-1]
        self.p = self.p[:self.p.rfind('/')]
        return self

def clear_folder(path:str):
    if os.path.exists(path):
        for file in FolderFile(path).files:
            if os.path.isfile(file):
                os.remove(file)
                # print(f'remove {file}')
    else:
        os.makedirs(path)

def divide(root_dir:str, src_dirs:list, dst_dir:str, div={'train':7, 'test':2, 'val':1}) -> None:
    src_labels = FolderFile()
    for dir in src_dirs:
        src_labels.append(FolderFile(f'{root_dir}/img_label/{dir}/labels/'))
    dst_dir = f'{root_dir}/dataset/{dst_dir}'
    shuff = [i for i in range(src_labels.num)]
    random.shuffle(shuff)
    rate = 1. * src_labels.num / sum(div.values())
    sta = 0
    for index,(key, val) in enumerate(div.items()):
        if(index == len(div.items())-1):
            num = src_labels.num - sta
        else:
            num = int(val*rate)
        label_path = f'{dst_dir}/{key}/labels'
        img_path = f'{dst_dir}/{key}/images'
        clear_folder(label_path)
        clear_folder(img_path)
        for i in range(sta, sta+num):
            srclabel=src_labels.files[shuff[i]]
            srcimg=f'{fsys(srclabel).pf().pf().p}/images/{fsys(srclabel).nws()}.png'
            dstlabel=f'{label_path}/{fsys(srclabel).n()}'
            dstimg=f'{img_path}/{fsys(srclabel).nws()}.png'
            shutil.copy(srclabel, dstlabel)
            shutil.copy(srcimg, dstimg)
        sta += num

if __name__ == '__main__':
    random.seed(0)
    divide(
        root_dir="/home/rc/Projects/yolov8/yolov8/python/dataset",
        src_dirs=['test'],
        dst_dir="test"
    )