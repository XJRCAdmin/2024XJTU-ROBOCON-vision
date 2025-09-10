import socket
import struct
import cv2
import numpy as np
 
ip_port = ('127.0.0.1', 5005)
BUFSIZE = 65507
udp_server_client = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
udp_server_client.bind(ip_port)
 
def receive():
    # while True:
    try:
        while True:
            # 获取数据头信息，第一个参数为信息，第二个参数是发送方ip地址
            buffer, _ = udp_server_client.recvfrom(BUFSIZE) 
            # print(buffer)
            # print(len(buffer))  # 可能为4或60000+
            if len(buffer) == 4:
                # print(buffer)  # b';\xfb\x00\x00'   # 每次都不一样的
                # 解包，看看有多大（unpack返回的是只有一个元素的元组，如(64282,)，元素个数貌似取决于fmt）
                data_size = struct.unpack('i', buffer)[0]
                # data_size = struct.unpack('i', buf)[0]
                print(data_size)  # 64315
            else:
                print('不是struct头，继续下次循环！')
                # cv2.destroyAllWindows()
                continue
            # 重写接收程序
            recv_times = data_size // BUFSIZE + 1
            print(recv_times)  # 按目前的BUFSIZE，为1或2，大部分为2
            data_total = b''
            recvd_size = 0
            for count in range(recv_times):
                data, _ = udp_server_client.recvfrom(BUFSIZE)
                recvd_size += len(data)
                data_total += data
            # 判断data_total长度是否等于图片长度，不是就继续下次循环
            # print(len(data_total))
            if len(data_total) != data_size:
                print('一定又是哪接收出错了，导致没接收上，继续下轮循环！')
                continue
            print('received!')
            nparr = np.fromstring(data_total, np.uint8)
            # print(nparr)  # [255 216 255 ...  15 255 217] # 每次不一样的
            img_decode = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
            cv2.imshow('RealSense client', img_decode)
            # 保存截图
            # cv2.imwrite('{}.jpg'.format(time.clock()), img_decode)
            if cv2.waitKey(1) == 27:
                # cv2.destroyAllWindows()
                break
    except:
        print('出现异常，继续调用receive()函数！')
 
if __name__ == '__main__':
    receive()