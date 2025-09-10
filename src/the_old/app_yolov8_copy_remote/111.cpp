
// #include <iostream>
// #include <opencv2/opencv.hpp>
// #include <sys/socket.h>
// #include <netinet/in.h>
// #include <arpa/inet.h>
// #include <unistd.h>
// #include <cstring>

// #define BUFSIZE 65507

// void receive() {
//     int sockfd;
//     struct sockaddr_in serverAddr, clientAddr;
//     char buffer[BUFSIZE];
//     socklen_t addr_size = sizeof(clientAddr);

//     // 创建UDP socket
//     if ((sockfd = socket(AF_INET, SOCK_DGRAM, 0)) < 0) {
//         std::cerr << "Socket creation failed" << std::endl;
//         exit(EXIT_FAILURE);
//     }

//     // 填充server信息
//     memset(&serverAddr, 0, sizeof(serverAddr));
//     serverAddr.sin_family = AF_INET; // IPv4
//     serverAddr.sin_addr.s_addr = INADDR_ANY; // 接受任何来源
//     serverAddr.sin_port = htons(5005); // 端口号

//     // 绑定socket到IP / 端口
//     if (bind(sockfd, (const struct sockaddr *)&serverAddr, sizeof(serverAddr)) < 0) {
//         std::cerr << "Bind failed" << std::endl;
//         exit(EXIT_FAILURE);
//     }

//     while (true) {
//         int len, n;
//         n = recvfrom(sockfd, (char *)buffer, BUFSIZE, MSG_WAITALL, (struct sockaddr *) &clientAddr, &addr_size);
//         if (n == 4) { // 如果收到的是数据大小信息
//             int data_size;
//             memcpy(&data_size, buffer, sizeof(data_size));
//             std::cout << "Data size: " << data_size << std::endl;

//             int recv_times = data_size / BUFSIZE + (data_size % BUFSIZE != 0);
//             std::cout << "Recv times: " << recv_times << std::endl;

//             std::vector<uchar> data_total;
//             int recvd_size = 0;
//             for (int i = 0; i < recv_times; i++) {
//                 n = recvfrom(sockfd, (char *)buffer, BUFSIZE, MSG_WAITALL, (struct sockaddr *) &clientAddr, &addr_size);
//                 recvd_size += n;
//                 data_total.insert(data_total.end(), buffer, buffer + n);
//             }
//             if (recvd_size != data_size) {
//                 std::cout << "Received data mismatch, continue." << std::endl;
//                 continue;
//             }
//             std::cout << "Received!" << std::endl;

//             // 将接收到的数据转换为OpenCV图像
//             cv::Mat img = cv::imdecode(cv::Mat(data_total), cv::IMREAD_COLOR);
//             if (!img.empty()) {
//                 cv::imshow("RealSense client", img);
//                 if (cv::waitKey(1) == 27) {
//                     break; // 等待ESC退出
//                 }
//             }
//         } else {
//             std::cout << "Non-struct header, continue." << std::endl;
//         }
//     }
//     close(sockfd);
// }

// int main() {
//     receive();
//     return 0;
// }

#include <opencv2/opencv.hpp>
#include <iostream>
#include <sys/socket.h>
#include <netinet/in.h>
#include <unistd.h>
#include <vector>
#include <cstring>

#define BUFSIZE 65507

int main() {
    int sockfd;
    struct sockaddr_in serverAddr, clientAddr;
    socklen_t addr_size;
    char buffer[BUFSIZE];
    int bytesReceived;

    // 创建UDP Socket
    sockfd = socket(AF_INET, SOCK_DGRAM, 0);
    if (sockfd < 0) {
        std::cerr << "Socket creation failed." << std::endl;
        return -1;
    }

    // 设置服务器地址
    memset(&serverAddr, 0, sizeof(serverAddr));
    serverAddr.sin_family = AF_INET;
    serverAddr.sin_port = htons(5005);
    serverAddr.sin_addr.s_addr = INADDR_ANY;

    // 绑定socket
    if (bind(sockfd, (struct sockaddr *)&serverAddr, sizeof(serverAddr)) < 0) {
        std::cerr << "Bind failed." << std::endl;
        return -1;
    }

    addr_size = sizeof(clientAddr);

    while (true) {
        // 接收图像类型
        bytesReceived = recvfrom(sockfd, buffer, BUFSIZE, 0, (struct sockaddr *)&clientAddr, &addr_size);
        if (bytesReceived < 0) {
            std::cerr << "Error in receiving data." << std::endl;
            continue;
        }

        std::string imgType(buffer, bytesReceived);
        std::cout << "Receiving type: " << imgType << std::endl;

        // 接收数据大小
        bytesReceived = recvfrom(sockfd, buffer, sizeof(int), 0, (struct sockaddr *)&clientAddr, &addr_size);
        if (bytesReceived != sizeof(int)) {
            std::cerr << "Error in receiving size." << std::endl;
            continue;
        }
        int totalSize = 0;
        memcpy(&totalSize, buffer, sizeof(int));
        totalSize = ntohl(totalSize); // 网络字节序转换为主机字节序

        std::vector<uchar> imgData;
        imgData.reserve(totalSize);
        int remainData = totalSize;

        // 循环接收图像数据
        while (remainData > 0) {
            bytesReceived = recvfrom(sockfd, buffer, std::min(BUFSIZE, remainData), 0, (struct sockaddr *)&clientAddr, &addr_size);
            if (bytesReceived > 0) {
                imgData.insert(imgData.end(), buffer, buffer + bytesReceived);
                remainData -= bytesReceived;
            } else {
                std::cerr << "Error or connection closed by client." << std::endl;
                break;
            }
        }

        if (remainData == 0) {
            // 解码图像
            cv::Mat img = cv::imdecode(cv::Mat(imgData), cv::IMREAD_COLOR);
            if (img.empty()) {
                std::cerr << "Could not decode the image." << std::endl;
                continue;
            }
            // 显示图像
            cv::imshow(imgType == "COLOR" ? "RealSense Color Image" : "RealSense Depth Image", img);
            if (cv::waitKey(1) == 27) break; // 按ESC退出
        }
    }

    // 清理资源
    close(sockfd);
    cv::destroyAllWindows();

    return 0;
}
