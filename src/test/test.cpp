#include<boost/asio.hpp>
#include<chrono>
#include<iostream>
#include<fstream>
#include<atomic>
using namespace std;
using ercode=boost::system::error_code;
int main()
{
    freopen("/home/rc/Projects/yolov8/yolov8/src/guard/runlog/test.txt", "w", stdout);
    boost::asio::io_service ios;
	boost::asio::ip::tcp::socket sock(ios);
	boost::asio::ip::tcp::endpoint ep(boost::asio::ip::address_v4::from_string("127.0.0.1"), 16678);
	boost::system::error_code ec;
    std::cout << "start to  connect" << std::endl;
    sock.connect(ep, ec);
    if(ec)
    {
        std::cout << boost::system::system_error(ec).what() << std::endl;
        return 1;
    }
    // char SendBuffer[20] = {"S"};
    
    atomic<bool> ended = 0;
    std::thread([&sock, &ended]{
        char recvBuffer[20]={};
        sock.read_some(boost::asio::buffer(recvBuffer));
        std::cout << "|" <<recvBuffer << "|"<< endl;
        ended = 1;
    }).detach();
    int time = 1;
    while(!ended){
        sock.send(boost::asio::buffer("SSSSSSSS"));
        for(int i = 0; i < time; i++)
            std::this_thread::sleep_for(chrono::milliseconds(100));
        time*=2;
    }
    std::cout << "closed and ended" << endl;
    return 0;
}