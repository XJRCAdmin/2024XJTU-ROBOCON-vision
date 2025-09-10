#pragma once
#ifndef MYSERIAL_IS_INCLUDED
#define MYSERIAL_IS_INCLUDED
#include <iostream>
#include <vector>
#include <cstring>
#include <sstream>
#include <cstdio>
#include<map>
#include "Serial.h"
#include "boost/asio.hpp"
#include "boost/bind/bind.hpp"
using namespace boost::placeholders;
namespace myserial{

using Byte = boost::asio::detail::buffered_stream_storage::byte_type; /*actually unsigned char*/
using Buffer = std::vector<Byte>;
void append_str_buf(Buffer &buf, const std::string &str);
std::string append_buf_str(const Buffer &&buf);
void append_str_buf(Buffer &buf, const std::string &str){
    for(const auto &p: str)
		buf.push_back(p);
}
std::string append_buf_str(const Buffer &&buf){
    std::string str;
    for(const auto &p: buf)
		str.push_back((char)p);
    return str;
}

template<class T_serial>
class SerialCtnr
{    
private:
    std::string _comport;
    unsigned int _baud;
    T_serial _s;
    std::stringstream _ibuf;
	Buffer _obuf;
    std::string _endmark;
    // temporary
    std::stringstream oss;
    
    void write();
public:
    SerialCtnr(std::string comport, unsigned int baud=115200U, std::string EndMark = "!");
    virtual ~SerialCtnr();
    void open();
    void close();
    template<typename Arg, typename ...Args>
    void write(Arg &&Af, Args &&...Ax);
    template<typename ...Args>
    void read(Args &...Ax);
    std::string read();
};
template<class T_serial>
SerialCtnr<T_serial>::SerialCtnr(std::string comport, unsigned int baud, std::string EndMark){
    _comport = comport;
    _baud = baud;
    _endmark = EndMark;
}
template<class T_serial>
SerialCtnr<T_serial>::~SerialCtnr()
{
    if(_s.isOpen())
        _s.close();
}
template<class T_serial>
void SerialCtnr<T_serial>::open(){
    _ibuf.clear();
    _obuf.clear();
    _s.open(_comport, _baud);
}
template<class T_serial>
void SerialCtnr<T_serial>::close(){
    _s.close();
}

template<class T_serial>
template<typename Arg, typename ...Args>
void SerialCtnr<T_serial>::write(Arg &&Af, Args &&...Ax){
    assert(_s.isOpen());
    oss.clear();
    oss << Af;
    append_str_buf(_obuf, oss.str());
    SerialCtnr::write(std::forward<Args>(Ax)...);
}
template<class T_serial>
void SerialCtnr<T_serial>::write(){
    assert(_s.isOpen());
    _s.transmit(_obuf);
    _obuf.clear();
}
// get the last that fit the sign of _endmark
template<class T_serial>
std::string SerialCtnr<T_serial>::read(){
    assert(_s.isOpen());
    _ibuf.clear();
    std::string ts("");
    int end_pos, st_pos;
    while((end_pos = ts.find_last_of(_endmark)) == -1){
        _ibuf << ts;
        ts = append_buf_str(_s.receiveAsync(5, 10).get()); /*important time factor*/
    }
    st_pos = ts.find_last_of(_endmark, end_pos-1);
    if(st_pos == -1)
        st_pos = 0;
    _ibuf << ts.substr(st_pos, end_pos-st_pos);
    return _ibuf.str();
}
template<class T_serial>
template<typename ...Args>
void SerialCtnr<T_serial>::read(Args &...Ax){
    assert(_s.isOpen());
    SerialCtnr<T_serial>::read();
    (void)std::initializer_list<int>{(_ibuf >> Ax, 0)... };
}

// class SocketSim{
// private:
//     boost::asio::io_service ios_cl, ios_sr;
//     boost::shared_ptr<boost::asio::ip::tcp::socket> sock;
//     boost::asio::ip::tcp::acceptor acp;
//     boost::asio::ip::tcp::endpoint ep;
//     Buffer _inbuf;

//     bool _isOpen;
//     bool _isConnected;
//     bool _isServer;
//     std::recursive_mutex mtx;

// public:
//     SocketSim(std::string, unsigned int)
//         :ep(boost::asio::ip::address::from_string("127.0.0.1"), 6688), 
//         acp(ios_sr,boost::asio::ip::tcp::endpoint(boost::asio::ip::tcp::v4(), 6688))
//     {
//         _isOpen = false;
//     }
//     bool isOpen()
//     {
//         return _isOpen;
//     }
//     void open()
//     {
//         // 开始等待连接（非阻塞）
//         boost::shared_ptr<boost::asio::ip::tcp::socket> psock_sr(new boost::asio::ip::tcp::socket(ios_sr));
//         // 触发的事件只有error_code参数，所以用boost::bind把socket绑定进去
//         acp.async_accept(*psock_sr, boost::bind(&SocketSim::accept_handler,this, psock_sr, _1));
//         // 开始连接（非阻塞）
//         boost::shared_ptr<boost::asio::ip::tcp::socket> psock_cl(new boost::asio::ip::tcp::socket(ios_cl));
//         psock_cl->async_connect(ep, &SocketSim::accept_handler);
//         while(true){
//             mtx.lock();
//             if(_isOpen){
//                 if(! _isServer)
//                 sock = psock_cl;
//                 break;
//             }
//             mtx.unlock();
//             sleep(1);
//             printf("Sleeping");
//         }
//         ios_cl.run();
//         ios_sr.run();
//     }
//     // 有客户端连接时accept_handler触发
//     void accept_handler(boost::shared_ptr<boost::asio::ip::tcp::socket> psock_sr, boost::system::error_code ec){
//         std::lock_guard(mtx);
//         if(!isOpen){
//             _isServer = true;
//             _isOpen = true;
//             sock = psock_sr;
//         }
//     }
//     void connect_hander(boost::system::error_code ec){
//         std::lock_guard(mtx);
//         if(!isOpen){
//             _isServer = false;
//             _isOpen = true;
//         }
//     }
//     void transmit(Buffer buf)
//     {
//         assert(isOpen());
//         boost::asio::write(sock, boost::asio::buffer(buf));
//     }
//     Buffer receiveAsync(size_t bytes, unsigned int timeDelay)
//     {
//         _inbuf.clear();
//         assert(isOpen());
//         boost::asio::read(sock, boost::asio::buffer(_inbuf));
//         return _inbuf;
//     }
//     void close()
//     {
//         _isOpen = false;
//     }
// };

using Serial = SerialCtnr<serial::Serial>;
// using SimSerial = SerialCtnr<SocketSim>;

}
#endif
// https://www.cnblogs.com/lidabo/p/8317196.html


// #include <iostream>
// #include <string>
// #include <boost/asio.hpp>
// #include <boost/bind.hpp>
// #include <boost/smart_ptr.hpp>
// using namespace boost::asio;
// using boost::system::error_code;
// using ip::tcp;
// struct CHelloWorld_Service{
//         CHelloWorld_Service(io_service &iosev)
//             :m_iosev(iosev),m_acceptor(iosev, tcp::endpoint(tcp::v4(), 1000))
//         {
//         }
//     void start()
//         {
//         // 开始等待连接（非阻塞）
//             boost::shared_ptr<tcp::socket> psock_sr(new tcp::socket(m_iosev));
//         // 触发的事件只有error_code参数，所以用boost::bind把socket绑定进去
//             m_acceptor.async_accept(*psock_sr,
//                 boost::bind(&CHelloWorld_Service::accept_handler,this, psock_sr, _1)
//                 );
//         }
//     // 有客户端连接时accept_handler触发
//     void accept_handler(boost::shared_ptr<tcp::socket> psock_sr, error_code ec)
//         {
//         if(ec) return;
//         // 继续等待连接
//             start();
//         // 显示远程IP
//             std::cout << psock_sr->remote_endpoint().address() << std::endl;
//         // 发送信息(非阻塞)
//             boost::shared_ptr<std::string> pstr(new std::string("hello async world!"));
//             psock_sr->async_write_some(buffer(*pstr),
//                 boost::bind(&CHelloWorld_Service::write_handler, this, pstr, _1, _2)
//                 );
//         }
//     // 异步写操作完成后write_handler触发
//     void write_handler(boost::shared_ptr<std::string> pstr,
//             error_code ec, size_t bytes_transferred)
//         {
//         if(ec)
//                 std::cout<< "发送失败!" << std::endl;
//         else
//                 std::cout<< *pstr << " 已发送" << std::endl;
//         }
// private:
//         io_service &m_iosev;
//         ip::tcp::acceptor m_acceptor;
// };
// int main(int argc, char* argv[])
// {
//         io_service iosev;
//         CHelloWorld_Service sev(iosev);
//     // 开始等待连接
//         sev.start();
//         iosev.run();
//     return 0;
// }

