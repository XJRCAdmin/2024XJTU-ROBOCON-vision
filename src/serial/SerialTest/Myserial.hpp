#pragma once
#ifndef MYSERIAL_IS_INCLUDED
#define MYSERIAL_IS_INCLUDED
#include <iostream>
#include <vector>
#include <cstring>
#include <sstream>
#include <cstdio>
#include <map>
#include <atomic>
#include "Serial.h"
#include "boost/asio.hpp"
#include "boost/bind/bind.hpp"
using namespace boost::placeholders;
namespace myserial{

using Byte = boost::asio::detail::buffered_stream_storage::byte_type; /*actually unsigned char*/
using Buffer = std::vector<Byte>;
void append_str_buf(Buffer &buf, const std::string &str)
{
    for(const auto &p: str)
		buf.push_back(p);
}
std::string append_buf_str(const Buffer &&buf)
{
    std::string str;
    for(const auto &p: buf)
		str.push_back((char)p);
    return str;
}

/*
* 串口发送的信息将被视作字符串流
* write 与 read 函数可以传入任何数量的参数，利用std::cout 与std::cin 相似的规则对字符串流写入与读取值
* 当前串口read(a,b,...)的规则是:
* 1. 发送的数据需要以_mark作为结束符号
*     eg.   假如你需要一次接受的数据为 "123" "456" "789"，设置_mark="!"，则
*           调用函数的方式：read(<std::string>str1, str2, str3)
*           接受原始数据的初始内容："123 456 789!"
*    于是对于传输流数据 在每组数据之后发送一个_mark
*    这样就可以循环中接受同一格式的数据组流
* 2. 在接受到标志结束的_mark之前，串口将一直保持阻塞状态，等待数据到达并返回
* 3. 对于一个循环周期收到多组数据的情况，将会返回最新（最靠后）的一组
*/
class Serial
{
    static const u_int  bytes_num = 32,  /*for receiveAsync*/
                        timeout = 1; /*ms*/

private:
    std::string         _comport;
    unsigned int        _baud;
    std::string         _mark;
    serial::Serial      _s;
	Buffer              _obuf;
    std::string         _ibuf;
    std::stringstream   oss, iss; /*temporary*/
    
    void write();
public:
    Serial(std::string comport, unsigned int baud=115200U, std::string devideMark = "!");
    virtual ~Serial();
    void open();
    void close();
    template<typename ...Args>
    void write(Args &&...Ax);  
    template<typename ...Args>
    void read(Args &...Ax);
    std::string read();
};

Serial::Serial(std::string comport, unsigned int baud, std::string devideMark)
{
    _comport = comport;
    _baud = baud;
    _mark = devideMark;
}

Serial::~Serial()
{
    if(_s.isOpen())
        _s.close();
}

void Serial::open()
{
    iss.clear();
    iss.str(std::string());
    _obuf.clear();
    _s.open(_comport, _baud);
}

void Serial::close()
{
    _s.close();
}

template<typename ...Args>
void Serial::write(Args &&...Ax)
{
    oss.clear();
    oss.str(std::string());
    (void)std::initializer_list<int>{(oss << Ax, 0)... };
    Serial::write();
}

void Serial::write()
{
    // std::cout<<"Serial write:"<<oss.str()<<std::endl;
    _obuf.clear();
    append_str_buf(_obuf, oss.str());
    _s.transmit(_obuf);
}

std::string Serial::read()
{
    iss.clear();
    iss.str(_ibuf);
    int end_pos, st_pos;
    std::string ts;
    do{
        iss << ts;
        ts.assign(append_buf_str(_s.receiveAsync(bytes_num, timeout).get()));  /*important time factor*/
        end_pos = ts.find_last_of(_mark);
    }while(end_pos == -1);
    iss << ts.substr(0, end_pos);
    _ibuf.assign(ts.substr(end_pos+1, ts.length()-end_pos-1));
    return iss.str();
}
template<typename ...Args>
void Serial::read(Args &...Ax)
{
    Serial::read();
    // std::cout<<"Serial  read:"<<Serial::read()<<std::endl;
    (void)std::initializer_list<int>{(iss >> Ax, 0)... };
}

}
#endif