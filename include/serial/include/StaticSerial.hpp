#pragma once
#ifndef STATICSERIAL_IS_INCLUDED
#define STATICSERIAL_IS_INCLUDED
#include <iostream>
#include <vector>
#include <cstring>
#include <sstream>
#include <cstdio>
#include <map>
#include <atomic>
#include <type_traits>
#include "Serial.h"
#include "boost/asio.hpp"
#include "boost/bind/bind.hpp"
using namespace boost::placeholders;

#if SERIAL_DEBUG_ON == 1
    #define SERIAL_DEBUG
#else
    #define SERIAL_DEBUG if constexpr(false)
#endif

namespace StaticSerial{

using Byte = uint8_t; 

constexpr size_t ByteSize = sizeof(Byte);

using Buffer = std::vector<Byte>;

template<size_t N> struct Bytes_t{Byte data[N];};

template<typename ...Args>
auto Bytes(Args &&...args) -> Bytes_t<(sizeof...(Args))> 
{
    return {Byte(args)...};
}

bool _match(Buffer &buf, size_t pos, size_t sizeofT, Byte *pointer)
{
    Byte *pp = pointer;
    for(int i = pos; i < pos + sizeofT; i ++)
    {
        if(buf[i] != *pp)
            return false;
        pp ++;
    }
    return true;
}
template<typename ...Args>
bool match(size_t pos,Buffer &buf, Args && ...args)
{
    /*
    constexpr size_t nargs = sizeof...(Args);
    constexpr size_t tsize = (sizeof(Args) + ... ) / ByteSize;
    constexpr bool is_right_v[nargs] = {((bool)std::is_rvalue_reference<Args&&>::value)...};
    constexpr size_t sizes[nargs] = {(sizeof(Args) / ByteSize)...};
    Byte *pointers[nargs] = {((Byte *)std::addressof(args))...};
    if(buf.size() < pos + tsize)
        return false;
    size_t len = 0;
    for(size_t i = 0; i < nargs; i ++)
    {
        if(is_right_v[i] && false == _match(buf, size_t(pos + len), sizes[i], pointers[i]))
            return false;
        len += sizes[i];
    }
    return true;
    */
    // 另一种实现方式
    constexpr size_t tsize = (sizeof(Args) + ... ) / ByteSize;
    if(buf.size() < pos + tsize)
        return false;
    
    bool failFlag = false;
    int len = 0;
    (void)std::initializer_list<int>
    {(
        !failFlag &&
        std::is_rvalue_reference<Args&&>::value &&
        (failFlag = _match(buf, size_t(pos + len), sizeof(Args), (Byte *)std::addressof(args))),
        len += sizeof(Args)
    )...
    };
    return !failFlag;
}

template<typename ...Args>
int match_partial(bool fromFront, Buffer &buf, Args && ...args)
{
    constexpr size_t tsize = (sizeof(Args) + ... ) / ByteSize;
    if(buf.size() < tsize)
        return -1;
    size_t st = 0, nd = buf.size() - tsize;
    if(fromFront){
        for(size_t i = st; i <= nd; i ++)
            if(match(i, buf, std::forward<Args>(args)...))
                return i;
    }else
        for(size_t i = nd; i >= st; i --)
            if(match(i, buf, std::forward<Args>(args)...))
                return i;
    return -1;
}

bool _extract(Buffer &buf, size_t pos, Byte *pointer, size_t size)
{
    Byte *p = pointer;
    for(int i = pos; i < pos + size; i ++){
        *p = buf[i];
        p ++;
    }
    return true;
}

template<typename ...Args>
bool extract(size_t pos, Buffer &buf, Args &&... args)
{
    /*
    constexpr size_t nargs = sizeof...(Args);
    constexpr size_t tsize = (sizeof(Args) + ... ) / ByteSize;
    constexpr bool is_right_v[nargs] = {((bool)std::is_lvalue_reference<Args&&>::value)...};
    constexpr size_t sizes[nargs] = {(sizeof(Args) / ByteSize)...};
    Byte *pointers[nargs] = {((Byte *)std::addressof(args))...};
    if(buf.size() < pos + tsize)
        return false;
    size_t len = 0;
    for(size_t i = 0; i < nargs; i ++)
    {
        if(is_right_v[i])
            _extract(buf, pos + len, pointers[i], sizes[i]);
        len += sizes[i];
    }
    return true;
    */

    // 另一种实现方式
    constexpr size_t tsize = (sizeof(Args) + ... ) / ByteSize;
    if(buf.size() < pos + tsize)
        return false;
    int len = 0;
    (void)std::initializer_list<int>
    {(
        std::is_lvalue_reference<Args>::value && 
        _extract(buf, pos + len, (Byte *)std::addressof(args), sizeof(Args)),
        len += sizeof(Args)
    )...
    };
    return true;
}

void bufferPrint(Buffer &buf)
{
    printf("length:%d\n", (int)buf.size());
    int i = 0;
    for(const auto &c: buf)
        printf("%3d", (i++));
    putchar('\n');
    for(const auto &c: buf)
        printf("%3X", (Byte)c);
    putchar('\n');
}

template<typename T>
void AppendToBuffer(Buffer &buf, T &&arg)
{
    constexpr size_t tsize = sizeof(T) / ByteSize;
    Byte *pointer = (Byte *)std::addressof(arg);
    for(int i = 0; i < tsize; i ++){
        buf.push_back(*pointer);
        pointer++;
    }
}


class Serial
{
    static const u_int  timeout = 10; /*ms*/

private:
    std::string         _comport;
    unsigned int        _baud;
    serial::Serial      _s;

	Buffer              _ibuf,
                        _obuf;

public:
    Serial(std::string comport, unsigned int baud=115200U);
    virtual ~Serial();

    template<typename ...Args>
    void send(Args &&...args);

    enum RecvOrder{NEWEST = 0, OLDEST = 1};
    template<RecvOrder Ord, typename ...Args>
    bool receive(Args &&...args);
    
};


Serial::Serial(std::string comport, unsigned int baud)
{
    _comport = comport;
    _baud = baud;
    _s.open(_comport, _baud);
}

Serial::~Serial()
{
    _s.close();
}

template<typename ...Args>
void Serial::send(Args &&...args)
{
    (void)std::initializer_list<int>{(AppendToBuffer(_obuf, std::forward<Args>(args)), 0)... };
    SERIAL_DEBUG{
        printf("send:");
        bufferPrint(_obuf);
    }
    _s.transmit(_obuf);
    _obuf.clear();
}

template<Serial::RecvOrder Ord, typename ...Args>
bool Serial::receive(Args &&...args)
{
    constexpr size_t tsize = (sizeof(Args) + ...) / ByteSize;
    Buffer tmp(_s.receiveAsync(tsize - _ibuf.size(), timeout).get());
    _ibuf.insert(_ibuf.end(), tmp.begin(), tmp.end());
    if(_ibuf.size() == tsize){
        SERIAL_DEBUG{
            printf("recv:success ");
            bufferPrint(_ibuf);
        }
        auto match_pos = match_partial((bool)Ord, _ibuf, std::forward<Args>(args)...);
        if(match_pos == -1)
            return false;
        auto ret = extract(match_pos, _ibuf, std::forward<Args>(args)...);
        _ibuf.erase(_ibuf.begin(), _ibuf.begin() + tsize);
        return ret;
    }
    SERIAL_DEBUG{
        printf("recv:failed ");
        bufferPrint(_ibuf);
    }
    return false;
}
}

#endif
