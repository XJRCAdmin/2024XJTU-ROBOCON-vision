#pragma once
#ifndef ASIO_SOCK_IS_INCLUDED
#define ASIO_SOCK_IS_INCLUDED
#include <cassert>
#include <vector>
#include <atomic>
#include <array>
#include <boost/asio.hpp>
#include <boost/bind.hpp>

#if DEBUG_SOCKET_ON == 1
	#define SOCKET_DEBUG
#else 
	#define SOCKET_DEBUG if constexpr(false)
#endif

namespace mysock
{
	using namespace boost::asio;
	class Server{
		public:
			Server(unsigned int __port);
			template<typename ...Args>
    		void send(Args &&...args);
			template<typename ...Args>
    		void receive(Args &...args);

		private:
			io_context 					io;
			ip::tcp::acceptor 			acptr;
			ip::tcp::socket 			sock;
			std::stringstream   		strbuf;
			std::array<uint8_t, 256> 	buf;
	};

	Server::Server(unsigned int __port):
		acptr(io, ip::tcp::endpoint(ip::tcp::v4(), __port)),
		sock(io)
	{
		printf("Socket start to listen at port:[%d]\n", __port);
		acptr.accept(sock);
		SOCKET_DEBUG printf("CONNECTED");
	}
	template<typename ...Args>
	void Server::send(Args &&...args)
	{
		strbuf.clear();
		strbuf.str(std::string());
		(void)std::initializer_list<int>{(strbuf << args, 0)...};
		SOCKET_DEBUG printf("[send]%s\n", strbuf.str().c_str());
		sock.send(buffer(strbuf.str().c_str(), strbuf.str().size()));
	}
	template<typename ...Args>
    void Server::receive(Args &...args)
	{
		size_t size = sock.receive(boost::asio::buffer(buf, buf.size()));
		buf[size] = '\0';       // PROB
		strbuf.clear();
		strbuf.str(std::string(buf.data()));
		SOCKET_DEBUG printf("[recv]%s\n", strbuf.str().c_str());
		(void)std::initializer_list<int>{(strbuf >> args, 0)...};
	}
}

#endif