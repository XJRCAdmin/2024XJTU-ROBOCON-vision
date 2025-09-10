#include<boost/asio.hpp>
#include<iostream>
#include<cstring>
#include<sys/wait.h>
#include<chrono>
#include<atomic>
#include<binders.h>
using namespace std;
using namespace boost;

using tcp = asio::ip::tcp;

enum class ProgramState{                     
    NOT_STARTED,
    STARTING, 
    START_SUCCESS,
    BLOCKED
};
enum class ProcessState{
    // good
    ALIVE,
    // UNKOWN
    UNKOWN_EXITCODE,
    UNKOWN_SIGNAL,
    // EXITCODES
    SUCCESS,
    SERIAL_ERROR,
    CAMERA_ERROR,
    // SIGNAL
    KILLED
};
ProgramState program_state = ProgramState::NOT_STARTED;
ProcessState process_state = ProcessState::ALIVE;
string PROGRAM_STATE_NAMES[] = {"NOT_STARTED","STARTING", "START_SUCCESS","BLOCKED", "EXIT_SUCCESS", "EXIT_FAILURE"};
string PROCESS_STATE_NAMES[] = {"ALIVE", "UNKOWN_EXITCODE", "UNKOWN_SIGNAL", "EXIT_SUCCESS", "SERIAL_ERROR", "CAMERA_ERROR", "KILLDED"};
#define PROGRAM_CURRENT_STR PROGRAM_STATE_NAMES[int(program_state)]
#define PROCESS_CURRENT_STR PROCESS_STATE_NAMES[int(process_state)]

#define INFO(s)      fprintf(logstream, "[INFO]    %s\n", string(s).c_str());
#define WARNING(s)   fprintf(logstream, "[WARNING] %s\n", string(s).c_str());
#define ERROR(s)     fprintf(logstream, "[ERROR]   %s\n", string(s).c_str());
#define FATAL(s)     fprintf(logstream, "[FATAL]   %s\n", string(s).c_str());

FILE *logstream;
size_t time_of_killing = 0;
bool refork_flag = false;
pid_t childProcessId;

void kill_pid()
{
    string cmd = string("kill -9 ")+to_string(childProcessId);
    INFO(cmd);
    ::system(cmd.c_str());
}

void update_process_state()
{
    int status;
    pid_t ret = waitpid(childProcessId, &status, WNOHANG);// 阻塞式等待进程结束
    if(ret == -1)
    // errors
    {
        FATAL("waitpid failed");
        exit(1);
    }
    if(ret == 0)
    // the children pid is alive
    {
        process_state = ProcessState::ALIVE;
    }else if(ret == childProcessId)
    // the children is dead
    {
        // WIFEXITED WIFEXITSTATUS WIFSIGNALED https://blog.csdn.net/hinewcc/article/details/134255015
        if(WIFEXITED(status) == 1)
        {
            auto exit_return_code = WEXITSTATUS(status);
            if(exit_return_code == 0)
                process_state = ProcessState::SUCCESS;
            else if(exit_return_code == 1)
                process_state = ProcessState::CAMERA_ERROR;
            else if(exit_return_code == 2)
                process_state = ProcessState::SERIAL_ERROR;
            else{
                process_state = ProcessState::UNKOWN_EXITCODE;
                INFO(string("UNKOWN_EXITCODE ")+to_string(exit_return_code));
            }
        }else if(WIFSIGNALED(status)){
            auto exit_signal = WTERMSIG(status);
            if(exit_signal == 9)
                process_state = ProcessState::KILLED;
            else 
            {
                process_state = ProcessState::UNKOWN_SIGNAL;
                INFO(string("UNKOWN_SIGNAL ")+to_string(exit_signal));
            }
        }else{
            FATAL("UNKNOWN STOP");
        }
    }
}

struct TimeOut
{
    using ch = chrono::high_resolution_clock;
    ch::time_point endp;
    // miliseconds
    size_t _timeout;
    TimeOut(size_t timeout) {
        _timeout = timeout;
    };
    void start()
    {
        endp = ch::now() + chrono::milliseconds(_timeout);
    }
    bool check()
    {
        return ch::now() >= endp;
    }
};
void exceptionHandle()
{
    update_process_state();
    if(process_state == ProcessState::KILLED)
    {
        INFO("child process was killed");
        exit(0);
    }else
    // if(process_state == ProcessState::UNKOWN_EXITCODE
    //     || process_state == ProcessState::UNKOWN_SIGNAL)
    // {
    //     FATAL(PROCESS_CURRENT_STR);
    //     exit(3);
    // }else
    {
        ERROR(PROCESS_CURRENT_STR);
        kill_pid();
        time_of_killing ++;
        if(time_of_killing <= 3)
            refork_flag = true;
        else
        {
            FATAL("RESTART FAILED...");
            exit(4);
        }
    }
}

// async server https://www.cnblogs.com/lidabo/p/8317196.html
// boost buffer https://blog.csdn.net/weixin_37160123/article/details/94597288
class Server{
private:
    asio::io_service    &_ios;
    tcp::acceptor       _acceptor;
    tcp::socket         _client_sock;
    char                msgFromClient[256];
    atomic<bool>        _is_connected;
    TimeOut             _heart_beat_timeout,
                        _printer_timeout;
    using ercode = boost::system::error_code;
public:
    Server(asio::io_service &ios_)
    : _ios(ios_)
    , _acceptor(_ios, tcp::endpoint(tcp::v4(), 16678))
    , _client_sock(_ios)
    , _is_connected(0)
    , _heart_beat_timeout(1000)
    , _printer_timeout(3000)
    , msgFromClient{}
    {
        start();
    }
    void recvHandle(const ercode& error, std::size_t bytes_transsfered)
    {
        if(error)
        {
            WARNING("socket error");
            exceptionHandle();
        }else if(bytes_transsfered == 0){
            if(_heart_beat_timeout.check())
            {
                WARNING("message timeout");
                exceptionHandle();
            }
        }else{
            if(_printer_timeout.check()){
                INFO("heart beat");
                ::system("cat /proc/uptime");
                _printer_timeout.start();
            }
            msgFromClient[0]='\0';
            _heart_beat_timeout.start();
            INFO("1")
            _client_sock.async_read_some(asio::buffer(msgFromClient), std::bind(&Server::recvHandle, this, std::placeholders::_1, std::placeholders::_2));
        }
    }
    void acceptHandle(const ercode& error){
        if(error)
        {
            FATAL("socket error");
            std::cout << boost::system::system_error(error).what() << std::endl;
            exit(2);
        }
        // accept succeed
        program_state = ProgramState::START_SUCCESS;
        this->_is_connected = 1;
        INFO(PROGRAM_CURRENT_STR);
        _heart_beat_timeout.start();
        _printer_timeout.start();
        this->_client_sock.async_read_some(asio::buffer(msgFromClient), std::bind(&Server::recvHandle, this, std::placeholders::_1, std::placeholders::_2));            
    }

    void start()
    {
        INFO("server start to listen");
        _acceptor.async_accept(_client_sock, std::bind(&Server::acceptHandle, this, std::placeholders::_1));
    }
    ~Server()
    {
        if(_is_connected == 1)
        {
            _client_sock.send(boost::asio::buffer("stop"));
            ercode ec;
            _client_sock.shutdown(tcp::socket::shutdown_both, ec);
            if(ec)
                std::cout << boost::system::system_error(ec).what() << std::endl;
        }
        _acceptor.cancel();
        _client_sock.cancel();
    }
};

void refork()
{
    childProcessId = fork();
    if(childProcessId < 0)
    {
        FATAL("fork failed");
        exit(1);
    }else if(childProcessId > 0)
    // parent process
    {
        INFO("child process pid:"+to_string(childProcessId));
        program_state = ProgramState::STARTING;
        {
            asio::io_service ios;
            Server serv(ios);
            ios.run();
        }
        kill_pid();
        if(refork_flag == true){
            refork_flag = false;
            refork();
        }
    }else // childProcessId == 0
    // child process
    {
        // execle("/home/rc/Projects/yolov8/yolov8/bin",
        // "app_yolov8_add_for_6_7",
        // NULL);
        execlp("/home/rc/Projects/yolov8/yolov8/bin/test",
        "/home/rc/Projects/yolov8/yolov8/bin/test",
        NULL);
    }
}
int main()
{
    // logstream = fopen((string("/home/rc/Projects/yolov8/yolov8/src/guard/runlog/")+to_string(time(nullptr))+".txt").c_str(), "w");
    logstream = stdout;
    INFO("self pid:"+to_string(getpid()));
    refork();
    // fclose(logstream);
    return 0;
}

// create app-yolov8_deamon.service
// ln -s /home/rc/Projects/yolov8/yolov8/src/guard/app-yolov8-deamon.service /etc/systemd/system/app-yolov8-deamon.service

// run the guard
// systemctl start app-yolov8-deamon.service

// stop the guard
// systemctl stop app-yolov8-deamon.service

// schedule an auto run at startup
// systemctl enable app-yolov8-deamon.service

// cancel it
// systemctl enable app-yolov8-deamon.service