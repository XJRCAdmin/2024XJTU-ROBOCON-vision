#include<boost/asio.hpp>
#include<iostream>
#include<cstring>
#include<sys/wait.h>
#include<chrono>
#include<binders.h>
#include<time.h>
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
string get_time()
{
    time_t timep;
    struct tm *tmp;
    time(&timep);
    tmp = localtime(&timep);
    char s[20];
    sprintf(s, "%02d:%02d:%02d", tmp->tm_hour, tmp->tm_min, tmp->tm_sec);
    return string(s);
}
#define INFO(s)      fprintf(logstream, "[INFO]    <%s> %s\n", get_time().c_str() ,string(s).c_str());
#define WARNING(s)   fprintf(logstream, "[WARNING] <%s> %s\n", get_time().c_str() ,string(s).c_str());
#define ERROR(s)     fprintf(logstream, "[ERROR]   <%s> %s\n", get_time().c_str() ,string(s).c_str());
#define FATAL(s)     fprintf(logstream, "[FATAL]   <%s> %s\n", get_time().c_str() ,string(s).c_str());

FILE *logstream;
size_t time_of_killing = 0;
bool refork_flag = false;
pid_t childProcessId;

void kill_pid()
{
    string cmd = string("sudo kill -9 ")+to_string(childProcessId);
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

void exceptionHandle()
{
    update_process_state();
    if(process_state == ProcessState::KILLED)
    {
        INFO("child process was killed");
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
using ercode = boost::system::error_code;
class Server{
private:
    asio::io_service    &_ios;
    tcp::acceptor       _acceptor;
    tcp::socket         _client_sock;
    char                msgFromClient[256];
    asio::deadline_timer timer_;
public:
    Server(asio::io_service &ios_)
        : _ios(ios_)
        , _acceptor(_ios, tcp::endpoint(tcp::v4(), 16678))
        , _client_sock(_ios)
        , msgFromClient{}
        , timer_(ios_)
        {start();}
    void timer_handle(boost::system::error_code ec, bool &timeout){
        if (!ec)
        {
            // 定时器超时
            timeout = true;
        }
    }
    bool recv_timeout(int million_seconds)
    {
        bool connect_success = false;
        _client_sock.async_read_some(asio::buffer(msgFromClient), std::bind(&Server::recvHandle, this, std::placeholders::_1, std::placeholders::_2, std::ref(connect_success)));       
        timer_.expires_from_now(boost::posix_time::milliseconds(million_seconds));
        bool timeout = false;
        timer_.async_wait(std::bind(&Server::timer_handle, this, std::placeholders::_1, std::ref(timeout)));
        do
            _ios.run_one();
        while(!timeout && !connect_success); // 这两个异步操作有一个完成则不再等待
        timer_.cancel();
        return connect_success;
    }
    void recvHandle(const ercode& error, std::size_t bytes_transsfered, bool &connect_success)
    {
        if(error)
        {
            std::cout << boost::system::system_error(error).what() << std::endl;
            ercode ec;
            _client_sock.shutdown(tcp::socket::shutdown_both, ec);
            if(ec)
                std::cout << boost::system::system_error(ec).what() << std::endl;
        }else{
            connect_success = true;
            msgFromClient[0]='\0';
            INFO("heart beat");
        }
    }
    void acceptHandle(const ercode& error){
        if(error)
        {
            FATAL("socket error");
            std::cout << boost::system::system_error(error).what() << std::endl;
        }
        // accept succeed
        program_state = ProgramState::START_SUCCESS;
        while(recv_timeout(6000));
    }
    void start()
    {
        INFO("server start to listen");
        _acceptor.async_accept(_client_sock, std::bind(&Server::acceptHandle, this, std::placeholders::_1));
    }
    ~Server()
    {
        // _client_sock.send(boost::asio::buffer("stop"));
        exceptionHandle();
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
        try{
            asio::io_service ios;
            Server serv(ios);
            ios.run();
        }catch(std::exception &e){};
        kill_pid();
        if(refork_flag == true){
            refork_flag = false;
            refork();
        }
    }else // childProcessId == 0
    // child process
    {
        execlp("/home/rc/Projects/yolov8/yolov8/bin/app_yolov8_add_for_6_7_temp_retry_g",
        "app_yolov8_add_for_6_7_temp_retry_g",
         "0", NULL);
        // execl("/home/rc/Projects/yolov8/yolov8/bin/test", "test", NULL);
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