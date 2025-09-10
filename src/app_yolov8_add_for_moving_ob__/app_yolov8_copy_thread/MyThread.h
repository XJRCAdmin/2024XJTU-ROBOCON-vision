#pragma once

#include <iostream>
#include <queue>
#include <pthread.h>
#include <mutex>
#include <condition_variable>


template <class T>
class BlockingQueue{
    private:
    std::queue<T> bq;

    std::mutex queueMutex;
    std::condition_variable queueCondVar;
    bool isDone;

    pthread_t producer1;
    pthread_t producer2;
    pthread_t consumer;

    /*
    static void* producer_push(void* arg){
        BlockingQueue* self = static_cast<BlockingQueue*>(arg);
        //load image
        
        
        // push
        self->bq.push(self->image);

        // is done
        std::lock_guard<std::mutex> lock(self->queueMutex);
        self->isDone = true;
        
        self->queueCondVar.notify_all(); // 通知所有等待的消费者线程

        return nullptr;
    }

    
    static void* consumer_pop(void* arg){
        BlockingQueue* self = static_cast<BlockingQueue*>(arg);

        while(true){
            unique_lock<mutex> lock(self->queueMutex);
            queueCondVar.wait(lock, [self] { return !self->bq.empty() || self->isDone; }); //等队列不为空或者生产者完成

            //队列非空
            if(!bq.empty()) {
                self->image = bq.front();
                self->bq.pop();
                lock.unlock();
            
                //process image and return

            }
            //退出循环，避免消费者无限等待
            else if (self->isDone) break;
        } 
        return nullptr; 

    }
    */

    public:
    //构造函数&析构函数
    BlockingQueue() : isDone(false){
        //init
    }

     ~BlockingQueue(){
        //等所有线程都结束
        bq_wait();
    }

    void bq_wait(){
        pthread_join(producer1, nullptr);
        pthread_join(producer2, nullptr);
        pthread_join(consumer, nullptr);
    }

    void start(){
        pthread_create(&producer1, nullptr, &BlockingQueue::producer_push, this);
        pthread_create(&producer2, nullptr, &BlockingQueue::producer_push, this);
        pthread_create(&consumer, nullptr, &BlockingQueue::consumer_pop, this);

    }

    void* producer_push(void* arg);
    void* consumer_pop(void* arg);
};
