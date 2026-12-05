// Persistent second CPU worker. Every request copies both halves of raw bytes.
#pragma once
#include <thread>
#include <mutex>
#include <condition_variable>
#ifndef CPU_READ_THREADS
#define CPU_READ_THREADS 1
#endif
static_assert(CPU_READ_THREADS==1 || CPU_READ_THREADS==2,"Only one/two CPU copy workers are supported");
class RawCopyWorker {
    std::mutex mutex;
    std::condition_variable ready,finished;
    bool quit=false,pending=false,done=false;
    unsigned char* destination=nullptr;
    const void* source=nullptr;
    size_t count=0;
    std::thread worker;
    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        for(;;) {
            ready.wait(lock,[&]{ return pending || quit; });
            if(quit) return;
            auto dst=destination; auto src=source; auto size=count;
            lock.unlock(); std::memcpy(dst,src,size); lock.lock();
            pending=false; done=true; finished.notify_one();
        }
    }
public:
    RawCopyWorker():worker([this]{run();}) {}
    ~RawCopyWorker() {
        { std::lock_guard<std::mutex> lock(mutex); quit=true; }
        ready.notify_one(); worker.join();
    }
    void copy_complete(unsigned char* dst,const void* src,size_t bytes) {
        const size_t half=(bytes/2)/64*64;
        {
            std::lock_guard<std::mutex> lock(mutex);
            destination=dst+half; source=static_cast<const unsigned char*>(src)+half;
            count=bytes-half; done=false; pending=true;
        }
        ready.notify_one();
        std::memcpy(dst,src,half);
        std::unique_lock<std::mutex> lock(mutex);
        finished.wait(lock,[&]{ return done; });
    }
};
