// Persistent second CPU worker. Every request copies both halves of raw bytes.
#pragma once
#include <thread>
#include <mutex>
#include <condition_variable>
#if BINARY_INPUT
#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#endif
static void pack_binary_images(unsigned char* dst,const unsigned char* src,size_t images) {
#if defined(__AVX512F__) && defined(__AVX512BW__)
    const __m512i threshold=_mm512_set1_epi8(111);
    for(size_t image=0;image<images;++image,dst+=72,src+=784) {
        #pragma unroll
        for(int block=2;block<11;++block) {
            const __m512i pixels=_mm512_loadu_si512(src+block*64);
            _mm_stream_si64(reinterpret_cast<long long*>(dst)+block-2,
                static_cast<long long>(_mm512_cmpgt_epu8_mask(pixels,threshold)));
        }
    }
    _mm_sfence();
#else
    // Match the AVX-512 mask's byte order and the archived 576-pixel window.
    for(size_t image=0;image<images;++image,dst+=72,src+=784) {
        for(size_t byte=0;byte<72;++byte) {
            unsigned mask=0;
            for(unsigned bit=0;bit<8;++bit)
                mask|=unsigned(src[128+byte*8+bit]>111)<<bit;
            dst[byte]=static_cast<unsigned char>(mask);
        }
    }
#endif
}
#endif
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
    size_t count=0,completed=0;
    int parts=1;
    std::thread worker;
    void run() {
        std::unique_lock<std::mutex> lock(mutex);
        for(;;) {
            ready.wait(lock,[&]{ return pending || quit; });
            if(quit) return;
            auto dst=destination; auto src=source; auto size=count; const int part_count=parts;
            lock.unlock();
            for(int part=0;part<part_count;++part) {
#if BINARY_INPUT
                const size_t images=size/784/part_count;
                pack_binary_images(dst+part*images*72,
                    static_cast<const unsigned char*>(src)+part*images*784,images);
#else
                const size_t bytes=size/part_count;
                std::memcpy(dst+part*bytes,static_cast<const unsigned char*>(src)+part*bytes,bytes);
#endif
                lock.lock();
                ++completed; finished.notify_all();
                if(part+1<part_count) lock.unlock();
            }
            pending=false; done=true; finished.notify_all();
        }
    }
public:
    RawCopyWorker():worker([this]{run();}) {}
    ~RawCopyWorker() {
        { std::lock_guard<std::mutex> lock(mutex); quit=true; }
        ready.notify_one(); worker.join();
    }
    void start_async(unsigned char* dst,const void* src,size_t bytes,int part_count=1) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            destination=dst; source=src; count=bytes; parts=part_count;
            completed=0; done=false; pending=true;
        }
        ready.notify_one();
    }
    void wait_part(size_t part) {
        std::unique_lock<std::mutex> lock(mutex);
        finished.wait(lock,[&]{ return completed>=part; });
    }
    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        finished.wait(lock,[&]{ return done; });
    }
    void copy_complete(unsigned char* dst,const void* src,size_t bytes) {
#if BINARY_INPUT
        const size_t half=(bytes/784/2)*784;
#else
        const size_t half=(bytes/2)/64*64;
#endif
        {
            std::lock_guard<std::mutex> lock(mutex);
#if BINARY_INPUT
            destination=dst+(half/784)*72;
#else
            destination=dst+half;
#endif
            source=static_cast<const unsigned char*>(src)+half;
            count=bytes-half; parts=1; completed=0; done=false; pending=true;
        }
        ready.notify_one();
#if BINARY_INPUT
        pack_binary_images(dst,static_cast<const unsigned char*>(src),half/784);
#else
        std::memcpy(dst,src,half);
#endif
        std::unique_lock<std::mutex> lock(mutex);
        finished.wait(lock,[&]{ return done; });
    }
};
