// Private engine snapshot for the 2026-10-22 request-level benchmark.
// Kernel math and launch geometry match frozen cuda/h20_dense_main.cu.
#pragma once
#include <cuda_runtime.h>
#include <cuda.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>
#include "kernels.cu"
#include "h20_kernels.cu"
#include "h20_dense_kernels.cu"
#include "input_fused.cuh"
#include "network_fused.cuh"
#include "network_fused_r.cuh"
#include "network_wmma.cuh"
#include "network_binary.cuh"
#include "conv2_classifier_fused.cuh"
#include "classifier_warp32.cuh"
#include "conv1_wide.cuh"
#include "conv1_r4.cuh"
#include "conv2_r8.cuh"
#include "conv2_fc_r8.cuh"
#ifndef FUSE_NETWORK
#define FUSE_NETWORK 0
#endif
#ifndef FUSED_THREADS
#define FUSED_THREADS 256
#endif
#ifndef NETWORK_IMPL
#define NETWORK_IMPL 0
#endif
#ifndef BINARY_INPUT
#define BINARY_INPUT 0
#endif
#ifndef BINARY_IMAGES_PER_BLOCK
#define BINARY_IMAGES_PER_BLOCK 1
#endif
#ifndef BINARY_THREADS
#define BINARY_THREADS 224
#endif
#ifndef BINARY_STOP_STAGE
#define BINARY_STOP_STAGE 0
#endif
#ifndef BINARY_FC_DP4A
#define BINARY_FC_DP4A (NETWORK_IMPL==7 || NETWORK_IMPL==10)
#endif
static_assert(BINARY_THREADS==224 || BINARY_THREADS==320,"Binary kernel supports 224 or 320 threads");
static_assert(BINARY_IMAGES_PER_BLOCK==1 || BINARY_IMAGES_PER_BLOCK==2 || BINARY_IMAGES_PER_BLOCK==4,
              "Binary kernel supports 1, 2, or 4 images per block");
static constexpr size_t ENGINE_INPUT_BYTES=BINARY_INPUT?72:784;
#ifndef FULL_REQUEST_GRAPH
#define FULL_REQUEST_GRAPH 0
#endif
#ifndef FUSE_INPUT_NORMALIZATION
#define FUSE_INPUT_NORMALIZATION 0
#endif
#ifndef CONV1_IMPL
#define CONV1_IMPL 0
#endif
#ifndef CONV2_IMPL
#define CONV2_IMPL 0
#endif

static void check(cudaError_t status) {
    if(status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}
static void check(CUresult status) {
    if(status==CUDA_SUCCESS) return;
    const char* message="CUDA driver error"; cuGetErrorString(status,&message);
    throw std::runtime_error(message);
}
struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value,cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
};
struct Allocation {
    void* ptr{};
    explicit Allocation(size_t bytes) { check(cudaMalloc(&ptr,bytes)); }
    ~Allocation() { cudaFree(ptr); }
};
struct Graph {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    ~Graph() { if(executable) cudaGraphExecDestroy(executable); if(graph) cudaGraphDestroy(graph); }
};
struct Events {
    cudaEvent_t start{},stop{};
    Events() { check(cudaEventCreate(&start)); check(cudaEventCreate(&stop)); }
    ~Events() { cudaEventDestroy(start); cudaEventDestroy(stop); }
};
struct Weights { std::vector<std::vector<float>> arrays; };
static Weights load_weights(const std::string& path) {
    std::ifstream in(path,std::ios::binary);
    if(!in) throw std::runtime_error("Cannot open weights");
    char magic[8]; uint32_t header[4];
    if(!in.read(magic,8) || !in.read(reinterpret_cast<char*>(header),16) ||
       std::string(magic,8)!=std::string("HCNNv1\0\0",8)) throw std::runtime_error("Invalid weight header");
    if(header[0]!=C1 || header[1]!=C2 || header[2]!=HIDDEN)
        throw std::runtime_error("Weight dimensions differ from compiled CNN_MODEL");
    std::vector<size_t> sizes={C1*9,C1,C2*C1*9,C2,(HIDDEN?HIDDEN:10)*C2*49,HIDDEN?HIDDEN:10};
    if(HIDDEN) { sizes.push_back(10*HIDDEN); sizes.push_back(10); }
    size_t total=std::accumulate(sizes.begin(),sizes.end(),size_t(0));
    if(total!=header[3]) throw std::runtime_error("Invalid weight count");
    Weights result;
    for(auto size:sizes) {
        result.arrays.emplace_back(size);
        auto& a=result.arrays.back();
        if(!in.read(reinterpret_cast<char*>(a.data()),a.size()*4)) throw std::runtime_error("Truncated weights");
        for(float value:a) if(!std::isfinite(value)) throw std::runtime_error("Non-finite weights");
    }
    if(in.peek()!=EOF) throw std::runtime_error("Unexpected weight payload");
    return result;
}
extern "C" __global__ void normalize_u8(const unsigned char* input,float* output,int count) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) output[i]=__fdiv_rn(float(input[i]),255.0f);
}

class Engine {
    std::vector<std::unique_ptr<Allocation>> owned;
    Stream stream;
    std::map<int,std::unique_ptr<Graph>> graphs;
    struct FixedChunk {
        const unsigned char* input;
        int* output;
        int count;
        std::unique_ptr<Graph> graph;
    };
    std::vector<FixedChunk> fixed_chunks;
    Graph whole_graph;
    const unsigned char* whole_input{};
    int* whole_output{};
    int whole_count{};
    Graph persistent_start_graph;
    const unsigned char* persistent_start_input{};
    int* persistent_start_output{};
    int persistent_start_count{};
    int persistent_start_chunks{};
    std::vector<float*> weights;
    float *x{},*c1{},*p1{},*c2{},*p2{},*hidden{},*logits{};
    int* predictions{};
    std::string variant;
    std::string base_variant;
    bool dense_reuse{};
    bool gpu_normalization{};
    unsigned char* raw_input{};
    float* normalization_lut{};
    float* binary_conv1_lut{};
    signed char* binary_qfc_weights{};
    signed char* binary_features{};
    float* binary_fc_inv_scales{};
    int* binary_chunk_flags{};
    std::array<std::unique_ptr<Graph>,8> persistent_copy_graphs;
    std::array<const unsigned char*,8> persistent_copy_inputs{};
    std::array<Engine*,8> persistent_copy_destinations{};
    template<class T> T* allocate(size_t count) {
        auto ptr=std::make_unique<Allocation>(count*sizeof(T));
        auto result=static_cast<T*>(ptr->ptr); owned.push_back(std::move(ptr)); return result;
    }
    void launch_conv1(int n) {
        if(gpu_normalization && CONV1_WIDE==1)
            conv1_uint8_wide<7,128><<<dim3(n,2),512,0,stream.value>>>(raw_input,weights[0],weights[1],p1,n);
        else if(gpu_normalization && CONV1_WIDE==2)
            conv1_uint8_wide<14,256><<<n,1024,0,stream.value>>>(raw_input,weights[0],weights[1],p1,n);
        else if(gpu_normalization && FUSE_INPUT_NORMALIZATION) {
#if CONV1_IMPL==1
            conv1_14x14_r4_vec2<224,0><<<n,224,0,stream.value>>>(raw_input,weights[0],weights[1],p1,normalization_lut);
#elif CONV1_IMPL==2
            conv1_14x14_r4_vec2<256,0><<<n,256,0,stream.value>>>(raw_input,weights[0],weights[1],p1,normalization_lut);
#elif CONV1_IMPL==3
            conv1_14x14_r4_vec2<224,1><<<n,224,0,stream.value>>>(raw_input,weights[0],weights[1],p1,normalization_lut);
#elif CONV1_IMPL==4
            conv1_14x14_r4_vec2<224,2><<<n,224,0,stream.value>>>(raw_input,weights[0],weights[1],p1,normalization_lut);
#else
            conv1_uint8_tiled<<<dim3(2,4,n*((C1+3)/4)),128,18*10*4,stream.value>>>(raw_input,weights[0],weights[1],p1,n);
#endif
        } else
            conv1_tiled<<<dim3(2,4,n*((C1+3)/4)),128,18*10*4,stream.value>>>(x,weights[0],weights[1],p1,n);
    }
    void launch_conv2(int n) {
        if(base_variant=="multi2") {
#if CONV2_IMPL==1
            conv2_7x7_r8_vec2<<<(n+4)/5,256,0,stream.value>>>(p1,weights[2],weights[3],p2,n);
#else
            conv2_multi2<<<dim3(1,2,n*((C2+7)/8)),128,C1*18*10*4,stream.value>>>(p1,weights[2],weights[3],p2,n);
#endif
        } else if(base_variant=="multi4") {
            conv2_multi4<<<dim3(1,2,n*((C2+15)/16)),128,C1*18*10*4,stream.value>>>(p1,weights[2],weights[3],p2,n);
        } else {
            conv2_tiled<<<dim3(1,2,n*((C2+3)/4)),128,C1*18*10*4,stream.value>>>(p1,weights[2],weights[3],p2,n);
        }
    }
    void kernels(int n) {
        if(gpu_normalization && FUSE_NETWORK) {
            static_assert(HIDDEN==0,"Whole-network fusion requires no hidden FC");
#if NETWORK_IMPL==1
            cnn_full_uint8_r<2><<<n,224,0,stream.value>>>(raw_input,normalization_lut,weights[0],weights[1],weights[2],weights[3],weights[4],weights[5],predictions,n);
#elif NETWORK_IMPL==2
            cnn_full_uint8_r<4><<<n,224,0,stream.value>>>(raw_input,normalization_lut,weights[0],weights[1],weights[2],weights[3],weights[4],weights[5],predictions,n);
#elif NETWORK_IMPL==3
            cnn_full_uint8_wmma<<<n,224,0,stream.value>>>(raw_input,normalization_lut,weights[0],weights[1],weights[2],weights[3],weights[4],weights[5],predictions,n);
#elif NETWORK_IMPL==4 || NETWORK_IMPL==7 || NETWORK_IMPL==8 || NETWORK_IMPL==9 || NETWORK_IMPL==10
#if NETWORK_IMPL==10
            cnn_full_binary<false,BINARY_IMAGES_PER_BLOCK><<<std::min((n+BINARY_IMAGES_PER_BLOCK-1)/BINARY_IMAGES_PER_BLOCK,468),BINARY_THREADS,0,stream.value>>>(raw_input,binary_conv1_lut,weights[0],weights[1],weights[2],weights[3],weights[4],weights[5],binary_qfc_weights,binary_fc_inv_scales,binary_features,predictions,n,nullptr,0);
#else
            cnn_full_binary<false,BINARY_IMAGES_PER_BLOCK><<<(n+BINARY_IMAGES_PER_BLOCK-1)/BINARY_IMAGES_PER_BLOCK,BINARY_THREADS,0,stream.value>>>(raw_input,binary_conv1_lut,weights[0],weights[1],weights[2],weights[3],weights[4],weights[5],binary_qfc_weights,binary_fc_inv_scales,binary_features,predictions,n,nullptr,0);
#endif
#if NETWORK_IMPL==9
            binary_fc_dp4a<<<(n+7)/8,256,0,stream.value>>>(binary_features,binary_qfc_weights,binary_fc_inv_scales,weights[5],predictions,n);
#endif
#elif NETWORK_IMPL==6
            cnn_full_binary_warp<false><<<(n+6)/7,224,0,stream.value>>>(raw_input,binary_conv1_lut,weights[2],weights[3],weights[4],weights[5],predictions,n);
#else
            cnn_full_uint8<<<n,FUSED_THREADS,0,stream.value>>>(raw_input,weights[0],weights[1],weights[2],weights[3],weights[4],weights[5],predictions,n);
#endif
            check(cudaGetLastError()); return;
        }
        if(gpu_normalization && !FUSE_INPUT_NORMALIZATION && !CONV1_WIDE) normalize_u8<<<(n*784+255)/256,256,0,stream.value>>>(raw_input,x,n*784);
        if(base_variant=="naive") {
            conv_naive<<<(n*C1*784+255)/256,256,0,stream.value>>>(x,weights[0],weights[1],c1,n,1,C1,28);
            relu<<<(n*C1*784+255)/256,256,0,stream.value>>>(c1,n*C1*784);
            max_pool<<<(n*C1*196+255)/256,256,0,stream.value>>>(c1,p1,n,C1,28);
            conv_naive<<<(n*C2*196+255)/256,256,0,stream.value>>>(p1,weights[2],weights[3],c2,n,C1,C2,14);
            relu<<<(n*C2*196+255)/256,256,0,stream.value>>>(c2,n*C2*196);
            max_pool<<<(n*C2*49+255)/256,256,0,stream.value>>>(c2,p2,n,C2,14);
            int co=HIDDEN?HIDDEN:10;
            dense_naive<<<(n*co+255)/256,256,0,stream.value>>>(p2,weights[4],weights[5],HIDDEN?hidden:logits,n,C2*49,co,HIDDEN!=0);
            if(HIDDEN) dense_naive<<<(n*10+255)/256,256,0,stream.value>>>(hidden,weights[6],weights[7],logits,n,HIDDEN,10,0);
            classify<<<(n+255)/256,256,0,stream.value>>>(logits,predictions,n);
        } else {
            if(base_variant=="direct") {
                conv1_direct<<<(n*C1*196+255)/256,256,0,stream.value>>>(x,weights[0],weights[1],p1,n);
                conv2_direct<<<(n*C2*49+255)/256,256,0,stream.value>>>(p1,weights[2],weights[3],p2,n);
            } else {
                launch_conv1(n);
                if(FUSE_CONV2_FC) {
#if CONV2_IMPL==1
                    conv2_classifier_r8_fused<<<(n+4)/5,256,0,stream.value>>>(p1,weights[2],weights[3],weights[4],weights[5],predictions,n);
#else
                    conv2_classifier_fused<<<n,CONV2_FC_THREADS,0,stream.value>>>(p1,weights[2],weights[3],weights[4],weights[5],predictions,n);
#endif
                    check(cudaGetLastError()); return;
                }
                launch_conv2(n);
            }
            if(HIDDEN) {
                if(dense_reuse)
                    dense_batch_reuse<<<dim3((HIDDEN+31)/32,(n+7)/8,1),256,0,stream.value>>>(
                        p2,weights[4],weights[5],hidden,n,C2*49,HIDDEN,1);
                else
                    dense_warp<<<n,128,0,stream.value>>>(p2,weights[4],weights[5],hidden,C2*49,HIDDEN,1);
            }
            int wi=HIDDEN?6:4;
            if(FC_WARP32) {
                classifier_warp32<<<(n+3)/4,128,0,stream.value>>>(p2,weights[4],weights[5],predictions,n);
                check(cudaGetLastError()); return;
            }
            dense_classify<<<n,128,0,stream.value>>>(HIDDEN?hidden:p2,weights[wi],weights[wi+1],logits,predictions,HIDDEN?HIDDEN:C2*49);
        }
        check(cudaGetLastError());
    }
public:
    int capacity;
    Engine(const Weights& w,int batch,std::string v,bool use_uint8=false):variant(std::move(v)),gpu_normalization(use_uint8),capacity(batch) {
        dense_reuse=variant.size()>6 && variant.compare(variant.size()-6,6,"_dense")==0;
        base_variant=dense_reuse ? variant.substr(0,variant.size()-6) : variant;
        static_assert(FUSED_THREADS==128 || FUSED_THREADS==256,"Supported fused block sizes are 128/256");
        if(FUSE_INPUT_NORMALIZATION && gpu_normalization && base_variant!="multi2" && base_variant!="multi4")
            throw std::runtime_error("Fused uint8 input requires a tiled multi2/multi4 convolution");
        if(batch<1 || size_t(batch)*((std::max(C1,C2)+3)/4)>65535) throw std::runtime_error("Invalid batch capacity");
        if(gpu_normalization) raw_input=allocate<unsigned char>(size_t(batch)*ENGINE_INPUT_BYTES);
        x=allocate<float>(size_t(batch)*784); c1=allocate<float>(size_t(batch)*C1*784);
        p1=allocate<float>(size_t(batch)*C1*196); c2=allocate<float>(size_t(batch)*C2*196);
        p2=allocate<float>(size_t(batch)*C2*49); logits=allocate<float>(size_t(batch)*10);
        if(HIDDEN) hidden=allocate<float>(size_t(batch)*HIDDEN);
        predictions=allocate<int>(batch);
#if CONV1_IMPL==4
        normalization_lut=allocate<float>(256);
        init_u8_normalization_lut<<<1,256,0,stream.value>>>(normalization_lut);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream.value));
#endif
        for(const auto& a:w.arrays) {
            auto ptr=allocate<float>(a.size()); check(cudaMemcpy(ptr,a.data(),a.size()*4,cudaMemcpyHostToDevice)); weights.push_back(ptr);
        }
#if BINARY_FC_DP4A || BINARY_SPLIT_FC
        constexpr int FEATURES=C2*49,ACTIVE_FEATURES=(C2-1)*49,QFEATURES=384;
        std::vector<signed char> quantized(10*QFEATURES);
        std::vector<float> inverse_scales(10);
        for(int c=0;c<10;++c) {
            float maximum=0.0f;
            for(int k=0;k<ACTIVE_FEATURES;++k)
                maximum=std::max(maximum,std::abs(w.arrays[4][c*FEATURES+k]));
            const float scale=127.0f/maximum;
            inverse_scales[c]=1.0f/(8.0f*scale);
            for(int lane=0;lane<32;++lane) for(int q=0;q<3;++q) for(int b=0;b<4;++b) {
                const int k=lane+(q*4+b)*32;
                const int value=k<ACTIVE_FEATURES?
                    static_cast<int>(std::nearbyint(w.arrays[4][c*FEATURES+k]*scale)):0;
                quantized[c*QFEATURES+q*128+lane*4+b]=static_cast<signed char>(value);
            }
        }
        binary_qfc_weights=allocate<signed char>(quantized.size());
        binary_fc_inv_scales=allocate<float>(inverse_scales.size());
        check(cudaMemcpy(binary_qfc_weights,quantized.data(),quantized.size(),cudaMemcpyHostToDevice));
        check(cudaMemcpy(binary_fc_inv_scales,inverse_scales.data(),inverse_scales.size()*4,cudaMemcpyHostToDevice));
#endif
#if BINARY_SPLIT_FC
        binary_features=allocate<signed char>(size_t(batch)*384);
#endif
#if NETWORK_IMPL==10
        binary_chunk_flags=allocate<int>(8);
        check(cudaMemset(binary_chunk_flags,0,8*sizeof(int)));
#endif
#if NETWORK_IMPL>=4
        binary_conv1_lut=allocate<float>(C1*512);
        init_binary_conv1_lut<<<512,C1,0,stream.value>>>(weights[0],weights[1],binary_conv1_lut);
        check(cudaGetLastError()); check(cudaStreamSynchronize(stream.value));
#endif
    }
    ~Engine() { cudaStreamSynchronize(stream.value); }
    void upload(const float* input,int n) {
        if(n<1 || n>capacity) throw std::runtime_error("Invalid upload batch");
        check(cudaMemcpyAsync(x,input,size_t(n)*784*4,cudaMemcpyHostToDevice,stream.value));
    }
    void upload_raw(const unsigned char* input,int n) {
        if(!gpu_normalization || n<1 || n>capacity) throw std::runtime_error("Invalid uint8 upload");
        check(cudaMemcpyAsync(raw_input,input,size_t(n)*ENGINE_INPUT_BYTES,cudaMemcpyHostToDevice,stream.value));
    }
    void forward(int n,bool graph) {
        if(!graph) { kernels(n); return; }
        if(!graphs.count(n)) {
            auto g=std::make_unique<Graph>();
            check(cudaStreamBeginCapture(stream.value,cudaStreamCaptureModeThreadLocal));
            kernels(n);
            check(cudaStreamEndCapture(stream.value,&g->graph));
            check(cudaGraphInstantiate(&g->executable,g->graph,nullptr,nullptr,0));
            graphs[n]=std::move(g);
        }
        check(cudaGraphLaunch(graphs[n]->executable,stream.value));
    }
    void download(int* output,int n,bool wait=true) {
        check(cudaMemcpyAsync(output,predictions,size_t(n)*4,cudaMemcpyDeviceToHost,stream.value)); if(wait) sync();
    }
    void sync() { check(cudaStreamSynchronize(stream.value)); }
    void record_event(cudaEvent_t event) { check(cudaEventRecord(event,stream.value)); }
    void enqueue_chunk(const unsigned char* input,int* output,int count) {
        if(!gpu_normalization || count<1 || count>capacity)
            throw std::runtime_error("Invalid fixed chunk for uint8 pipeline");
        FixedChunk* chunk=nullptr;
        for(auto& candidate:fixed_chunks)
            if(candidate.input==input && candidate.output==output && candidate.count==count) { chunk=&candidate; break; }
        if(!chunk) {
            auto graph=std::make_unique<Graph>();
            check(cudaStreamBeginCapture(stream.value,cudaStreamCaptureModeThreadLocal));
            upload_raw(input,count); kernels(count); download(output,count,false);
            check(cudaStreamEndCapture(stream.value,&graph->graph));
            check(cudaGraphInstantiate(&graph->executable,graph->graph,nullptr,nullptr,0));
            fixed_chunks.push_back({input,output,count,std::move(graph)});
            chunk=&fixed_chunks.back();
        }
        check(cudaGraphLaunch(chunk->graph->executable,stream.value));
    }
    void enqueue_chunk_direct(const unsigned char* input,int* output,int count) {
        if(!gpu_normalization || count<1 || count>capacity)
            throw std::runtime_error("Invalid direct chunk for uint8 pipeline");
        // host->device copies from a registered page-cache mapping are issued on the stream
        // instead of being frozen inside a Graph, which keeps DMA working for file-backed pins.
        upload_raw(input,count); forward(count,true); download(output,count,false);
    }
    void enqueue_persistent_start(const unsigned char* input,int* output,int count,int chunks) {
#if NETWORK_IMPL==10
        if(!gpu_normalization || count!=capacity || count!=10000 || chunks<2 || chunks>8)
            throw std::runtime_error("Invalid persistent whole-request configuration");
        const int chunk_images=count/chunks;
        if(count%chunks || chunk_images%BINARY_IMAGES_PER_BLOCK)
            throw std::runtime_error("Persistent chunks must align to images per block");
        if(!persistent_start_graph.executable) {
            persistent_start_input=input; persistent_start_output=output;
            persistent_start_count=count; persistent_start_chunks=chunks;
            check(cudaStreamBeginCapture(stream.value,cudaStreamCaptureModeThreadLocal));
            const int full_blocks=(count+BINARY_IMAGES_PER_BLOCK-1)/BINARY_IMAGES_PER_BLOCK;
            cnn_full_binary<false,BINARY_IMAGES_PER_BLOCK><<<std::min(full_blocks,468),BINARY_THREADS,0,stream.value>>>(raw_input,binary_conv1_lut,weights[0],weights[1],weights[2],weights[3],weights[4],weights[5],binary_qfc_weights,binary_fc_inv_scales,binary_features,predictions,count,binary_chunk_flags,chunk_images);
            check(cudaGetLastError());
            // Reset only after every block has observed its flag; requests are synchronized.
            for(int chunk=0;chunk<chunks;++chunk)
                check(cuStreamWriteValue32(stream.value,reinterpret_cast<CUdeviceptr>(binary_chunk_flags+chunk),0,0));
            download(output,count,false);
            check(cudaStreamEndCapture(stream.value,&persistent_start_graph.graph));
            check(cudaGraphInstantiate(&persistent_start_graph.executable,persistent_start_graph.graph,nullptr,nullptr,0));
        }
        if(input!=persistent_start_input || output!=persistent_start_output ||
           count!=persistent_start_count || chunks!=persistent_start_chunks)
            throw std::runtime_error("Persistent Graph pointer or geometry changed");
        check(cudaGraphLaunch(persistent_start_graph.executable,stream.value));
#else
        (void)input;(void)output;(void)count;(void)chunks;
        throw std::runtime_error("Persistent pipeline requires NETWORK_IMPL=10");
#endif
    }
    void enqueue_persistent_copy(Engine* destination,const unsigned char* input,int chunk,int chunk_images) {
#if NETWORK_IMPL==10
        if(!destination || !destination->gpu_normalization || chunk<0 || chunk>=8 ||
           chunk_images!=capacity || size_t(chunk+1)*chunk_images>size_t(destination->capacity))
            throw std::runtime_error("Invalid persistent copy chunk");
        auto& graph=persistent_copy_graphs[chunk];
        if(!graph) {
            persistent_copy_inputs[chunk]=input; persistent_copy_destinations[chunk]=destination;
            graph=std::make_unique<Graph>();
            check(cudaStreamBeginCapture(stream.value,cudaStreamCaptureModeThreadLocal));
            check(cudaMemcpyAsync(destination->raw_input+size_t(chunk)*chunk_images*ENGINE_INPUT_BYTES,
                input,size_t(chunk_images)*ENGINE_INPUT_BYTES,cudaMemcpyHostToDevice,stream.value));
            // The write is ordered after this chunk's DMA and does not require a free SM.
            check(cuStreamWriteValue32(stream.value,reinterpret_cast<CUdeviceptr>(destination->binary_chunk_flags+chunk),1,0));
            check(cudaStreamEndCapture(stream.value,&graph->graph));
            check(cudaGraphInstantiate(&graph->executable,graph->graph,nullptr,nullptr,0));
        }
        if(input!=persistent_copy_inputs[chunk] || destination!=persistent_copy_destinations[chunk])
            throw std::runtime_error("Persistent copy Graph pointer changed");
        check(cudaGraphLaunch(graph->executable,stream.value));
#else
        (void)destination;(void)input;(void)chunk;(void)chunk_images;
        throw std::runtime_error("Persistent pipeline requires NETWORK_IMPL=10");
#endif
    }
    void debug_sparsity_stats(int n) {
        launch_conv1(n);
        sync();
        std::vector<unsigned char> raw(size_t(n)*784);
        std::vector<float> pooled(size_t(n)*C1*196);
        check(cudaMemcpy(raw.data(),raw_input,raw.size(),cudaMemcpyDeviceToHost));
        check(cudaMemcpy(pooled.data(),p1,pooled.size()*4,cudaMemcpyDeviceToHost));
        conv1_uint8_tiled<<<dim3(2,4,n*((C1+3)/4)),128,18*10*4,stream.value>>>(raw_input,weights[0],weights[1],c1,n);
        sync();
        std::vector<float> reference(pooled.size());
        check(cudaMemcpy(reference.data(),c1,reference.size()*4,cudaMemcpyDeviceToHost));
        size_t intermediate_different=0;
        std::array<uint64_t,C1> pooled_zero_values{};
        for(size_t i=0;i<pooled.size();++i) {
            intermediate_different+=pooled[i]!=reference[i];
            pooled_zero_values[(i/196)%C1]+=pooled[i]==0.0f;
        }
        std::cout<<"SPARSITY conv1_intermediate_different "<<intermediate_different<<"/"<<pooled.size()<<"\n";
        for(int ic=0;ic<C1;++ic)
            std::cout<<"SPARSITY conv1_ic"<<ic<<"_zero_values "<<pooled_zero_values[ic]<<"/"<<size_t(n)*196
                     <<" percent "<<100.0*pooled_zero_values[ic]/(double(n)*196)<<"\n";
        auto raw_zero=[&](int sample,int point) {
            const int py=point/14,px=point%14;
            for(int dy=0;dy<4;++dy) for(int dx=0;dx<4;++dx) {
                const int y=py*2+dy-1,x=px*2+dx-1;
                if(y>=0 && y<28 && x>=0 && x<28 && raw[(sample*28+y)*28+x]) return false;
            }
            return true;
        };
        auto pooled_zero=[&](int sample,int ic,int point) {
            const int py=point/7,px=point%7;
            for(int dy=0;dy<4;++dy) for(int dx=0;dx<4;++dx) {
                const int y=py*2+dy-1,x=px*2+dx-1;
                if(y>=0 && y<14 && x>=0 && x<14 &&
                   pooled[((sample*C1+ic)*14+y)*14+x]!=0.0f) return false;
            }
            return true;
        };
        uint64_t conv1_zero=0,conv1_warp_zero=0;
        std::array<uint64_t,C1> conv2_zero{},conv2_warp_zero{},conv2_warp_total{};
        for(int sample=0;sample<n;++sample) {
            for(int point=0;point<196;++point) conv1_zero+=raw_zero(sample,point);
            for(int warp=0;warp<7;++warp) {
                bool all_zero=true;
                for(int lane=0;lane<32;++lane) {
                    const int point=warp*32+lane;
                    if(point<196 && !raw_zero(sample,point)) all_zero=false;
                }
                conv1_warp_zero+=all_zero;
            }
            for(int ic=0;ic<C1;++ic) for(int point=0;point<49;++point) {
                int nonzero=0;
                const int py=point/7,px=point%7;
                for(int dy=0;dy<4;++dy) for(int dx=0;dx<4;++dx) {
                    const int y=py*2+dy-1,x=px*2+dx-1;
                    if(y>=0 && y<14 && x>=0 && x<14)
                        nonzero+=pooled[((sample*C1+ic)*14+y)*14+x]!=0.0f;
                }
                conv2_zero[ic]+=nonzero==0;
            }
        }
        const int blocks=(n+4)/5;
        for(int block=0;block<blocks;++block) for(int warp=0;warp<8;++warp)
            for(int ic=0;ic<C1;++ic) {
                bool any=false,all_zero=true;
                for(int lane=0;lane<32;++lane) {
                    const int tid=warp*32+lane,bi=tid/49,point=tid%49;
                    const int sample=block*5+bi;
                    if(bi>=5 || sample>=n) continue;
                    any=true;
                    if(!pooled_zero(sample,ic,point)) all_zero=false;
                }
                if(any) { ++conv2_warp_total[ic];conv2_warp_zero[ic]+=all_zero; }
            }
        const double conv1_total=double(n)*196,conv1_warps=double(n)*7;
        std::cout<<std::setprecision(6)
                 <<"SPARSITY conv1_zero_windows "<<conv1_zero<<"/"<<uint64_t(conv1_total)
                 <<" percent "<<100.0*conv1_zero/conv1_total<<"\n"
                 <<"SPARSITY conv1_uniform_zero_warps "<<conv1_warp_zero<<"/"<<uint64_t(conv1_warps)
                 <<" percent "<<100.0*conv1_warp_zero/conv1_warps<<"\n";
        for(int ic=0;ic<C1;++ic) {
            const double total=double(n)*49;
            std::cout<<"SPARSITY conv2_ic"<<ic<<"_zero_windows "<<conv2_zero[ic]<<"/"<<uint64_t(total)
                     <<" percent "<<100.0*conv2_zero[ic]/total<<"\n"
                     <<"SPARSITY conv2_ic"<<ic<<"_uniform_zero_warps "<<conv2_warp_zero[ic]<<"/"<<conv2_warp_total[ic]
                     <<" percent "<<100.0*conv2_warp_zero[ic]/conv2_warp_total[ic]<<"\n";
        }
    }
    void debug_wmma_layers() {
#if NETWORK_IMPL==3
        float* d1=allocate<float>(C1*16*16);
        float* d2=allocate<float>(C2*49);
        cnn_full_uint8_wmma<<<1,224,0,stream.value>>>(raw_input,normalization_lut,
            weights[0],weights[1],weights[2],weights[3],weights[4],weights[5],predictions,1,d1,d2);
        conv1_uint8_tiled<<<dim3(2,4,1),128,18*10*4,stream.value>>>(raw_input,weights[0],weights[1],p1,1);
        conv2_7x7_r8_vec2<<<1,256,0,stream.value>>>(p1,weights[2],weights[3],p2,1);
        check(cudaGetLastError()); sync();
        std::vector<float> hp1(C1*196),hp2(C2*49),hd1(C1*256),hd2(C2*49);
        check(cudaMemcpy(hp1.data(),p1,hp1.size()*4,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(hp2.data(),p2,hp2.size()*4,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(hd1.data(),d1,hd1.size()*4,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(hd2.data(),d2,hd2.size()*4,cudaMemcpyDeviceToHost));
        float max1=0.0f,max2=0.0f; int diff1=0,diff2=0;
        for(int co=0;co<C1;++co) for(int y=0;y<14;++y) for(int x=0;x<14;++x) {
            const float a=hp1[(co*14+y)*14+x],b=hd1[co*256+(y+1)*16+x+1];
            if(a!=b) ++diff1; max1=std::max(max1,std::abs(a-b));
        }
        for(int i=0;i<C2*49;++i) {
            if(hp2[i]!=hd2[i]) ++diff2; max2=std::max(max2,std::abs(hp2[i]-hd2[i]));
        }
        std::cout<<"WMMA_DEBUG p1_diff "<<diff1<<" max "<<max1<<" p2_diff "<<diff2<<" max "<<max2<<"\n";
        for(int co=0;co<C1;++co) {
            std::cout<<"WMMA_DEBUG p1_channel "<<co<<"\n";
            for(int i=0;i<14;++i) std::cout<<i<<" base "<<hp1[co*196+i]<<" candidate "<<hd1[co*256+16+i+1]<<"\n";
        }
        for(int co=0;co<C2;++co) {
            std::cout<<"WMMA_DEBUG p2_channel "<<co<<"\n";
            for(int i=0;i<7;++i) std::cout<<i<<" base "<<hp2[co*49+i]<<" candidate "<<hd2[co*49+i]<<"\n";
        }
#endif
    }
    void debug_compare_conv2(int n) {
        conv1_uint8_tiled<<<dim3(2,4,n*((C1+3)/4)),128,18*10*4,stream.value>>>(raw_input,weights[0],weights[1],p1,n);
        conv2_multi2<<<dim3(1,2,n*((C2+7)/8)),128,C1*18*10*4,stream.value>>>(p1,weights[2],weights[3],c2,n);
        conv2_7x7_r8_vec2<<<(n+4)/5,256,0,stream.value>>>(p1,weights[2],weights[3],p2,n);
        check(cudaGetLastError()); sync();
        const size_t count=size_t(n)*C2*49;
        std::vector<float> baseline(count),candidate(count);
        check(cudaMemcpy(baseline.data(),c2,count*4,cudaMemcpyDeviceToHost));
        check(cudaMemcpy(candidate.data(),p2,count*4,cudaMemcpyDeviceToHost));
        size_t different=0,nonzero=0; float maximum=0.0f;
        std::array<size_t,7> by_py{}; std::array<size_t,5> by_bi{};
        for(size_t i=0;i<count;++i) {
            const size_t spatial=i%49,py=spatial/7,bi=(i/(C2*49))%5;
            if(baseline[i]!=candidate[i]) { ++different; ++by_py[py]; ++by_bi[bi]; }
            nonzero+=candidate[i]!=0.0f;
            maximum=std::max(maximum,std::abs(baseline[i]-candidate[i]));
        }
        std::cout<<"CONV2_DEBUG different "<<different<<"/"<<count<<" nonzero "<<nonzero<<" max_abs "<<maximum<<"\n";
        for(int py=0;py<7;++py) std::cout<<"CONV2_DEBUG py "<<py<<" diff "<<by_py[py]<<"\n";
        for(int bi=0;bi<5;++bi) std::cout<<"CONV2_DEBUG bi "<<bi<<" diff "<<by_bi[bi]<<"\n";
        for(int co=0;co<C2;++co) {
            std::cout<<"CONV2_DEBUG channel "<<co<<"\n";
            for(int i=0;i<7;++i)
                std::cout<<i<<" base "<<baseline[co*49+i]<<" candidate "<<candidate[co*49+i]<<"\n";
        }
    }
    std::array<std::vector<double>,3> profile_layers(int n,int iterations) {
        if(!gpu_normalization || !FUSE_INPUT_NORMALIZATION || CONV1_WIDE || base_variant!="multi2" || HIDDEN || !FC_WARP32)
            throw std::runtime_error("Layer profiler requires the frozen uint8 multi2 configuration");
        if(n<1 || n>capacity || iterations<1) throw std::runtime_error("Invalid layer profile configuration");
        Events events;
        std::array<std::vector<double>,3> samples;
        for(int layer=0;layer<3;++layer) {
            auto launch=[&]() {
                if(layer==0)
                    launch_conv1(n);
                else if(layer==1)
                    launch_conv2(n);
                else
                    classifier_warp32<<<(n+3)/4,128,0,stream.value>>>(p2,weights[4],weights[5],predictions,n);
                check(cudaGetLastError());
            };
            for(int i=0;i<10;++i) launch();
            check(cudaStreamSynchronize(stream.value));
            samples[layer].reserve(iterations);
            for(int i=0;i<iterations;++i) {
                check(cudaEventRecord(events.start,stream.value));
                launch();
                check(cudaEventRecord(events.stop,stream.value));
                check(cudaEventSynchronize(events.stop));
                float elapsed=0.0f;
                check(cudaEventElapsedTime(&elapsed,events.start,events.stop));
                samples[layer].push_back(elapsed);
            }
        }
        return samples;
    }
    double profile_kernel_graph(int n,cudaEvent_t begin,cudaEvent_t end) {
        if(!graphs.count(n)) throw std::runtime_error("Kernel diagnostic requires warm Graph");
        check(cudaEventRecord(begin,stream.value));
        forward(n,true);
        check(cudaEventRecord(end,stream.value)); sync();
        float elapsed=0;check(cudaEventElapsedTime(&elapsed,begin,end));return elapsed;
    }
    // Diagnostic only. Formal entry points never call this instrumentation.
    double profile_ready_whole_request(const unsigned char* input,int* output,int count,
                                      cudaEvent_t begin,cudaEvent_t end) {
        if(!whole_graph.executable || input!=whole_input || output!=whole_output || count!=whole_count)
            throw std::runtime_error("Diagnostic Graph must already be initialized");
        check(cudaEventRecord(begin,stream.value));
        check(cudaGraphLaunch(whole_graph.executable,stream.value));
        check(cudaEventRecord(end,stream.value)); sync();
        float elapsed=0; check(cudaEventElapsedTime(&elapsed,begin,end)); return elapsed;
    }
    void run_host_whole_request(const unsigned char* input,int* output,int count) {
        if(!gpu_normalization || count!=10000) throw std::runtime_error("Host whole request requires uint8 input and 10000 images");
        if(!whole_graph.executable) {
            whole_input=input; whole_output=output; whole_count=count;
            check(cudaStreamBeginCapture(stream.value,cudaStreamCaptureModeThreadLocal));
            cnn_full_binary<true,BINARY_IMAGES_PER_BLOCK><<<(count+BINARY_IMAGES_PER_BLOCK-1)/BINARY_IMAGES_PER_BLOCK,BINARY_THREADS,0,stream.value>>>(input,binary_conv1_lut,weights[0],weights[1],weights[2],weights[3],weights[4],weights[5],binary_qfc_weights,binary_fc_inv_scales,binary_features,predictions,count,nullptr,0);
#if NETWORK_IMPL==9
            binary_fc_dp4a<<<(count+7)/8,256,0,stream.value>>>(binary_features,binary_qfc_weights,binary_fc_inv_scales,weights[5],predictions,count);
#endif
            check(cudaGetLastError());
            download(output,count,false);
            check(cudaStreamEndCapture(stream.value,&whole_graph.graph));
            check(cudaGraphInstantiate(&whole_graph.executable,whole_graph.graph,nullptr,nullptr,0));
        }
        if(input!=whole_input || output!=whole_output || count!=whole_count)
            throw std::runtime_error("Host whole-request Graph pointer or image count changed");
        check(cudaGraphLaunch(whole_graph.executable,stream.value)); sync();
    }
    void run_whole_request(const unsigned char* input,int* output,int count) {
        if(!gpu_normalization || count!=10000) throw std::runtime_error("Whole request requires uint8 input and 10000 images");
        if(!whole_graph.executable) {
            whole_input=input; whole_output=output; whole_count=count;
            check(cudaStreamBeginCapture(stream.value,cudaStreamCaptureModeThreadLocal));
            for(int image=0;image<count;image+=capacity) {
                int n=std::min(capacity,count-image);
                upload_raw(input+size_t(image)*ENGINE_INPUT_BYTES,n); kernels(n); download(output+image,n,false);
            }
            check(cudaStreamEndCapture(stream.value,&whole_graph.graph));
            check(cudaGraphInstantiate(&whole_graph.executable,whole_graph.graph,nullptr,nullptr,0));
        }
        if(input!=whole_input || output!=whole_output || count!=whole_count)
            throw std::runtime_error("Whole-request Graph pointer or image count changed");
        check(cudaGraphLaunch(whole_graph.executable,stream.value)); sync();
    }
};
