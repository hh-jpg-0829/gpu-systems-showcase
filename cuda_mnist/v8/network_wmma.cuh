// V8 Tensor Core candidate: FP16 inputs, FP32 accumulation, one block per image.
// Spatial 4x4 tiles map directly to 2x2 max-pooled outputs.
#pragma once
#include <cuda_fp16.h>
#include <mma.h>

static_assert(C1==4 && C2==8 && HIDDEN==0,"cnn_full_uint8_wmma requires the frozen 4/8 CNN");

__global__ void __launch_bounds__(224,4)
cnn_full_uint8_wmma(const unsigned char* __restrict__ input,
                    const float* __restrict__ lut,
                    const float* __restrict__ w1,const float* __restrict__ b1,
                    const float* __restrict__ w2,const float* __restrict__ b2,
                    const float* __restrict__ wf,const float* __restrict__ fb,
                    int* __restrict__ predictions,int n,
                    float* __restrict__ debug_p1=nullptr,float* __restrict__ debug_p2=nullptr) {
    constexpr int TILES1=49,TILES2=16,WARPS=7,FEATURES=392;
    __shared__ __align__(16) float s_p1[C1*16*16];
    __shared__ __align__(16) float s_p2[FEATURES];
    __shared__ __align__(16) __half s_a[WARPS][16*16];
    __shared__ __align__(16) float s_c[WARPS][16*16];
    __shared__ __align__(16) __half s_b1[16*16];
    __shared__ __align__(16) __half s_b2[3][16*16];
    __shared__ float s_b1f[C1],s_b2f[C2];
    __shared__ float s_scores[10];
    const int tid=threadIdx.x,lane=tid&31,warp=tid>>5,image=blockIdx.x;
    if(image>=n) return;
    for(int i=tid;i<C1*16*16;i+=224) s_p1[i]=0.0f;
    for(int i=tid;i<256;i+=224) {
        const int k=i>>4,co=i&15;
        s_b1[i]=__float2half_rn(k<9 && co<C1?w1[co*9+k]:0.0f);
    }
    for(int i=tid;i<3*256;i+=224) {
        const int part=i>>8,r=i&255,k=part*16+(r>>4),co=r&15;
        s_b2[part][r]=__float2half_rn(k<36 && co<C2?w2[co*36+k]:0.0f);
    }
    if(tid<C1) s_b1f[tid]=b1[tid];
    if(tid<C2) s_b2f[tid]=b2[tid];
    __syncthreads();

    using namespace nvcuda;
    for(int tile=warp;tile<TILES1;tile+=WARPS) {
        const int base_y=(tile/7)*4,base_x=(tile%7)*4;
        for(int i=lane;i<256;i+=32) {
            const int row=i>>4,k=i&15,py=row>>2,px=row&3;
            const int ky=k/3,kx=k%3;
            const int y=base_y+py+ky-1,x=base_x+px+kx-1;
            float value=0.0f;
            if(k<9 && y>=0 && y<28 && x>=0 && x<28)
                value=lut[input[(image*28+y)*28+x]];
            s_a[warp][i]=__float2half_rn(value);
        }
        __syncwarp();
        wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> a;
        wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> b;
        wmma::fragment<wmma::accumulator,16,16,16,float> c;
        wmma::load_matrix_sync(a,s_a[warp],16);
        wmma::load_matrix_sync(b,s_b1,16);
        wmma::fill_fragment(c,0.0f);
        wmma::mma_sync(c,a,b,c);
        wmma::store_matrix_sync(s_c[warp],c,16,wmma::mem_row_major);
        __syncwarp();
        if(lane<16) {
            const int co=lane>>2,point=lane&3,py=point>>1,px=point&1;
            const int row=py*8+px*2;
            const float bias=s_b1f[co];
            const float v0=fmaxf(0.0f,s_c[warp][row*16+co]+bias);
            const float v1=fmaxf(0.0f,s_c[warp][(row+1)*16+co]+bias);
            const float v2=fmaxf(0.0f,s_c[warp][(row+4)*16+co]+bias);
            const float v3=fmaxf(0.0f,s_c[warp][(row+5)*16+co]+bias);
            const int out_y=base_y/2+py+1,out_x=base_x/2+px+1;
            s_p1[co*256+out_y*16+out_x]=fmaxf(fmaxf(v0,v1),fmaxf(v2,v3));
        }
    }
    __syncthreads();
    if(debug_p1 && image==0)
        for(int i=tid;i<C1*16*16;i+=224) debug_p1[i]=s_p1[i];

    for(int tile=warp;tile<TILES2;tile+=WARPS) {
        const int base_y=(tile/4)*4,base_x=(tile%4)*4;
        wmma::fragment<wmma::matrix_a,16,16,16,__half,wmma::row_major> a;
        wmma::fragment<wmma::matrix_b,16,16,16,__half,wmma::row_major> b;
        wmma::fragment<wmma::accumulator,16,16,16,float> c;
        wmma::fill_fragment(c,0.0f);
        #pragma unroll
        for(int part=0;part<3;++part) {
            for(int i=lane;i<256;i+=32) {
                const int row=i>>4,col=i&15,k=part*16+col;
                const int py=row>>2,px=row&3;
                const int y=base_y+py,x=base_x+px;
                float value=0.0f;
                if(k<36 && y<14 && x<14) {
                    const int ic=k/9,r=k%9,ky=r/3,kx=r%3;
                    value=s_p1[ic*256+(y+ky)*16+x+kx];
                }
                s_a[warp][i]=__float2half_rn(value);
            }
            __syncwarp();
            wmma::load_matrix_sync(a,s_a[warp],16);
            wmma::load_matrix_sync(b,s_b2[part],16);
            wmma::mma_sync(c,a,b,c);
            __syncwarp();
        }
        wmma::store_matrix_sync(s_c[warp],c,16,wmma::mem_row_major);
        __syncwarp();
        if(lane<32) {
            const int co=lane>>2,point=lane&3,py=point>>1,px=point&1;
            const int out_y=base_y/2+py,out_x=base_x/2+px;
            if(out_y<7 && out_x<7) {
                const int row=py*8+px*2;
                const float bias=s_b2f[co];
                const float v0=fmaxf(0.0f,s_c[warp][row*16+co]+bias);
                const float v1=fmaxf(0.0f,s_c[warp][(row+1)*16+co]+bias);
                const float v2=fmaxf(0.0f,s_c[warp][(row+4)*16+co]+bias);
                const float v3=fmaxf(0.0f,s_c[warp][(row+5)*16+co]+bias);
                s_p2[co*49+out_y*7+out_x]=fmaxf(fmaxf(v0,v1),fmaxf(v2,v3));
            }
        }
    }
    __syncthreads();
    if(debug_p2 && image==0)
        for(int i=tid;i<FEATURES;i+=224) debug_p2[i]=s_p2[i];

    constexpr int PER_LANE=(FEATURES+31)/32;
    float values[PER_LANE];
    #pragma unroll
    for(int j=0;j<PER_LANE;++j) {
        const int k=lane+j*32;
        values[j]=k<FEATURES?s_p2[k]:0.0f;
    }
    float best_score=0.0f;
    int best=0;
    for(int c=warp;c<10;c+=WARPS) {
        float acc=0.0f;
        #pragma unroll
        for(int j=0;j<PER_LANE;++j) {
            const int k=lane+j*32;
            if(k<FEATURES) acc=fmaf(values[j],wf[c*FEATURES+k],acc);
        }
        #pragma unroll
        for(int delta=16;delta;delta/=2)
            acc+=__shfl_down_sync(0xffffffff,acc,delta);
        if(lane==0) s_scores[c]=acc+fb[c];
    }
    __syncthreads();
    if(tid==0) {
        for(int c=0;c<10;++c) {
            const float score=s_scores[c];
            if(c==0 || score>best_score) { best_score=score;best=c; }
        }
        predictions[image]=best;
    }
}
