// Experimental Conv1: one thread per pooled point, all four channels per thread.
// Fresh __fdiv_rn normalization and ky -> kx FP32 accumulation order are preserved.
#pragma once

static_assert(C1==4 && C2==8 && HIDDEN==0,"conv1_14x14_r4_vec2 requires the frozen 4/8 CNN");

__global__ void init_u8_normalization_lut(float* lut) {
    const int i=threadIdx.x;
    lut[i]=__fdiv_rn(float(i),255.0f);
}

template<int THREADS,int NORM_MODE>
__global__ void __launch_bounds__(THREADS,4)
conv1_14x14_r4_vec2(const unsigned char* __restrict__ x,
                    const float* __restrict__ w,
                    const float* __restrict__ b,
                    float* __restrict__ out,
                    const float* __restrict__ lut) {
    static_assert(THREADS==224 || THREADS==256,"Supported Conv1 candidate block sizes");
    static_assert(NORM_MODE>=0 && NORM_MODE<=2,"0=division, 1=shared LUT, 2=global LUT");
    constexpr int H=28,Q=14,IH=30,IW=30;
    __shared__ __align__(16) float s_tile[IH*IW];
    __shared__ float s_w[C1][9];
    __shared__ float s_b[C1];
    __shared__ float s_norm[NORM_MODE==1?256:1];
    const int tid=threadIdx.x;
    const int sample=blockIdx.x;
    if constexpr(NORM_MODE==1) {
        for(int index=tid;index<256;index+=THREADS)
            s_norm[index]=__fdiv_rn(float(index),255.0f);
        __syncthreads();
    }
    for(int index=tid;index<C1*9;index+=THREADS)
        s_w[index/9][index%9]=w[index];
    if(tid<C1) s_b[tid]=b[tid];
    for(int index=tid;index<IH*IW;index+=THREADS) {
        const int ix=index%IW,iy=index/IW;
        const int gx=ix-1,gy=iy-1;
        float value=0.0f;
        if(gx>=0 && gx<H && gy>=0 && gy<H) {
            const unsigned char pixel=x[(sample*H+gy)*H+gx];
            if constexpr(NORM_MODE==0) value=__fdiv_rn(float(pixel),255.0f);
            else if constexpr(NORM_MODE==1) value=s_norm[pixel];
            else value=lut[pixel];
        }
        s_tile[index]=value;
    }
    __syncthreads();
    if(tid>=Q*Q) return;
    const int py=tid/Q,px=tid%Q;
    float a[C1],d[C1],e[C1],f[C1];
    #pragma unroll
    for(int co=0;co<C1;++co) {
        a[co]=s_b[co];d[co]=s_b[co];e[co]=s_b[co];f[co]=s_b[co];
    }
    const float* tile=s_tile+(py*2)*IW+px*2;
    float2 s01=*reinterpret_cast<const float2*>(tile);
    float2 s23=*reinterpret_cast<const float2*>(tile+2);
    #pragma unroll
    for(int ky=0;ky<3;++ky) {
        const float* row=tile+(ky+1)*IW;
        float2 t01=*reinterpret_cast<const float2*>(row);
        float2 t23=*reinterpret_cast<const float2*>(row+2);
        const float xv[4]={s01.x,s01.y,s23.x,s23.y};
        const float xe[4]={t01.x,t01.y,t23.x,t23.y};
        #pragma unroll
        for(int kx=0;kx<3;++kx) {
            #pragma unroll
            for(int co=0;co<C1;++co) {
                const float weight=s_w[co][ky*3+kx];
                a[co]=fmaf(xv[kx],weight,a[co]);
                d[co]=fmaf(xv[kx+1],weight,d[co]);
                e[co]=fmaf(xe[kx],weight,e[co]);
                f[co]=fmaf(xe[kx+1],weight,f[co]);
            }
        }
        s01=t01;s23=t23;
    }
    float* dst=out+(sample*C1)*Q*Q+py*Q+px;
    #pragma unroll
    for(int co=0;co<C1;++co)
        dst[co*Q*Q]=fmaxf(0.0f,fmaxf(fmaxf(a[co],d[co]),fmaxf(e[co],f[co])));
}
