// Experimental Conv2: five images per block, all eight channels per thread.
// FP32 accumulation order remains ic -> ky -> kx for every output.
#pragma once

static_assert(C1==4 && C2==8 && HIDDEN==0,"conv2_7x7_r8_vec2 requires the frozen 4/8 CNN");

__global__ void __launch_bounds__(256,4)
conv2_7x7_r8_vec2(const float* __restrict__ x,
                  const float* __restrict__ w,
                  const float* __restrict__ b,
                  float* __restrict__ out,int n) {
    constexpr int B=5,H=14,Q=7,IH=16,IW=24;
    __shared__ __align__(16) float s_tile[B][C1][IH*IW];
    __shared__ float s_w[C2][C1][9];
    __shared__ float s_b[C2];
    const int tid=threadIdx.x;
    for(int index=tid;index<C2*C1*9;index+=256) {
        const int co=index/(C1*9),rem=index%(C1*9);
        s_w[co][rem/9][rem%9]=w[index];
    }
    if(tid<C2) s_b[tid]=b[tid];
    const int bi=tid/(Q*Q),rem=tid%(Q*Q);
    const int py=rem/Q,px=rem%Q;
    const int base_sample=blockIdx.x*B;
    for(int idx=tid;idx<B*C1*IH*IW;idx+=256) {
        const int ix=idx%IW;
        const int iy=(idx/IW)%IH;
        const int ic=(idx/(IW*IH))%C1;
        const int sample=base_sample+idx/(C1*IW*IH);
        float value=0.0f;
        const int gx=ix-1,gy=iy-1;
        if(sample<n && gx>=0 && gx<H && gy>=0 && gy<H)
            value=x[((sample*C1+ic)*H+gy)*H+gx];
        s_tile[idx/(C1*IW*IH)][ic][iy*IW+ix]=value;
    }
    __syncthreads();
    const int sample=base_sample+bi;
    if(sample>=n || bi>=B) return;
    float a[C2],d[C2],e[C2],f[C2];
    #pragma unroll
    for(int co=0;co<C2;++co) {
        a[co]=s_b[co];d[co]=s_b[co];e[co]=s_b[co];f[co]=s_b[co];
    }
    const float* tile=s_tile[bi][0]+(py*2)*IW+px*2;
    for(int ic=0;ic<C1;++ic) {
        const float* t=tile+ic*IH*IW;
        float2 s01=*reinterpret_cast<const float2*>(t);
        float2 s23=*reinterpret_cast<const float2*>(t+2);
        #pragma unroll
        for(int ky=0;ky<3;++ky) {
            const float* row=t+(ky+1)*IW;
            float2 t01=*reinterpret_cast<const float2*>(row);
            float2 t23=*reinterpret_cast<const float2*>(row+2);
            float xv[4]={s01.x,s01.y,s23.x,s23.y};
            float xe[4]={t01.x,t01.y,t23.x,t23.y};
            #pragma unroll
            for(int kx=0;kx<3;++kx) {
                #pragma unroll
                for(int co=0;co<C2;++co) {
                    const float weight=s_w[co][ic][ky*3+kx];
                    a[co]=fmaf(xv[kx],weight,a[co]);
                    d[co]=fmaf(xv[kx+1],weight,d[co]);
                    e[co]=fmaf(xe[kx],weight,e[co]);
                    f[co]=fmaf(xe[kx+1],weight,f[co]);
                }
            }
            s01=t01;s23=t23;
        }
    }
    float* dst=out+(sample*C2)*Q*Q+py*Q+px;
    #pragma unroll
    for(int co=0;co<C2;++co)
        dst[co*Q*Q]=fmaxf(0.0f,fmaxf(fmaxf(a[co],d[co]),fmaxf(e[co],f[co])));
}
