// Larger per-image conv1 tiles. Fresh normalization and every CNN operation remain.
#pragma once
#ifndef CONV1_WIDE
#define CONV1_WIDE 0
#endif
template<int TY,int CHANNEL_THREADS>
__global__ void conv1_uint8_wide(const unsigned char* input,const float* weight,
                                const float* bias,float* output,int n) {
    static_assert(C1==4,"Wide conv1 fixed to four channels");
    constexpr int TX=14,IW=30,IH=TY*2+2;
    __shared__ float tile[IW*IH];
    int image=blockIdx.x,tid=threadIdx.x,origin_y=blockIdx.y*TY*2-1;
    if(image>=n) return;
    for(int i=tid;i<IW*IH;i+=blockDim.x) {
        int y=origin_y+i/IW,x=i%IW-1;
        tile[i]=(y>=0 && y<28 && x>=0 && x<28)
            ? __fdiv_rn(float(input[(image*28+y)*28+x]),255.0f) : 0.0f;
    }
    __syncthreads();
    int co=tid/CHANNEL_THREADS,local=tid%CHANNEL_THREADS;
    if(local>=TX*TY || co>=C1) return;
    int px=local%TX,ly=local/TX,py=blockIdx.y*TY+ly;
    float a=bias[co],b=a,c=a,d=a;
    #pragma unroll
    for(int ky=0;ky<3;++ky) {
        #pragma unroll
        for(int kx=0;kx<3;++kx) {
            float w=weight[co*9+ky*3+kx]; int p=(ly*2+ky)*IW+px*2+kx;
            a=fmaf(tile[p],w,a); b=fmaf(tile[p+1],w,b);
            c=fmaf(tile[p+IW],w,c); d=fmaf(tile[p+IW+1],w,d);
        }
    }
    output[((image*C1+co)*14+py)*14+px]=fmaxf(0.0f,fmaxf(fmaxf(a,b),fmaxf(c,d)));
}
