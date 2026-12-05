// V5 experiment: preserve conv1 and fuse conv2/ReLU/max-pool/FC/argmax.
// One block consumes exactly one image; no cross-request state or outputs reused.
#pragma once
#ifndef FUSE_CONV2_FC
#define FUSE_CONV2_FC 0
#endif
#ifndef CONV2_FC_THREADS
#define CONV2_FC_THREADS 128
#endif
extern "C" __global__ void conv2_classifier_fused(
    const float* input,const float* w,const float* bias,
    const float* fw,const float* fb,int* prediction,int n) {
    static_assert(C1==4 && C2==8 && HIDDEN==0,"V5 experiment is fixed 4/8/FC10");
    __shared__ float padded[C1*16*16];
    __shared__ float features[C2*49];
    __shared__ float scores[10];
    const int sample=blockIdx.x,tid=threadIdx.x;
    if(sample>=n) return; // uniform before all barriers
    for(int i=tid;i<C1*256;i+=blockDim.x) {
        int ch=i/256,y=(i/16)%16-1,x=i%16-1;
        padded[i]=(y>=0 && y<14 && x>=0 && x<14)
            ? input[((sample*C1+ch)*14+y)*14+x] : 0.0f;
    }
    __syncthreads();
    for(int q=tid;q<C2*49;q+=blockDim.x) {
        const int co=q/49,py=(q/7)%7,px=q%7;
        float a=bias[co],b=a,c=a,d=a;
        #pragma unroll
        for(int ci=0;ci<C1;++ci) {
            #pragma unroll
            for(int ky=0;ky<3;++ky) {
                #pragma unroll
                for(int kx=0;kx<3;++kx) {
                    float weight=w[(co*C1+ci)*9+ky*3+kx];
                    int pos=ci*256+(py*2+ky)*16+px*2+kx;
                    a=fmaf(padded[pos],weight,a);
                    b=fmaf(padded[pos+1],weight,b);
                    c=fmaf(padded[pos+16],weight,c);
                    d=fmaf(padded[pos+17],weight,d);
                }
            }
        }
        features[q]=fmaxf(0.0f,fmaxf(fmaxf(a,b),fmaxf(c,d)));
    }
    __syncthreads();
    const int lane=tid%32,warp=tid/32;
    for(int co=warp;co<10;co+=blockDim.x/32) {
        float acc=0.0f;
        for(int k=lane;k<C2*49;k+=32) acc=fmaf(features[k],fw[co*C2*49+k],acc);
        #pragma unroll
        for(int delta=16;delta;delta/=2) acc+=__shfl_down_sync(0xffffffff,acc,delta);
        if(lane==0) scores[co]=acc+fb[co];
    }
    __syncthreads();
    if(tid==0) {
        int best=0;
        for(int c=1;c<10;++c) if(scores[c]>scores[best]) best=c;
        prediction[sample]=best;
    }
}
