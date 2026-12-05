// One block owns one image. All layers remain actual conv/ReLU/max-pool/FC.
// Each convolution and FC retain the preserved FP32 accumulation order.
extern "C" __global__ void cnn_full_uint8(const unsigned char* input,const float* w1,const float* b1,
    const float* w2,const float* b2,const float* wf,const float* bf,int* predictions,int n) {
    const int image=blockIdx.x;
    if(image>=n) return;
    __shared__ float x[784],p1[C1*196],p2[C2*49],scores[10];
    for(int i=threadIdx.x;i<784;i+=blockDim.x)
        x[i]=__fdiv_rn(float(input[image*784+i]),255.0f);
    __syncthreads();
    for(int index=threadIdx.x;index<C1*196;index+=blockDim.x) {
        int co=index/196,py=(index/14)%14,px=index%14;
        float a=b1[co],d=b1[co],e=b1[co],f=b1[co];
        #pragma unroll
        for(int ky=0;ky<3;++ky) {
            #pragma unroll
            for(int kx=0;kx<3;++kx) {
                int iy=py*2+ky-1,ix=px*2+kx-1;
                float xa=(iy>=0 && iy<28 && ix>=0 && ix<28)?x[iy*28+ix]:0.0f;
                float xd=(iy>=0 && iy<28 && ix+1>=0 && ix+1<28)?x[iy*28+ix+1]:0.0f;
                float xe=(iy+1>=0 && iy+1<28 && ix>=0 && ix<28)?x[(iy+1)*28+ix]:0.0f;
                float xf=(iy+1>=0 && iy+1<28 && ix+1>=0 && ix+1<28)?x[(iy+1)*28+ix+1]:0.0f;
                float v=w1[co*9+ky*3+kx];
                a=fmaf(xa,v,a);d=fmaf(xd,v,d);e=fmaf(xe,v,e);f=fmaf(xf,v,f);
            }
        }
        p1[index]=fmaxf(0.0f,fmaxf(fmaxf(a,d),fmaxf(e,f)));
    }
    __syncthreads();
    for(int index=threadIdx.x;index<C2*49;index+=blockDim.x) {
        int co=index/49,py=(index/7)%7,px=index%7;
        float a=b2[co],d=b2[co],e=b2[co],f=b2[co];
        for(int ic=0;ic<C1;++ic) {
            #pragma unroll
            for(int ky=0;ky<3;++ky) {
                #pragma unroll
                for(int kx=0;kx<3;++kx) {
                    int iy=py*2+ky-1,ix=px*2+kx-1;
                    float xa=(iy>=0 && iy<14 && ix>=0 && ix<14)?p1[(ic*14+iy)*14+ix]:0.0f;
                    float xd=(iy>=0 && iy<14 && ix+1>=0 && ix+1<14)?p1[(ic*14+iy)*14+ix+1]:0.0f;
                    float xe=(iy+1>=0 && iy+1<14 && ix>=0 && ix<14)?p1[(ic*14+iy+1)*14+ix]:0.0f;
                    float xf=(iy+1>=0 && iy+1<14 && ix+1>=0 && ix+1<14)?p1[(ic*14+iy+1)*14+ix+1]:0.0f;
                    float v=w2[(co*C1+ic)*9+ky*3+kx];
                    a=fmaf(xa,v,a);d=fmaf(xd,v,d);e=fmaf(xe,v,e);f=fmaf(xf,v,f);
                }
            }
        }
        p2[index]=fmaxf(0.0f,fmaxf(fmaxf(a,d),fmaxf(e,f)));
    }
    __syncthreads();
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    for(int co=warp;co<10;co+=blockDim.x/32) {
        float partial=0.0f;
        for(int i=lane;i<C2*49;i+=32) partial=fmaf(p2[i],wf[co*C2*49+i],partial);
        #pragma unroll
        for(int delta=16;delta>0;delta>>=1) partial+=__shfl_down_sync(0xffffffff,partial,delta);
        if(lane==0) scores[co]=partial+bf[co];
    }
    __syncthreads();
    if(threadIdx.x==0) {
        int best=0;for(int co=1;co<10;++co) if(scores[co]>scores[best]) best=co;
        predictions[image]=best;
    }
}
