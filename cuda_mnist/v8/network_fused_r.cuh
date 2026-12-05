// V8: one block per image, with normalized input and pooled activations in shared memory.
// Conv1/Conv2 accumulation and FC warp reduction preserve the frozen FP32 operation order.
#pragma once

static_assert(C1==4 && C2==8 && HIDDEN==0,"cnn_full_uint8_r requires the frozen 4/8 CNN");

template<int R>
__global__ void __launch_bounds__(224,4)
cnn_full_uint8_r(const unsigned char* __restrict__ input,
                 const float* __restrict__ lut,
                 const float* __restrict__ w1,const float* __restrict__ b1,
                 const float* __restrict__ w2,const float* __restrict__ b2,
                 const float* __restrict__ wf,const float* __restrict__ fb,
                 int* __restrict__ predictions,int n) {
    static_assert(R==2 || R==4,"Conv2 evaluates two or four output channels per thread");
    constexpr int Q1=14,Q2=7,IW1=30,IW2=16,FEATURES=C2*Q2*Q2;
    __shared__ __align__(16) float s_x[IW1*IW1];
    __shared__ __align__(16) float s_p1[C1*IW2*IW2];
    __shared__ float s_p2[FEATURES];
    __shared__ float s_w1[C1*9],s_b1[C1];
    __shared__ float s_w2[C2*C1*9],s_b2[C2];
    __shared__ float s_scores[10];
    const int tid=threadIdx.x,image=blockIdx.x;
    if(image>=n) return;
    for(int index=tid;index<IW1*IW1;index+=224) {
        const int ix=index%IW1,iy=index/IW1;
        const int gx=ix-1,gy=iy-1;
        float value=0.0f;
        if(gx>=0 && gx<28 && gy>=0 && gy<28)
            value=lut[input[(image*28+gy)*28+gx]];
        s_x[index]=value;
    }
    for(int index=tid;index<C1*IW2*IW2;index+=224) s_p1[index]=0.0f;
    for(int index=tid;index<C1*9;index+=224) s_w1[index]=w1[index];
    for(int index=tid;index<C2*C1*9;index+=224) s_w2[index]=w2[index];
    if(tid<C1) s_b1[tid]=b1[tid];
    if(tid<C2) s_b2[tid]=b2[tid];
    __syncthreads();

    if(tid<Q1*Q1) {
        const int py=tid/Q1,px=tid%Q1;
        float a[C1],d[C1],e[C1],f[C1];
        #pragma unroll
        for(int co=0;co<C1;++co) {
            a[co]=s_b1[co];d[co]=s_b1[co];e[co]=s_b1[co];f[co]=s_b1[co];
        }
        const float* tile=s_x+(py*2)*IW1+px*2;
        float2 s01=*reinterpret_cast<const float2*>(tile);
        float2 s23=*reinterpret_cast<const float2*>(tile+2);
        #pragma unroll
        for(int ky=0;ky<3;++ky) {
            const float* row=tile+(ky+1)*IW1;
            float2 t01=*reinterpret_cast<const float2*>(row);
            float2 t23=*reinterpret_cast<const float2*>(row+2);
            const float xv[4]={s01.x,s01.y,s23.x,s23.y};
            const float xe[4]={t01.x,t01.y,t23.x,t23.y};
            #pragma unroll
            for(int kx=0;kx<3;++kx) {
                #pragma unroll
                for(int co=0;co<C1;++co) {
                    const float weight=s_w1[co*9+ky*3+kx];
                    a[co]=fmaf(xv[kx],weight,a[co]);
                    d[co]=fmaf(xv[kx+1],weight,d[co]);
                    e[co]=fmaf(xe[kx],weight,e[co]);
                    f[co]=fmaf(xe[kx+1],weight,f[co]);
                }
            }
            s01=t01;s23=t23;
        }
        #pragma unroll
        for(int co=0;co<C1;++co)
            s_p1[co*IW2*IW2+(py+1)*IW2+px+1]=
                fmaxf(0.0f,fmaxf(fmaxf(a[co],d[co]),fmaxf(e[co],f[co])));
    }
    __syncthreads();

    if(tid<Q2*Q2*(C2/R)) {
        const int group=tid/(Q2*Q2),point=tid%(Q2*Q2);
        const int py=point/Q2,px=point%Q2,co0=group*R;
        float a[R],d[R],e[R],f[R];
        #pragma unroll
        for(int r=0;r<R;++r) {
            a[r]=s_b2[co0+r];d[r]=s_b2[co0+r];
            e[r]=s_b2[co0+r];f[r]=s_b2[co0+r];
        }
        const float* tile=s_p1+(py*2)*IW2+px*2;
        for(int ic=0;ic<C1;++ic) {
            const float* t=tile+ic*IW2*IW2;
            float2 s01=*reinterpret_cast<const float2*>(t);
            float2 s23=*reinterpret_cast<const float2*>(t+2);
            #pragma unroll
            for(int ky=0;ky<3;++ky) {
                const float* row=t+(ky+1)*IW2;
                float2 t01=*reinterpret_cast<const float2*>(row);
                float2 t23=*reinterpret_cast<const float2*>(row+2);
                const float xv[4]={s01.x,s01.y,s23.x,s23.y};
                const float xe[4]={t01.x,t01.y,t23.x,t23.y};
                #pragma unroll
                for(int kx=0;kx<3;++kx) {
                    #pragma unroll
                    for(int r=0;r<R;++r) {
                        const float weight=s_w2[(co0+r)*C1*9+ic*9+ky*3+kx];
                        a[r]=fmaf(xv[kx],weight,a[r]);
                        d[r]=fmaf(xv[kx+1],weight,d[r]);
                        e[r]=fmaf(xe[kx],weight,e[r]);
                        f[r]=fmaf(xe[kx+1],weight,f[r]);
                    }
                }
                s01=t01;s23=t23;
            }
        }
        #pragma unroll
        for(int r=0;r<R;++r)
            s_p2[(co0+r)*Q2*Q2+point]=
                fmaxf(0.0f,fmaxf(fmaxf(a[r],d[r]),fmaxf(e[r],f[r])));
    }
    __syncthreads();

    constexpr int PER_LANE=(FEATURES+31)/32,WARPS=7;
    const int lane=tid%32,warp=tid/32;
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
