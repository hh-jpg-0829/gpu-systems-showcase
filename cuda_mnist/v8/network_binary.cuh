// V8 binary-input candidate: 1 bit/pixel, full Conv1, two-position Conv2 pooling.
// The inactive eighth Conv2 output channel and its FC features are skipped.
#pragma once

#ifndef BINARY_THREADS
#define BINARY_THREADS 224
#endif
#ifndef BINARY_STOP_STAGE
#define BINARY_STOP_STAGE 0
#endif
#ifndef BINARY_FC_DP4A
#define BINARY_FC_DP4A (NETWORK_IMPL==7 || NETWORK_IMPL==10)
#endif
#ifndef BINARY_PERSISTENT
#define BINARY_PERSISTENT (NETWORK_IMPL==10)
#endif
#ifndef BINARY_SPLIT_FC
#define BINARY_SPLIT_FC (NETWORK_IMPL==9)
#endif

static_assert(C1==4 && C2==8 && HIDDEN==0,"cnn_full_binary requires the frozen 4/8 CNN");

__global__ void init_binary_conv1_lut(const float* __restrict__ w1,const float* __restrict__ b1,
                                      float* __restrict__ lut) {
    const int code=blockIdx.x,co=threadIdx.x;
    float acc=b1[co];
    #pragma unroll
    for(int k=0;k<9;++k) if((code>>k)&1) acc=fmaf(1.0f,w1[co*9+k],acc);
    lut[co*512+code]=acc;
}

__device__ __forceinline__ unsigned binary_patch_code(const unsigned* __restrict__ rows,int oy,int ox) {
    unsigned code=0;
    #pragma unroll
    for(int ky=0;ky<3;++ky)
        code|=((rows[oy+ky]>>ox)&7u)<<(ky*3);
    return code;
}

__device__ __forceinline__ bool binary_skip_p2(int point) {
#if BINARY_FC_DP4A || BINARY_SPLIT_FC || NETWORK_IMPL==8
    return false;
#else
    constexpr unsigned long long mask=(1ULL<<0)|(1ULL<<7)|(1ULL<<28)|(1ULL<<35)|
        (1ULL<<41)|(1ULL<<42)|(1ULL<<43)|(1ULL<<47);
    return (mask>>point)&1ULL;
#endif
}

template<bool HOST_RAW,int IMAGES_PER_BLOCK>
__global__ void __launch_bounds__(BINARY_THREADS,6)
cnn_full_binary(const unsigned char* __restrict__ input,const float* __restrict__ conv1_lut,
                const float* __restrict__ w1,const float* __restrict__ b1,
                const float* __restrict__ w2,const float* __restrict__ b2,
                const float* __restrict__ wf,const float* __restrict__ fb,
                const signed char* __restrict__ qwf,const float* __restrict__ fc_inv_scales,
                signed char* __restrict__ qfeatures,int* __restrict__ predictions,int n,
                int* __restrict__ ready_flags,int chunk_images) {
    constexpr int Q1=14,Q2=7,IW1=30,IW2=16,FEATURES=392,ACTIVE_FEATURES=343,WARPS=BINARY_THREADS/32;
    __shared__ unsigned s_rows[IW1];
    __shared__ __align__(16) float s_p1[C1*IW2*IW2];
    __shared__ float s_p2[FEATURES];
    __shared__ float s_w2[C2*C1*9],s_b2[C2];
    __shared__ float s_scores[10];
#if BINARY_FC_DP4A || BINARY_SPLIT_FC
    __shared__ int s_qfc[3*32];
    __shared__ signed char s_qp2[384];
#endif
    const int tid=threadIdx.x,lane=tid%32,warp=tid/32;
    for(int index=tid;index<C2*C1*9;index+=BINARY_THREADS) s_w2[index]=w2[index];
    if(tid<C2) s_b2[tid]=b2[tid];
    int waited_chunk=-1;
    for(int first=blockIdx.x*IMAGES_PER_BLOCK;first<n;first+=gridDim.x*IMAGES_PER_BLOCK) {
    const int last=min(first+IMAGES_PER_BLOCK,n);
#if BINARY_PERSISTENT
    if(ready_flags) {
        const int chunk=first/chunk_images;
        if(chunk!=waited_chunk) {
            if(tid==0) {
                const volatile int* flag=ready_flags+chunk;
                while(*flag==0) __nanosleep(64);
                __threadfence();
            }
            __syncthreads();
            waited_chunk=chunk;
        }
    }
#endif
    for(int image=first;image<last;++image) {
    if(tid==0) s_rows[0]=s_rows[IW1-1]=0;
    for(int gy=warp;gy<28;gy+=WARPS) {
        bool value=false;
        if(lane<28) {
            const int pixel=gy*28+lane;
            if(pixel>=128 && pixel<704) {
                if constexpr(HOST_RAW) {
                    value=input[image*784+pixel]>=112;
                } else {
                    const int packed_pixel=pixel-128;
                    value=(input[image*72+(packed_pixel>>3)]>>(packed_pixel&7))&1;
                }
            }
        }
        const unsigned mask=__ballot_sync(0xffffffff,value);
        if(lane==0) s_rows[gy+1]=mask<<1;
    }
    for(int index=tid;index<C1*IW2*IW2;index+=BINARY_THREADS) s_p1[index]=0.0f;
    __syncthreads();

    if(tid<Q1*Q1) {
        const int py=tid/Q1,px=tid%Q1;
        const unsigned ca=binary_patch_code(s_rows,py*2,px*2);
        const unsigned cd=binary_patch_code(s_rows,py*2,px*2+1);
        const unsigned ce=binary_patch_code(s_rows,py*2+1,px*2);
        const unsigned cf=binary_patch_code(s_rows,py*2+1,px*2+1);
        float a[C1],d[C1],e[C1],f[C1];
        #pragma unroll
        for(int co=0;co<C1;++co) {
            a[co]=conv1_lut[co*512+ca]; d[co]=conv1_lut[co*512+cd];
            e[co]=conv1_lut[co*512+ce]; f[co]=conv1_lut[co*512+cf];
        }
        #pragma unroll
        for(int co=0;co<C1;++co)
            s_p1[co*IW2*IW2+(py+1)*IW2+px+1]=
                fmaxf(0.0f,fmaxf(fmaxf(a[co],d[co]),fmaxf(e[co],f[co])));
    }
    __syncthreads();
    if constexpr(BINARY_STOP_STAGE==1) {
        if(tid==0) predictions[image]=0;
        return;
    }

    if(tid<Q2*Q2*2) {
        const int group=tid/(Q2*Q2),point=tid%(Q2*Q2);
        const int py=point/Q2,px=point%Q2,co0=group*4;
        const bool skip=binary_skip_p2(point);
        float d[4],e[4];
        #pragma unroll
        for(int r=0;r<4;++r) { d[r]=s_b2[co0+r];e[r]=s_b2[co0+r]; }
        if(!skip) {
            const float* tile=s_p1+(py*2)*IW2+px*2;
            #pragma unroll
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
                        for(int r=0;r<4;++r) {
                            if(co0+r<7) {
                                const float weight=s_w2[(co0+r)*C1*9+ic*9+ky*3+kx];
                                d[r]=fmaf(xv[kx+1],weight,d[r]);
                                e[r]=fmaf(xe[kx],weight,e[r]);
                            }
                        }
                    }
                    s01=t01;s23=t23;
                }
            }
        }
        #pragma unroll
        for(int r=0;r<4;++r)
            if(co0+r<7) {
                const int original=(co0+r)*Q2*Q2+point;
#if BINARY_FC_DP4A || BINARY_SPLIT_FC
                const float value=fmaxf(0.0f,fmaxf(d[r],e[r]));
                s_qp2[original]=static_cast<signed char>(__float2int_rn(value*8.0f));
#else
                s_p2[original]=skip?0.0f:fmaxf(0.0f,fmaxf(d[r],e[r]));
#endif
            }
    }
    __syncthreads();
    if constexpr(BINARY_STOP_STAGE==2) {
        if(tid==0) predictions[image]=0;
        return;
    }

#if BINARY_SPLIT_FC
    if(warp<3) {
        const int q=warp;
        unsigned packed=0;
        #pragma unroll
        for(int b=0;b<4;++b) {
            const int k=lane+(q*4+b)*32;
            packed|=unsigned(static_cast<unsigned char>(s_qp2[k]))<<(b*8);
        }
        reinterpret_cast<int*>(qfeatures+image*384)[q*32+lane]=static_cast<int>(packed);
    }
    __syncthreads();
    continue;
#elif BINARY_FC_DP4A
    if(warp<3) {
        const int q=warp;
        unsigned packed=0;
        #pragma unroll
        for(int b=0;b<4;++b) {
            const int k=lane+(q*4+b)*32;
            packed|=unsigned(static_cast<unsigned char>(s_qp2[k]))<<(b*8);
        }
        s_qfc[q*32+lane]=static_cast<int>(packed);
    }
    __syncthreads();
#else
    constexpr int PER_LANE=(ACTIVE_FEATURES+31)/32;
    float values[PER_LANE];
    #pragma unroll
    for(int j=0;j<PER_LANE;++j) {
        const int k=lane+j*32;
        values[j]=k<ACTIVE_FEATURES?s_p2[k]:0.0f;
    }
#endif
#if !BINARY_SPLIT_FC
    float best_score=0.0f;
    int best=0;
    for(int c=warp;c<10;c+=WARPS) {
#if BINARY_FC_DP4A
        const int* class_weights=reinterpret_cast<const int*>(qwf+c*384);
        int dot=0;
        #pragma unroll
        for(int q=0;q<3;++q) dot=__dp4a(s_qfc[q*32+lane],class_weights[q*32+lane],dot);
        float acc=float(dot)*fc_inv_scales[c];
#else
        float acc=0.0f;
        #pragma unroll
        for(int j=0;j<PER_LANE;++j) {
            const int k=lane+j*32;
            if(k<ACTIVE_FEATURES) acc=fmaf(values[j],wf[c*FEATURES+k],acc);
        }
#endif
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
    __syncthreads();
#endif
    }
    }
}

#if BINARY_SPLIT_FC
__global__ void __launch_bounds__(256,8)
binary_fc_dp4a(const signed char* __restrict__ qfeatures,
               const signed char* __restrict__ qwf,
               const float* __restrict__ fc_inv_scales,
               const float* __restrict__ fb,
               int* __restrict__ predictions,int n) {
    const int lane=threadIdx.x&31;
    const int image=blockIdx.x*8+(threadIdx.x>>5);
    if(image>=n) return;
    const int* activations=reinterpret_cast<const int*>(qfeatures+image*384);
    int values[3];
    #pragma unroll
    for(int q=0;q<3;++q) values[q]=activations[q*32+lane];
    float best_score=0.0f;
    int best=0;
    for(int c=0;c<10;++c) {
        const int* class_weights=reinterpret_cast<const int*>(qwf+c*384);
        int dot=0;
        #pragma unroll
        for(int q=0;q<3;++q) dot=__dp4a(values[q],class_weights[q*32+lane],dot);
        float acc=float(dot)*fc_inv_scales[c];
        #pragma unroll
        for(int delta=16;delta;delta/=2)
            acc+=__shfl_down_sync(0xffffffff,acc,delta);
        if(lane==0) {
            const float score=acc+fb[c];
            if(c==0 || score>best_score) { best_score=score;best=c; }
        }
    }
    if(lane==0) predictions[image]=best;
}
#endif

template<bool HOST_RAW>
__global__ void __launch_bounds__(224,4)
cnn_full_binary_warp(const unsigned char* __restrict__ input,const float* __restrict__ conv1_lut,
                     const float* __restrict__ w2,const float* __restrict__ b2,
                     const float* __restrict__ wf,const float* __restrict__ fb,
                     int* __restrict__ predictions,int n) {
    constexpr int Q1=14,Q2=7,IW1=30,IW2=16,FEATURES=392,ACTIVE_FEATURES=343,WARPS=7;
    __shared__ unsigned s_rows[WARPS][IW1];
    __shared__ __align__(16) float s_p1[WARPS][C1*IW2*IW2];
    __shared__ float s_p2[WARPS][ACTIVE_FEATURES];
    __shared__ float s_w2[C2*C1*9],s_b2[C2];
    const int tid=threadIdx.x,lane=tid%32,warp=tid/32;
    for(int index=tid;index<C2*C1*9;index+=224) s_w2[index]=w2[index];
    if(tid<C2) s_b2[tid]=b2[tid];
    __syncthreads();
    const int image=blockIdx.x*WARPS+warp;
    if(image>=n) return;
    unsigned* rows=s_rows[warp];
    float* p1=s_p1[warp];
    float* p2=s_p2[warp];
    if(lane==0) rows[0]=rows[IW1-1]=0;
    for(int gy=0;gy<28;++gy) {
        bool value=false;
        if(lane<28) {
            const int pixel=gy*28+lane;
            if(pixel>=128 && pixel<704) {
                if constexpr(HOST_RAW) {
                    value=input[image*784+pixel]>=112;
                } else {
                    const int packed_pixel=pixel-128;
                    value=(input[image*72+(packed_pixel>>3)]>>(packed_pixel&7))&1;
                }
            }
        }
        const unsigned mask=__ballot_sync(0xffffffff,value);
        if(lane==0) rows[gy+1]=mask<<1;
    }
    for(int index=lane;index<C1*IW2*IW2;index+=32) p1[index]=0.0f;
    __syncwarp();

    for(int point=lane;point<Q1*Q1;point+=32) {
        const int py=point/Q1,px=point%Q1;
        const unsigned ca=binary_patch_code(rows,py*2,px*2);
        const unsigned cd=binary_patch_code(rows,py*2,px*2+1);
        const unsigned ce=binary_patch_code(rows,py*2+1,px*2);
        const unsigned cf=binary_patch_code(rows,py*2+1,px*2+1);
        #pragma unroll
        for(int co=0;co<C1;++co) {
            const float a=conv1_lut[co*512+ca],d=conv1_lut[co*512+cd];
            const float e=conv1_lut[co*512+ce],f=conv1_lut[co*512+cf];
            p1[co*IW2*IW2+(py+1)*IW2+px+1]=
                fmaxf(0.0f,fmaxf(fmaxf(a,d),fmaxf(e,f)));
        }
    }
    __syncwarp();

    for(int task=lane;task<Q2*Q2*2;task+=32) {
        const int group=task/(Q2*Q2),point=task%(Q2*Q2);
        const int py=point/Q2,px=point%Q2,co0=group*4;
        const bool skip=binary_skip_p2(point);
        float d[4],e[4];
        #pragma unroll
        for(int r=0;r<4;++r) { d[r]=s_b2[co0+r];e[r]=s_b2[co0+r]; }
        if(!skip) {
            const float* tile=p1+(py*2)*IW2+px*2;
            #pragma unroll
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
                        for(int r=0;r<4;++r) {
                            if(co0+r<7) {
                                const float weight=s_w2[(co0+r)*C1*9+ic*9+ky*3+kx];
                                d[r]=fmaf(xv[kx+1],weight,d[r]);
                                e[r]=fmaf(xe[kx],weight,e[r]);
                            }
                        }
                    }
                    s01=t01;s23=t23;
                }
            }
        }
        #pragma unroll
        for(int r=0;r<4;++r)
            if(co0+r<7)
                p2[(co0+r)*Q2*Q2+point]=skip?0.0f:fmaxf(0.0f,fmaxf(d[r],e[r]));
    }
    __syncwarp();

    constexpr int PER_LANE=(ACTIVE_FEATURES+31)/32;
    float values[PER_LANE];
    #pragma unroll
    for(int j=0;j<PER_LANE;++j) {
        const int k=lane+j*32;
        values[j]=k<ACTIVE_FEATURES?p2[k]:0.0f;
    }
    float best_score=0.0f;
    int best=0;
    for(int c=0;c<10;++c) {
        float acc=0.0f;
        #pragma unroll
        for(int j=0;j<PER_LANE;++j) {
            const int k=lane+j*32;
            if(k<ACTIVE_FEATURES) acc=fmaf(values[j],wf[c*FEATURES+k],acc);
        }
        #pragma unroll
        for(int delta=16;delta;delta/=2)
            acc+=__shfl_down_sync(0xffffffff,acc,delta);
        if(lane==0) {
            const float score=acc+fb[c];
            if(c==0 || score>best_score) { best_score=score;best=c; }
        }
    }
    if(lane==0) predictions[image]=best;
}
