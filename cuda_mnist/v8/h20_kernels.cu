// Experimental FP32 conv2 kernels. The frozen kernels.cu stays unchanged.
// C1/C2/HIDDEN are supplied by the same host compiler options as the baseline.
#ifndef C1
#define C1 8
#define C2 16
#define HIDDEN 0
#endif

// Keep the baseline 8x4 pooled-output tile, but let each spatial lane compute
// R output channels. Each shared-memory input load then feeds R sets of FMAs.
// A block's four warps cover 4*R output channels; all warps load the input tile.
template<int R>
__device__ __forceinline__ void conv2_multi(const float* x, const float* w,
                                          const float* b, float* out, int n,
                                          float* tile) {
    const int H=14, Q=7, TX=8, TY=4, IW=18, IH=10;
    const int CHANNELS_PER_BLOCK=4*R;
    const int CHANNEL_GROUPS=(C2+CHANNELS_PER_BLOCK-1)/CHANNELS_PER_BLOCK;
    int sample=blockIdx.z/CHANNEL_GROUPS;
    // This condition is uniform across the whole block, before the barrier.
    if (sample>=n) return;
    int group=blockIdx.z%CHANNEL_GROUPS;
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int first_co=group*CHANNELS_PER_BLOCK+warp*R;
    int origin_x=blockIdx.x*TX*2-1, origin_y=blockIdx.y*TY*2-1;
    for (int i=threadIdx.x; i<C1*IW*IH; i+=blockDim.x) {
        int ic=i/(IW*IH), iy=origin_y+(i/IW)%IH, ix=origin_x+i%IW;
        tile[i]=(iy>=0 && iy<H && ix>=0 && ix<H)
            ? x[((sample*C1+ic)*H+iy)*H+ix] : 0.0f;
    }
    __syncthreads();

    int lx=lane%TX, ly=lane/TX;
    int px=blockIdx.x*TX+lx, py=blockIdx.y*TY+ly;
    // Even warps without a valid output channel participated in tile loading.
    if (first_co>=C2 || px>=Q || py>=Q) return;
    float a[R], d[R], e[R], f[R];
    #pragma unroll
    for (int r=0; r<R; ++r) {
        float bias=(first_co+r<C2) ? b[first_co+r] : 0.0f;
        a[r]=bias; d[r]=bias; e[r]=bias; f[r]=bias;
    }
    // Each output retains the baseline ic -> ky -> kx accumulation order.
    for (int ic=0; ic<C1; ++ic) {
        #pragma unroll
        for (int ky=0; ky<3; ++ky) {
            #pragma unroll
            for (int kx=0; kx<3; ++kx) {
                int p=ic*IW*IH+(ly*2+ky)*IW+lx*2+kx;
                float xa=tile[p], xd=tile[p+1];
                float xe=tile[p+IW], xf=tile[p+IW+1];
                #pragma unroll
                for (int r=0; r<R; ++r) {
                    int co=first_co+r;
                    if (co<C2) {
                        float v=w[(co*C1+ic)*9+ky*3+kx];
                        a[r]=fmaf(xa,v,a[r]); d[r]=fmaf(xd,v,d[r]);
                        e[r]=fmaf(xe,v,e[r]); f[r]=fmaf(xf,v,f[r]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r=0; r<R; ++r) {
        int co=first_co+r;
        if (co<C2)
            out[((sample*C2+co)*Q+py)*Q+px]=
                fmaxf(0.0f,fmaxf(fmaxf(a[r],d[r]),fmaxf(e[r],f[r])));
    }
}

extern "C" __global__ void conv2_multi2(const float* x, const float* w,
                                      const float* b, float* y, int n) {
    extern __shared__ float tile[];
    conv2_multi<2>(x,w,b,y,n,tile);
}

extern "C" __global__ void conv2_multi4(const float* x, const float* w,
                                      const float* b, float* y, int n) {
    extern __shared__ float tile[];
    conv2_multi<4>(x,w,b,y,n,tile);
}
