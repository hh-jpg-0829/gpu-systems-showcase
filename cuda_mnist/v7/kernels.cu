// Hand-written CUDA operators. C1/C2/HIDDEN are supplied by the host compiler.
#ifndef C1
#define C1 8
#define C2 16
#define HIDDEN 0
#endif

extern "C" __global__ void conv_naive(const float* x, const float* w, const float* b,
                                    float* y, int n, int ci, int co, int h) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n * co * h * h) return;
    int ox = t % h, oy = (t / h) % h, c = (t / (h*h)) % co, sample = t / (co*h*h);
    float acc = b[c];
    for (int ic = 0; ic < ci; ++ic) {
        #pragma unroll
        for (int ky = 0; ky < 3; ++ky) {
            #pragma unroll
            for (int kx = 0; kx < 3; ++kx) {
                int iy = oy + ky - 1, ix = ox + kx - 1;
                if (iy >= 0 && iy < h && ix >= 0 && ix < h)
                    acc = fmaf(x[((sample*ci+ic)*h+iy)*h+ix], w[(c*ci+ic)*9+ky*3+kx], acc);
            }
        }
    }
    y[t] = acc;
}

extern "C" __global__ void relu(float* x, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) x[i] = fmaxf(x[i], 0.0f);
}

extern "C" __global__ void max_pool(const float* x, float* y, int n, int c, int h) {
    int q = h/2, t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n*c*q*q) return;
    int px = t % q, py = (t/q) % q, ch = (t/(q*q)) % c, sample = t/(c*q*q);
    int p = ((sample*c+ch)*h+py*2)*h+px*2;
    y[t] = fmaxf(fmaxf(x[p], x[p+1]), fmaxf(x[p+h], x[p+h+1]));
}

extern "C" __global__ void dense_naive(const float* x, const float* w, const float* b,
                                     float* y, int n, int ci, int co, int activate) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n*co) return;
    int sample = t/co, c = t % co;
    // Shorter partial sums limit rounding drift for long feature vectors.
    float a0=0.0f, a1=0.0f, a2=0.0f, a3=0.0f;
    for (int k=0; k<ci; k+=4) {
        a0=fmaf(x[sample*ci+k],w[c*ci+k],a0);
        if(k+1<ci) a1=fmaf(x[sample*ci+k+1],w[c*ci+k+1],a1);
        if(k+2<ci) a2=fmaf(x[sample*ci+k+2],w[c*ci+k+2],a2);
        if(k+3<ci) a3=fmaf(x[sample*ci+k+3],w[c*ci+k+3],a3);
    }
    float acc=(a0+a1)+(a2+a3)+b[c];
    y[t] = activate ? fmaxf(acc, 0.0f) : acc;
}

extern "C" __global__ void classify(const float* x, int* pred, int n) {
    int sample = blockIdx.x * blockDim.x + threadIdx.x;
    if (sample >= n) return;
    int best = 0;
    for (int c=1; c<10; ++c) if (x[sample*10+c] > x[sample*10+best]) best=c;
    pred[sample] = best;
}

template<int CI, int CO, int H>
__device__ void fused_direct(const float* x, const float* w, const float* b, float* out, int n) {
    const int Q = H/2;
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n*CO*Q*Q) return;
    int px = t%Q, py = (t/Q)%Q, c = (t/(Q*Q))%CO, sample = t/(CO*Q*Q);
    float best = 0.0f;
    #pragma unroll
    for (int dy=0; dy<2; ++dy) {
        #pragma unroll
        for (int dx=0; dx<2; ++dx) {
            float acc = b[c];
            for (int ic=0; ic<CI; ++ic) {
                #pragma unroll
                for (int ky=0; ky<3; ++ky) {
                    #pragma unroll
                    for (int kx=0; kx<3; ++kx) {
                        int iy = py*2+dy+ky-1, ix=px*2+dx+kx-1;
                        if (iy>=0 && iy<H && ix>=0 && ix<H)
                            acc=fmaf(x[((sample*CI+ic)*H+iy)*H+ix],w[(c*CI+ic)*9+ky*3+kx],acc);
                    }
                }
            }
            best=fmaxf(best,acc);
        }
    }
    out[t]=best;
}

// One warp computes an 8x4 tile of pooled output for one output channel.
// Four warps reuse the same input tile across four channels.
template<int CI, int CO, int H>
__device__ void fused_tile(const float* x, const float* w, const float* b, float* out, int n,
                          float* tile) {
    const int TX=8, TY=4, IW=18, IH=10, Q=H/2;
    int sample=blockIdx.z/((CO+3)/4), co=(blockIdx.z%((CO+3)/4))*4+threadIdx.x/32;
    int origin_x=blockIdx.x*TX*2-1, origin_y=blockIdx.y*TY*2-1;
    for (int i=threadIdx.x; i<CI*IW*IH; i+=blockDim.x) {
        int ic=i/(IW*IH), iy=origin_y+(i/IW)%IH, ix=origin_x+i%IW;
        tile[i]=(iy>=0 && iy<H && ix>=0 && ix<H) ? x[((sample*CI+ic)*H+iy)*H+ix] : 0.0f;
    }
    __syncthreads();
    int lane=threadIdx.x%32, lx=lane%TX, ly=lane/TX;
    int px=blockIdx.x*TX+lx, py=blockIdx.y*TY+ly;
    if (co>=CO || px>=Q || py>=Q || sample>=n) return;
    float a=b[co], d=b[co], e=b[co], f=b[co];
    for (int ic=0; ic<CI; ++ic) {
        #pragma unroll
        for (int ky=0; ky<3; ++ky) {
            #pragma unroll
            for (int kx=0; kx<3; ++kx) {
                float v=w[(co*CI+ic)*9+ky*3+kx];
                int p=ic*IW*IH+(ly*2+ky)*IW+lx*2+kx;
                a=fmaf(tile[p],v,a); d=fmaf(tile[p+1],v,d);
                e=fmaf(tile[p+IW],v,e); f=fmaf(tile[p+IW+1],v,f);
            }
        }
    }
    out[((sample*CO+co)*Q+py)*Q+px]=fmaxf(0.0f,fmaxf(fmaxf(a,d),fmaxf(e,f)));
}

extern "C" __global__ void conv1_direct(const float* x, const float* w, const float* b, float* y, int n) {
    fused_direct<1,C1,28>(x,w,b,y,n);
}
extern "C" __global__ void conv2_direct(const float* x, const float* w, const float* b, float* y, int n) {
    fused_direct<C1,C2,14>(x,w,b,y,n);
}
extern "C" __global__ void conv1_tiled(const float* x, const float* w, const float* b, float* y, int n) {
    extern __shared__ float tile[];
    fused_tile<1,C1,28>(x,w,b,y,n,tile);
}
extern "C" __global__ void conv2_tiled(const float* x, const float* w, const float* b, float* y, int n) {
    extern __shared__ float tile[];
    fused_tile<C1,C2,14>(x,w,b,y,n,tile);
}

extern "C" __global__ void dense_warp(const float* x, const float* w, const float* b, float* y,
                                    int ci, int co, int activate) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32, sample=blockIdx.x;
    for (int c=warp; c<co; c+=blockDim.x/32) {
        float acc=0.0f;
        for (int k=lane; k<ci; k+=32) acc=fmaf(x[sample*ci+k],w[c*ci+k],acc);
        #pragma unroll
        for (int delta=16; delta; delta/=2) acc+=__shfl_down_sync(0xffffffff,acc,delta);
        if (lane==0) y[sample*co+c]=activate ? fmaxf(acc+b[c],0.0f) : acc+b[c];
    }
}

extern "C" __global__ void dense_classify(const float* x, const float* w, const float* b,
                                        float* logits, int* pred, int ci) {
    __shared__ float scores[10];
    int lane=threadIdx.x%32, warp=threadIdx.x/32, sample=blockIdx.x;
    for (int c=warp; c<10; c+=blockDim.x/32) {
        float acc=0.0f;
        for (int k=lane; k<ci; k+=32) acc=fmaf(x[sample*ci+k],w[c*ci+k],acc);
        #pragma unroll
        for (int delta=16; delta; delta/=2) acc+=__shfl_down_sync(0xffffffff,acc,delta);
        if (lane==0) { scores[c]=acc+b[c]; logits[sample*10+c]=acc+b[c]; }
    }
    __syncthreads();
    if (threadIdx.x==0) {
        int best=0;
        for (int c=1; c<10; ++c) if (scores[c]>scores[best]) best=c;
        pred[sample]=best;
    }
}
