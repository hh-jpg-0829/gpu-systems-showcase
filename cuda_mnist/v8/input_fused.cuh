// Same conv1/ReLU/real 2x2 max-pool and accumulation order, with fresh uint8 conversion.
extern "C" __global__ void conv1_uint8_tiled(const unsigned char* x,const float* w,const float* b,float* out,int n) {
    extern __shared__ float tile[];
    constexpr int H=28,Q=14,TX=8,TY=4,IW=18,IH=10;
    int sample=blockIdx.z/((C1+3)/4),co=(blockIdx.z%((C1+3)/4))*4+threadIdx.x/32;
    if(sample>=n) return;
    int origin_x=blockIdx.x*TX*2-1,origin_y=blockIdx.y*TY*2-1;
    for(int i=threadIdx.x;i<IW*IH;i+=blockDim.x) {
        int iy=origin_y+i/IW,ix=origin_x+i%IW;
        tile[i]=(iy>=0 && iy<H && ix>=0 && ix<H)?__fdiv_rn(float(x[(sample*H+iy)*H+ix]),255.0f):0.0f;
    }
    __syncthreads();
    int lane=threadIdx.x%32,lx=lane%TX,ly=lane/TX;
    int px=blockIdx.x*TX+lx,py=blockIdx.y*TY+ly;
    if(co>=C1 || px>=Q || py>=Q) return;
    float a=b[co],d=b[co],e=b[co],f=b[co];
    #pragma unroll
    for(int ky=0;ky<3;++ky) {
        #pragma unroll
        for(int kx=0;kx<3;++kx) {
            float v=w[co*9+ky*3+kx];int p=(ly*2+ky)*IW+lx*2+kx;
            a=fmaf(tile[p],v,a);d=fmaf(tile[p+1],v,d);
            e=fmaf(tile[p+IW],v,e);f=fmaf(tile[p+IW+1],v,f);
        }
    }
    out[((sample*C1+co)*Q+py)*Q+px]=fmaxf(0.0f,fmaxf(fmaxf(a,d),fmaxf(e,f)));
}
