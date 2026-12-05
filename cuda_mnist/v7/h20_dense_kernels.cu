// Independent FP32 dense experiment; the frozen convolution kernels stay intact.
// Eight samples reuse each loaded weight tile. The 32 partial sums and reduction
// order mirror dense_warp to avoid adding numerical drift to long dot products.
extern "C" __global__ void dense_batch_reuse(const float* x, const float* w,
                                           const float* b, float* y,
                                           int n, int ci, int co, int activate) {
    const int BM=8, BN=32, BK=32;
    __shared__ float input_tile[BM][BK];
    // Padding makes the coalesced global -> transposed shared weight stores
    // hit different banks; computation reads one contiguous channel row.
    __shared__ float weight_tile[BK][BN+1];
    int thread=threadIdx.x;
    int local_sample=thread/BN, local_channel=thread%BN;
    int sample=blockIdx.y*BM+local_sample;
    int channel=blockIdx.x*BN+local_channel;
    float partials[BK];
    #pragma unroll
    for (int k=0; k<BK; ++k) partials[k]=0.0f;

    for (int base=0; base<ci; base+=BK) {
        // All 256 threads load one input entry and four weight entries.
        int input_sample=blockIdx.y*BM+thread/BK;
        int input_k=base+thread%BK;
        input_tile[thread/BK][thread%BK]=
            (input_sample<n && input_k<ci) ? x[input_sample*ci+input_k] : 0.0f;
        #pragma unroll
        for (int i=thread; i<BN*BK; i+=BM*BN) {
            int local_co=i/BK, local_k=i%BK;
            int output_co=blockIdx.x*BN+local_co, k=base+local_k;
            weight_tile[local_k][local_co]=
                (output_co<co && k<ci) ? w[output_co*ci+k] : 0.0f;
        }
        __syncthreads();
        if (sample<n && channel<co) {
            #pragma unroll
            for (int k=0; k<BK; ++k) {
                // Do not add padded zero FMAs: match dense_warp even for tail K.
                if (base+k<ci)
                    partials[k]=fmaf(input_tile[local_sample][k],
                                     weight_tile[k][local_channel],partials[k]);
            }
        }
        __syncthreads();
    }
    if (sample>=n || channel>=co) return;
    // Same dependency tree as __shfl_down_sync with deltas 16,8,4,2,1.
    #pragma unroll
    for (int k=0; k<16; ++k) partials[k]+=partials[k+16];
    #pragma unroll
    for (int k=0; k<8; ++k) partials[k]+=partials[k+8];
    #pragma unroll
    for (int k=0; k<4; ++k) partials[k]+=partials[k+4];
    #pragma unroll
    for (int k=0; k<2; ++k) partials[k]+=partials[k+2];
    float value=(partials[0]+partials[1])+b[channel];
    y[sample*co+channel]=activate ? fmaxf(value,0.0f) : value;
}
