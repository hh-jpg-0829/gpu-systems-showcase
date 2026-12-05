// One warp per image; four independent images share a CTA. Same FP32 reduction.
#pragma once
#ifndef FC_WARP32
#define FC_WARP32 0
#endif
extern "C" __global__ void classifier_warp32(const float* input,const float* weight,
                                            const float* bias,int* predictions,int n) {
    static_assert(HIDDEN==0,"Warp classifier uses pooled features directly");
    constexpr int features=C2*49,per_lane=(features+31)/32;
    const int lane=threadIdx.x%32,warp=threadIdx.x/32;
    const int image=blockIdx.x*(blockDim.x/32)+warp;
    if(image>=n) return; // uniform inside this warp
    float values[per_lane];
    #pragma unroll
    for(int j=0;j<per_lane;++j) {
        int k=lane+j*32; values[j]=k<features?input[image*features+k]:0.0f;
    }
    float best_score=0.0f;int best=0;
    for(int c=0;c<10;++c) {
        float acc=0.0f;
        #pragma unroll
        for(int j=0;j<per_lane;++j) {
            int k=lane+j*32;
            if(k<features) acc=fmaf(values[j],weight[c*features+k],acc);
        }
        #pragma unroll
        for(int delta=16;delta;delta/=2) acc+=__shfl_down_sync(0xffffffff,acc,delta);
        if(lane==0) {
            float score=acc+bias[c];
            if(c==0 || score>best_score) { best_score=score; best=c; }
        }
    }
    if(lane==0) predictions[image]=best;
}
