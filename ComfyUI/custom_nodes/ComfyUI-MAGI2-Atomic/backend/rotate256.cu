// Normalized MAGI-2 H4 (x) H4 (x) H4 (x) H4. One 16-lane team per 256 BF16 values.
// No dependency on CUDA headers. Registers hold two radix-4 digits. The other
// two digits use two XOR shuffles per element. Accumulate in FP32.
__device__ __forceinline__ void h4(float& a, float& b, float& c, float& d) {
    float ab=a+b, cd=c+d, u=a-b, v=c-d;
    a=ab+v; b=ab-v; c=cd+u; d=cd-u;
}
__device__ __forceinline__ unsigned pack(float lo, float hi) {
    unsigned out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(out) : "f"(hi*0.0625f), "f"(lo*0.0625f));
    return out;
}
template<bool GATED,bool INT8=false,bool GRID=false>
__device__ __forceinline__ void h256_body(const uint2* __restrict__ src,
                                        uint2* __restrict__ dst, int groups, float* scale=nullptr, const float* channel=nullptr,int groups_per_row=0) {
    unsigned tid = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned group = tid >> 4;
    if (group >= groups) return;
    unsigned lane = tid & 15;
    unsigned mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    unsigned base = group*64 + lane;
    float reg[4][4];
    #pragma unroll
    for (int i=0; i<4; i++) {
        uint2 v;
        if constexpr(GRID){
            // Exact integer partial sums (bounded by 127*256). Apply the
            // common channel scale just once, after all butterflies.
            char4 w=reinterpret_cast<const char4*>(src)[base+i*16];
            reg[i][0]=float(w.x);reg[i][1]=float(w.y);
            reg[i][2]=float(w.z);reg[i][3]=float(w.w);
        } else {
        if constexpr(GATED) {
            unsigned off=base+i*16+(group/8)*512;
            uint2 g=src[off],u=src[off+512];
            auto gate=[](unsigned a,unsigned b){
                float x=fminf(7.f,__uint_as_float(a&0xffff0000u));
                float y=fminf(7.f,fmaxf(-7.f,__uint_as_float(b&0xffff0000u)));
                return x*(1.f/(1.f+__expf(-1.702f*x)))*(y+1.f);
            };
            auto pairs=[&](unsigned a,unsigned b){
                unsigned result;
                asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(result) : "f"(gate(a,b)), "f"(gate(a<<16,b<<16)));
                return result;
            };
            v=make_uint2(pairs(g.x,u.x),pairs(g.y,u.y));
        } else v=src[base+i*16];
        reg[i][0] = __uint_as_float(v.x << 16);
        reg[i][1] = __uint_as_float(v.x & 0xffff0000u);
        reg[i][2] = __uint_as_float(v.y << 16);
        reg[i][3] = __uint_as_float(v.y & 0xffff0000u);
        }
        h4(reg[i][0],reg[i][1],reg[i][2],reg[i][3]);
    }
    #pragma unroll
    for (int distance=1; distance<=4; distance*=4) {
        #pragma unroll
        for (int i=0; i<4; i++) {
            #pragma unroll
            for (int j=0; j<4; j++) {
                float v=reg[i][j];
                float peer=__shfl_xor_sync(mask,v,distance,16);
                reg[i][j]=(v+peer)+__shfl_xor_sync(mask,v-peer,distance*2,16);
            }
        }
    }
    #pragma unroll
    for (int j=0; j<4; j++) h4(reg[0][j],reg[1][j],reg[2][j],reg[3][j]);
    if constexpr(INT8) {
        // One block per row of 2048 rotated channels. Both per-warp and
        // per-block reductions stay in registers/shared memory.
        __shared__ float maxima[4];
        float a=0;
        #pragma unroll
        for(int i=0;i<4;i++){
            #pragma unroll
            for(int j=0;j<4;j++)a=fmaxf(a,fabsf(reg[i][j]));
        }
        for(int d=16;d;d>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,d));
        if((threadIdx.x&31)==0)maxima[threadIdx.x>>5]=a;
        __syncthreads();
        a=fmaxf(fmaxf(maxima[0],maxima[1]),fmaxf(maxima[2],maxima[3]));
        a=fmaxf(1.e-28f,a);
        if(threadIdx.x==0)scale[blockIdx.x]=a*(0.0625f/127.f);
        float mult=127.f/a;
        #pragma unroll
        for(int i=0;i<4;i++){
            unsigned bytes=0;
            #pragma unroll
            for(int j=0;j<4;j++)bytes|=(unsigned(__float2int_rn(reg[i][j]*mult))&255u)<<(j*8);
            reinterpret_cast<unsigned*>(dst)[base+i*16]=bytes;
        }
    } else {
    #pragma unroll
    for (int i=0; i<4; i++) {
        uint2 v;
        if constexpr(GRID){
            float a=channel[group/groups_per_row];
            #pragma unroll
            for(int j=0;j<4;j++)reg[i][j]*=a;
        }
        v.x=pack(reg[i][0],reg[i][1]);
        v.y=pack(reg[i][2],reg[i][3]);
        dst[base+i*16]=v;
    }
    }
}
#ifdef ATOMIC_EXPERT_I8
__global__ void atomic_h256_grid(const uint2* src,const float* channel,uint2* dst,int groups,int groups_per_row){
    h256_body<false,false,true>(src,dst,groups,nullptr,channel,groups_per_row);
}
extern "C" int atomic_rotate_grid(const uint2* x,const float* channel,uint2* w,int rows,int width,cudaStream_t stream){
    const int groups=rows*(width/256);
    atomic_h256_grid<<<(groups+7)/8,128,0,stream>>>(x,channel,w,groups,width/256);
    return int(cudaGetLastError());
}
__global__ void atomic_h256_int8(const uint2* src,uint2* dst,int groups,float* scale){
    h256_body<false,true>(src,dst,groups,scale);
}
#endif
extern "C" __global__ void atomic_h256(const uint2* __restrict__ src,uint2* __restrict__ dst,int groups){
    h256_body<false>(src,dst,groups);
}
extern "C" __global__ void atomic_swiglu_h256(const uint2* __restrict__ src,uint2* __restrict__ dst,int groups){
    h256_body<true>(src,dst,groups);
}
