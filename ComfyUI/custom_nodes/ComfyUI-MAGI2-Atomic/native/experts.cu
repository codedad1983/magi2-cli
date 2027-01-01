// Native routed MAGI-2 experts. Tensor Core computation and routing stay on the CUDA stream.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <mma.h>
#include <cstdint>
#define ATOMIC_EXPERT_I8
#include "../backend/rotate256.cu"
using B=__nv_bfloat16;
using U=unsigned char;
#include "batched.cuh"
#include "mma.cuh"
#include <cstdlib>
#include <cstring>
namespace wm=nvcuda::wmma;

template<int K,int Bits> __global__ void decode_weight(const U* q,const U* sr,const float* sc,
                                                        const float* cb,B* dst,const U* signs=nullptr) {
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x, row=i/K, j=i%K;
    if constexpr(Bits==2){
        __nv_fp8_e4m3 mag; mag.__x=sr[i/64];
        float v=cb[8*unsigned(q[i/8])+(j&7)];
        float value=(signs[i/8]&(1u<<(j&7)))?-v:v;
        dst[i]=__float2bfloat16_rn(value*(sc[row]*float(mag)));
        return;
    }
    const U* p=q+row*(K*Bits/8);
    int level;
    if constexpr(Bits==1) level=((p[j/8]>>(j%8))&1) ? sr[i/16] : -int(sr[i/16]);
    else {
        unsigned code;
        if constexpr(Bits==3) code=((p[j/4]>>(2*(j%4)))&3) | (((p[K/4+j/8]>>(j%8))&1)<<2);
        else code=(p[j/2]>>(4*(j%2)))&15;
        __nv_fp8_e4m3 mag; mag.__x=sr[i/16];
        level=min(127,max(-127,__float2int_rn(float(mag)*cb[code])));
    }
    dst[i]=__float2bfloat16_rn(float(level)*sc[row]);
}

// Each thread decodes eight adjacent weights. E8P uses one vector
// index plus its explicit sign byte, W3 splits the 2+1 planes, W4 packs
// nibbles. With I8 keep the per-channel multiplier for the MMA epilogue.
template<int K,int Bits,bool I8> __global__ void unpack8(const U* __restrict__ q,const U* __restrict__ sr,
        const float* __restrict__ sc,const float* __restrict__ cb,B* __restrict__ dst,const U* signs){
    static_assert(Bits==3 || Bits==4 || (Bits==2 && !I8));
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x, row=i/(K/8), j=i%(K/8);
    unsigned lo=0,hi=0;
    if constexpr(Bits==3){
        const U* p=q+row*(K*3/8);
        lo=reinterpret_cast<const unsigned short*>(p)[j];hi=p[K/4+j];
    }else if constexpr(Bits==4)lo=reinterpret_cast<const unsigned*>(q)[i];
    else {lo=q[i];hi=signs[i];}
    __nv_fp8_e4m3 mag; mag.__x=sr[i/(Bits==2?8:2)];
    float scale=float(mag);
    unsigned packed[4]={};
    #pragma unroll
    for(int t=0;t<4;t++){
        float f[2];
        #pragma unroll
        for(int z=0;z<2;z++){
            int b=t*2+z;
            if constexpr(Bits==2){
                float v=cb[lo*8+b];
                f[z]=((hi>>b)&1?-v:v)*(sc[row]*scale);
            }else{
                unsigned code;
                if constexpr(Bits==3)code=((lo>>(2*b))&3) | (((hi>>b)&1)<<2);
                else code=(lo>>(4*b))&15;
                int level=min(127,max(-127,__float2int_rn(scale*cb[code])));
                if constexpr(I8)packed[b/4]|=(unsigned(level)&255u)<<(8*(b&3));
                else f[z]=float(level)*sc[row];
            }
        }
        if constexpr(!I8)asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(packed[t]) : "f"(f[1]),"f"(f[0]));
    }
    if constexpr(I8)reinterpret_cast<uint2*>(dst)[i]=make_uint2(packed[0],packed[1]);
    else reinterpret_cast<uint4*>(dst)[i]=make_uint4(packed[0],packed[1],packed[2],packed[3]);
}
template<int K,int N> void unpack_bank(int bits,bool i8,const U* q,const U* sr,const float* sc,
                                    const float* cb,B* dst,const U* signs,cudaStream_t stream){
    constexpr int grid=N*K/8;
    if(i8){
        if(bits==3)unpack8<K,3,true><<<grid,256,0,stream>>>(q,sr,sc,cb,dst,nullptr);
        else unpack8<K,4,true><<<grid,256,0,stream>>>(q,sr,sc,cb,dst,nullptr);
    }else if(bits==1)decode_weight<K,1><<<N*K,256,0,stream>>>(q,sr,sc,cb,dst);
    else if(std::getenv("ATOMIC_SCALAR_DECODE")){
        if(bits==2)decode_weight<K,2><<<N*K,256,0,stream>>>(q,sr,sc,cb,dst,signs);
        else if(bits==3)decode_weight<K,3><<<N*K,256,0,stream>>>(q,sr,sc,cb,dst);
        else decode_weight<K,4><<<N*K,256,0,stream>>>(q,sr,sc,cb,dst);
    }else if(bits==2)unpack8<K,2,false><<<grid,256,0,stream>>>(q,sr,sc,cb,dst,signs);
    else if(bits==3)unpack8<K,3,false><<<grid,256,0,stream>>>(q,sr,sc,cb,dst,nullptr);
    else unpack8<K,4,false><<<grid,256,0,stream>>>(q,sr,sc,cb,dst,nullptr);
}
__global__ void gather8(const uint4* src,const int* slots,uint4* dst,const float* scale,float* sorted){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int token=slots[i/32];
    dst[i]=token<0?make_uint4(0,0,0,0):src[token*32+i%32];
    if((i&31)==0)sorted[i/32]=token<0?0.f:scale[token];
}
extern "C" int atomic_quant_rows(const B*,signed char*,float*,int,int,cudaStream_t);

// Each row of the global table describes one 16-token tile of a single expert.
__global__ void histogram(const int64_t* ids,int m,int* counts) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<m) atomicAdd(counts+(unsigned(ids[i])&255),1);
}
template<int Rows> __global__ void ranges(int* counts,int* table,int* total) {
    __shared__ int offsets[256];
    int e=threadIdx.x;
    int tiles=(counts[e]+Rows-1)/Rows;
    offsets[e]=tiles;
    __syncthreads();
    for(int s=1;s<256;s*=2) {
        int prev=e>=s?offsets[e-s]:0;
        __syncthreads();
        offsets[e]+=prev;
        __syncthreads();
    }
    int start=offsets[e]-tiles;
    for(int t=start;t<offsets[e];t++) table[t]=e;
    counts[e]=start*Rows;
    if(e==255) *total=offsets[e];
}
__global__ void scatter_slots(const int64_t* ids,int m,int* cursor,int* slots,int* inverse) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<m) {
        int pos=atomicAdd(cursor+(unsigned(ids[i])&255),1);
        slots[pos]=i/8;
        inverse[i]=pos;
    }
}
__global__ void gather(const uint4* src,const int* slots,const int* total,uint4* dst) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=*total*16*64)return;
    int token=slots[i/64];
    dst[i]=token<0?make_uint4(0,0,0,0):src[token*64+i%64];
}

__global__ void gather_all(const uint4* src,const int* slots,uint4* dst){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int token=slots[i/64];
    dst[i]=token<0?make_uint4(0,0,0,0):src[token*64+i%64];
}

template<bool Gate> __global__ void grouped(const B* x,const B* w,const int* table,const int* total,B* y) {
    constexpr int K=Gate?512:2048, N=Gate?2048:512;
    int tile=blockIdx.x;
    if(tile>=*total) return;
    int e=table[tile];
    int warp=threadIdx.x/32, lane=threadIdx.x%32;
    int col=blockIdx.y*64+warp*16;
    __shared__ __align__(32) float scratch[4][256];
    wm::fragment<wm::matrix_a,16,16,16,B,wm::row_major> a;
    wm::fragment<wm::matrix_b,16,16,16,B,wm::col_major> b;
    wm::fragment<wm::accumulator,16,16,16,float> acc,up;
    wm::fill_fragment(acc,0.f);
    if constexpr(Gate) wm::fill_fragment(up,0.f);
    const B* mat=w+(e*(Gate?2*N:N)+col)*K;
    #pragma unroll 4
    for(int k=0;k<K;k+=16) {
        wm::load_matrix_sync(a,x+tile*16*K+k,K);
        wm::load_matrix_sync(b,mat+k,K);
        wm::mma_sync(acc,a,b,acc);
        if constexpr(Gate) {
            wm::load_matrix_sync(b,mat+N*K+k,K);
            wm::mma_sync(up,a,b,up);
        }
    }
    if constexpr(Gate) {
        #pragma unroll
        for(int i=0;i<acc.num_elements;i++) {
            float g=fminf(7.f,__bfloat162float(__float2bfloat16_rn(acc.x[i])));
            float u=fminf(7.f,fmaxf(-7.f,__bfloat162float(__float2bfloat16_rn(up.x[i]))));
            acc.x[i]=g/(1.f+__expf(-1.702f*g))*(u+1.f);
        }
    }
    wm::store_matrix_sync(scratch[warp],acc,16,wm::mem_row_major);
    __syncwarp();
    #pragma unroll
    for(int i=lane;i<256;i+=32)
        y[(tile*16+i/16)*N+col+i%16]=__float2bfloat16_rn(scratch[warp][i]);
}
__global__ void combine(const B* y,const int* inverse,const float* prob,B* out) {
    int i=blockIdx.x*256+threadIdx.x, row=i/512;
    float sum=0;
    #pragma unroll
    for(int k=0;k<8;k++) sum+=__bfloat162float(y[inverse[8*row+k]*512+i%512])*prob[8*row+k];
    out[i]=__float2bfloat16_rn(sum);
}

extern "C" size_t atomic_workspace_for(int n,int bits) {
    if(n<=0 || n>125000) return 0;
    if(n>=4096)return batched::Layout(n,batched::use_int8(bits)).bytes;
    size_t m=(size_t(n)*8+15*256+15)/16*16;
    return (3ull*256*2048*512 + size_t(n)*512 + m*(512+2048+2048))*sizeof(B)
         + (256+1+m/16+m+size_t(n)*8)*sizeof(int);
}

// Keep the conservative workspace size for clients of the first ABI.
extern "C" size_t atomic_workspace(int n){return atomic_workspace_for(n,0);}

// Optional per-stage events for the offline magi-head profiler. Never set in inference.
static thread_local cudaEvent_t* bench_events=nullptr;
extern "C" void atomic_set_bench_events(cudaEvent_t* events){bench_events=events;}
#define STAMP(i) do{ if(bench_events) CHECK(cudaEventRecord(bench_events[i],stream)); }while(0)
#define CHECK(call) do{auto status=(call); if(status!=cudaSuccess)return int(status);}while(0)
extern "C" int atomic_experts(int n,int bits, const B* x, const int64_t* ids,const float* prob,
        const U* qgu,const U* sgu,const float* cgu,const float* bgu,
        const U* qdn,const U* sdn,const float* cdn,const float* bdn,
        void* workspace,size_t bytes,B* out,cudaStream_t stream,const U* signs_gu,const U* signs_dn) {
    size_t need=atomic_workspace_for(n,bits);
    if(!need||bytes<need||!workspace||!(bits==1||(bits==2&&signs_gu&&signs_dn)||bits==3||bits==4))return int(cudaErrorInvalidValue);
    if(n>=4096){
        using namespace batched;
        bool manual=use_mma(),i8=use_int8(bits);
        Layout layout(n,i8);
        int tiles=layout.tiles,m=layout.m;
        B* gu=(B*)workspace;
        B* rot=gu+256*4096*(i8?256:512);
        B* sorted=rot+size_t(n)*512;
        B* hid=gu;
        B* mid=gu+layout.phase_a;
        B* down=mid;
        B* output=down+256*512*(i8?1024:2048);
        B** addr=(B**)(mid+layout.phase_b);
        int* counts=(int*)(addr+tiles*3);
        int *total=counts+256, *table=total+1,*slots=table+tiles,*inverse=slots+m;
        STAMP(0);
        CHECK(cudaMemsetAsync(counts,0,(257+tiles)*sizeof(int),stream));
        CHECK(cudaMemsetAsync(slots,0xff,m*sizeof(int),stream));
        histogram<<<(8*n+255)/256,256,0,stream>>>(ids,8*n,counts);
        ranges<batched::T><<<1,256,0,stream>>>(counts,table,total);
        scatter_slots<<<(8*n+255)/256,256,0,stream>>>(ids,8*n,counts,slots,inverse);
        STAMP(1);
        atomic_h256<<<(n*2+7)/8,128,0,stream>>>((const uint2*)x,(uint2*)rot,n*2);
        float *sgu8=nullptr,*sdn8=nullptr;
        B* rot8=nullptr;
        if(i8){
            rot8=sorted+size_t(m)*256;
            float* sx=(float*)(rot8+n*256);
            sgu8=sx+n;
            sdn8=(float*)(hid+size_t(m)*1024);
            if(atomic_quant_rows(rot,(signed char*)rot8,sx,n,512,stream))return int(cudaErrorLaunchFailure);
        }
        STAMP(2);
        if(i8)gather8<<<m/8,256,0,stream>>>((uint4*)rot8,slots,(uint4*)sorted,sgu8-n,sgu8);
        else gather_all<<<m/4,256,0,stream>>>((const uint4*)rot,slots,(uint4*)sorted);
        STAMP(3);
        unpack_bank<512,4096>(bits,i8,qgu,sgu,cgu,bgu,gu,signs_gu,stream);
        STAMP(4);
        if(i8)tensorcore::grouped_mma<512,4096,true><<<dim3(tiles,32),128,0,stream>>>(sorted,gu,table,total,mid,sgu8,cgu);
        else if(manual)tensorcore::grouped_mma<512,4096><<<dim3(tiles,32),128,0,stream>>>(sorted,gu,table,total,mid);
        else if(!gemm(table,tiles,sorted,gu,mid,addr,512,4096,stream))return int(cudaErrorLaunchFailure);
        STAMP(5);
        if(i8)atomic_h256_int8<<<m,128,0,stream>>>((const uint2*)mid,(uint2*)hid,m*8,sdn8);
        else if(manual)atomic_h256<<<m,128,0,stream>>>((const uint2*)mid,(uint2*)hid,m*8);
        else atomic_swiglu_h256<<<m,128,0,stream>>>((const uint2*)mid,(uint2*)hid,m*8);
        STAMP(6);
        unpack_bank<2048,512>(bits,i8,qdn,sdn,cdn,bdn,down,signs_dn,stream);
        STAMP(7);
        if(i8)tensorcore::grouped_mma<2048,512,true><<<dim3(tiles,4),128,0,stream>>>(hid,down,table,total,output,sdn8,cdn);
        else if(manual)tensorcore::grouped_mma<2048,512><<<dim3(tiles,4),128,0,stream>>>(hid,down,table,total,output);
        else if(!gemm(table,tiles,hid,down,output,addr,2048,512,stream))return int(cudaErrorLaunchFailure);
        STAMP(8);
        combine<<<2*n,256,0,stream>>>(output,inverse,prob,out);
        STAMP(9);
        return int(cudaGetLastError());
    }
    int tiles=(8*n+15*256+15)/16, m=tiles*16;
    B* gu=(B*)workspace;
    B* down=gu+256*4096*512;
    B* rot=down+256*512*2048;
    B* sorted=rot+size_t(n)*512;
    B* mid=sorted+size_t(m)*512;
    B* hid=mid+size_t(m)*2048;
    int* counts=(int*)(hid+size_t(m)*2048);
    int *total=counts+256, *table=total+1,*slots=table+tiles,*inverse=slots+m;
    CHECK(cudaMemsetAsync(counts,0,256*sizeof(int),stream));
    CHECK(cudaMemsetAsync(slots,0xff,m*sizeof(int),stream));
    histogram<<<(8*n+255)/256,256,0,stream>>>(ids,8*n,counts);
    ranges<16><<<1,256,0,stream>>>(counts,table,total);
    scatter_slots<<<(8*n+255)/256,256,0,stream>>>(ids,8*n,counts,slots,inverse);
    atomic_h256<<<(n*2+7)/8,128,0,stream>>>((const uint2*)x,(uint2*)rot,n*2);
    gather<<<m/4,256,0,stream>>>((const uint4*)rot,slots,total,(uint4*)sorted);
#define DECODE(BIT) decode_weight<512,BIT><<<4096*512,256,0,stream>>>(qgu,sgu,cgu,bgu,gu,signs_gu); \
                    decode_weight<2048,BIT><<<512*2048,256,0,stream>>>(qdn,sdn,cdn,bdn,down,signs_dn)
    if(bits==1){DECODE(1);}else if(bits==2){DECODE(2);}else if(bits==3){DECODE(3);}else{DECODE(4);}
    grouped<true><<<dim3(tiles,32),128,0,stream>>>(sorted,gu,table,total,mid);
    atomic_h256<<<m,128,0,stream>>>((const uint2*)mid,(uint2*)hid,m*8);
    grouped<false><<<dim3(tiles,8),128,0,stream>>>(hid,down,table,total,sorted);
    combine<<<2*n,256,0,stream>>>(sorted,inverse,prob,out);
    return int(cudaGetLastError());
}

extern "C" int atomic_e8p(int k,int rows,const U* idx,const U* signs,const U* sr,const float* sc,
                          const float* book,B* dst,cudaStream_t stream) {
    if((k!=512 && k!=2048)||rows<=0||rows>1048576||!idx||!signs||!sr||!sc||!book||!dst)
        return int(cudaErrorInvalidValue);
    if(k==512)decode_weight<512,2><<<rows*2,256,0,stream>>>(idx,sr,sc,book,dst,signs);
    else decode_weight<2048,2><<<rows*8,256,0,stream>>>(idx,sr,sc,book,dst,signs);
    return int(cudaGetLastError());
}
#include "projections.cuh"
