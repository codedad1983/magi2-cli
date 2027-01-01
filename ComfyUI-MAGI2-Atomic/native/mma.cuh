// Direct SM80+ BF16 / INT8 Tensor Core path, no cuBLAS entry points.
// An aligned tile contains 128 consecutive assignments from one expert.
// A CTA loads one 128x32 activation panel and one 128x32 weight panel,
// with CP.ASYNC double buffering. Each warp computes a 64x64 subtile.
#pragma once
namespace tensorcore {
constexpr int Pitch=32;
__device__ __forceinline__ int index_of(int row,int col){
    return row*Pitch+(col^((row&6)<<2));
}
constexpr int Panel=128*Pitch;
__device__ __forceinline__ void cp16(B* to,const B* from){
    unsigned ptr=static_cast<unsigned>(__cvta_generic_to_shared(to));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(ptr),"l"(from):"memory");
}
template<int K> __device__ __forceinline__ void stage(B* tile,const B* x,const B* w){
    int i=threadIdx.x;
    #pragma unroll
    for(int r=0;r<4;++r){
        int row=(i>>2)+r*32;
        int offset=(i&3)*8;
        cp16(tile+index_of(row,offset),x+row*K+offset);
        // The 512-wide panel feeds gate/up. Pair their two halves within a warp.
        static_assert(K==512||K==2048||K==256||K==1024);
        int weight_row=(K==512||K==256)?(row/64*32+row%32+(row/32%2)*2048):row;
        cp16(tile+Panel+index_of(row,offset),w+weight_row*K+offset);
    }
    asm volatile("cp.async.commit_group;":::"memory");
}
__device__ __forceinline__ void load4(unsigned (&r)[4],const B* p){
    unsigned addr=static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
        :"=r"(r[0]),"=r"(r[1]),"=r"(r[2]),"=r"(r[3]):"r"(addr));
}
__device__ __forceinline__ void dot(float (&d)[4],const unsigned (&a)[4],const unsigned *b){
    asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
// Two signed bytes occupy each 16-bit shared-memory lane. MMA consumes
// a pair of adjacent K values for each BF16 address in the original tiling.
__device__ __forceinline__ void dot(int (&d)[4],const unsigned (&a)[4],const unsigned *b){
    asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      :"+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])
      :"r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]));
}
template<int Width,int N,bool I8=false> __global__ __launch_bounds__(128,2)
void grouped_mma(const B* x,const B* weights,const int* table,const int* total,B* out,
                 const float* sx=nullptr,const float* sw=nullptr){
    static_assert((Width==512&&N==4096)||(Width==2048&&N==512));
    constexpr int K=Width/(I8?2:1);
    using Acc=typename std::conditional<I8,int,float>::type;
    constexpr int Rows=128;
    // Interleave adjacent output panels for reuse of the activation in L2.
    constexpr int Stripe=N/128;
    int linear=blockIdx.x+gridDim.x*(blockIdx.y%Stripe);
    int tile=linear/Stripe, panel=(blockIdx.y/Stripe)*Stripe+linear%Stripe;
    if(tile>=*total)return;
    const B* lhs=x+size_t(tile)*Rows*K;
    const B* rhs=weights+(size_t(table[tile])*N+panel*(N==4096?64:128))*K;
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    int m0=(warp>>1)*64, n0=(warp&1)*64;
    __shared__ __align__(128) B shared[4*Panel];
    stage<K>(shared,lhs,rhs);
    Acc acc[4][8][4]={};
    #pragma unroll 1
    for(int base=0;base<K;base+=32){
        int phase=(base>>5)&1;
        B* s=shared+phase*2*Panel;
        if(base+32<K){
            stage<K>(shared+(1-phase)*2*Panel,lhs+(base+32),rhs+(base+32));
            asm volatile("cp.async.wait_group 1;":::"memory");
        }else asm volatile("cp.async.wait_group 0;":::"memory");
        __syncthreads();
        #pragma unroll
        for(int half=0;half<32;half+=16){
            unsigned aa[4][4],bb[4][4];
            #pragma unroll
            for(int i=0;i<4;i++){
                // x4 addresses supply two groups of eight rows then their right halves.
                load4(aa[i],s+index_of(m0+16*i+(lane&15),half+(lane>>4)*8));
                // B is stored row-major [N,K]. x4 returns consecutive K halves of
                // columns n..n+7 followed by the two halves of n+8..n+15.
                load4(bb[i],s+Panel+index_of(n0+16*i+(lane&7)+(lane>>4)*8,half+((lane>>3)&1)*8));
            }
            #pragma unroll
            for(int i=0;i<4;i++){
                #pragma unroll
                for(int j=0;j<8;j++)dot(acc[i][j],aa[i],bb[j/2]+(j&1)*2);
            }
        }
        __syncthreads();
    }
    auto value=[&](int i,int j,int z){
        float v=float(acc[i][j][z]);
        if constexpr(I8){
            int row=tile*Rows+m0+i*16+lane/4+(z/2)*8;
            int channel=panel*(N==4096?64:128)+n0/(N==4096?2:1)+(lane&3)*2+(z&1)
                        +(N==4096?(j%4)*8+(j/4)*2048:j*8);
            return (v*sx[row])*sw[table[tile]*N+channel];
        }
        return v;
    };
    if constexpr(N==4096){
        // Keep the original BF16 rounding at the boundary between the MMA
        // and activation. Each warp has 32 gate and 32 up channels.
        #pragma unroll
        for(int i=0;i<4;i++){
            #pragma unroll
            for(int j=0;j<4;j++){
                #pragma unroll
                for(int z=0;z<4;z+=2){
                    auto f=[](float a,float b){
                        float x=fminf(7.f,__bfloat162float(__float2bfloat16_rn(a)));
                        float y=fminf(7.f,fmaxf(-7.f,__bfloat162float(__float2bfloat16_rn(b))));
                        return x*(1.f/(1.f+__expf(-1.702f*x)))*(y+1.f);
                    };
                    size_t row=tile*Rows+m0+i*16+lane/4+z*4;
                    int col=panel*64+n0/2+j*8+(lane&3)*2;
                    auto p=out+row*2048+col;
                    *reinterpret_cast<__nv_bfloat162*>(p)=__floats2bfloat162_rn(
                        f(value(i,j,z),value(i,j+4,z)),f(value(i,j,z+1),value(i,j+4,z+1)));
                }
            }
        }
    }else{
    // Swizzle by row so each group of eight rows touches all 32 banks.
    #pragma unroll
    for(int i=0;i<4;i++){
        #pragma unroll
        for(int j=0;j<8;j++){
            int row=m0+i*16+lane/4;
            int col=(n0+j*8+(lane&3)*2)^((row&7)<<3);
            auto p=shared+row*128+col;
            *reinterpret_cast<__nv_bfloat162*>(p)=__floats2bfloat162_rn(value(i,j,0),value(i,j,1));
            *reinterpret_cast<__nv_bfloat162*>(p+8*128)=__floats2bfloat162_rn(value(i,j,2),value(i,j,3));
        }
    }
    __syncthreads();
    #pragma unroll
    for(int i=0;i<16;++i){
        int row=threadIdx.x/16+i*8,col=(threadIdx.x&15)*8;
        auto src=shared+row*128+(col^((row&7)<<3));
        auto target=out+(size_t(tile)*Rows+row)*N+panel*128+col;
        *reinterpret_cast<uint4*>(target)=*reinterpret_cast<uint4*>(src);
    }
    }
}
} // namespace tensorcore
