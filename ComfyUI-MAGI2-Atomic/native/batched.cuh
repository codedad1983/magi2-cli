// Uniform subproblems grouped on the GPU. Each expert gets its own span of
// aligned rows. The last unused tiles read expert 0 and zero inputs.
#include <cublas_v2.h>
#include <algorithm>
#include <cstring>
#include <cstdlib>
namespace batched {
#ifndef ATOMIC_TILE_SIZE
#define ATOMIC_TILE_SIZE 128
#endif
constexpr int T=ATOMIC_TILE_SIZE;
static_assert(T==128||T==256||T==512);
inline bool use_mma(){
    const char* mode=std::getenv("ATOMIC_GEMM");
    return mode && !std::strcmp(mode,"mma") && T==128;
}
inline bool use_int8(int bits){
    auto flag=std::getenv("ATOMIC_INT8_EXPERTS");
    return (bits==3||bits==4) && use_mma() && flag && !std::strcmp(flag,"1");
}
struct Layout {
    int tiles,m;
    size_t phase_a,phase_b,bytes;
    explicit Layout(int n,bool i8=false){
        tiles=(8*n+255*T+T-1)/T;
        m=tiles*T;
        // First phase: gate weights, rotated input, sorted input. Second: hidden.
        phase_a=std::max(256ull*4096*512+512ull*(m+n),2048ull*m);
        // MMA applies SwiGLU in registers. cuBLAS stores both intermediate halves.
        // After the Hadamard this same region holds down weights and the output.
        phase_b=std::max((use_mma()?2048ull:4096ull)*m,256ull*512*2048+512ull*m);
        if(i8){
            // Sizes in units of 16 bits. Gate/up uses packed INT8 weights,
            // BF16 rotation, two INT8 inputs and two FP32 scale vectors.
            // Reuse it for INT8 hidden rows and their FP32 scales. Phase B
            // stores BF16 activations, then INT8 down weights + BF16 outputs.
            size_t gate=256ull*4096*256 + 768ull*n + 256ull*m + 2ull*(m+n);
            size_t hidden=1026ull*m;
            phase_a=(std::max(gate,hidden)+7)&~size_t(7);
            phase_b=std::max(2048ull*m,256ull*512*1024+512ull*m);
        }
        bytes=(phase_a+phase_b)*sizeof(B)+3*tiles*sizeof(B*)+(257+tiles+m+n*8)*sizeof(int);
    }
};
__global__ void pointers(const int* table,int tiles,const B* x,const B* w,B* y,B** a,B** b,B** c,int k,int n){
    int tile=blockIdx.x*blockDim.x+threadIdx.x;
    if(tile<tiles){
        a[tile]=(B*)w+size_t(table[tile])*n*k;
        b[tile]=(B*)x+size_t(tile)*T*k;
        c[tile]=y+size_t(tile)*T*n;
    }
}
struct Handle {
    cublasHandle_t h=nullptr;
    Handle(){
        if(cublasCreate(&h)==CUBLAS_STATUS_SUCCESS)
            cublasSetMathMode(h,CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION);
    }
    ~Handle(){if(h)cublasDestroy(h);}
};
static bool gemm(const int* table,int tiles,const B* x,const B* w,B* y,B** addr,int k,int n,cudaStream_t stream){
    static thread_local Handle handle;
    if(!handle.h || cublasSetStream(handle.h,stream)!=CUBLAS_STATUS_SUCCESS)return false;
    auto a=addr,b=addr+tiles,c=addr+2*tiles;
    pointers<<<(tiles+255)/256,256,0,stream>>>(table,tiles,x,w,y,a,b,c,k,n);
    float one=1,zero=0;
    return cublasGemmBatchedEx(handle.h,CUBLAS_OP_T,CUBLAS_OP_N,n,T,k,&one,
        (const void*const*)a,CUDA_R_16BF,k,(const void*const*)b,CUDA_R_16BF,k,&zero,
        (void*const*)c,CUDA_R_16BF,n,tiles,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT)==CUBLAS_STATUS_SUCCESS;
}
}  // namespace batched
