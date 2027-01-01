// Direct ConvRot integer-grid reconstruction. One 16-element scale per group.
template<int Bits> __global__ void integer_grid(int k,const U* q,const U* rel,const float* cb,signed char* out){
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    unsigned row=i/k,j=i-row*k;
    auto p=q+size_t(row)*(k*Bits/8);
    unsigned code;
    if constexpr(Bits==3)code=((p[j/4]>>(2*(j%4)))&3) | (((p[k/4+j/8]>>(j%8))&1)<<2);
    else code=(p[j/2]>>(4*(j%2)))&15;
    __nv_fp8_e4m3 mag;mag.__x=rel[i/16];
    out[i]=min(127,max(-127,__float2int_rn(float(mag)*cb[code])));
}
extern "C" int atomic_integer_grid(int k,int rows,int bits,const U* q,const U* rel,const float* cb,signed char* out,cudaStream_t stream){
    if(k<=0||k%256||rows<=0||size_t(rows)*k>2147483647||!q||!rel||!cb||!out)return int(cudaErrorInvalidValue);
    if(bits==3)integer_grid<3><<<k/256*rows,256,0,stream>>>(k,q,rel,cb,out);
    else if(bits==4)integer_grid<4><<<k/256*rows,256,0,stream>>>(k,q,rel,cb,out);
    else return int(cudaErrorInvalidValue);
    return int(cudaGetLastError());
}

// Four streams per MAGI-2 token. Keep the 4x4 residual transport in registers.
// Use the cancellation-safe max-subtracted softmax before 20 Sinkhorn iterations.
__global__ void sinkhorn(const float* logits,B* result,int rows){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=rows)return;
    const float* p=logits+24*i+8;
    float m[4][4];
    #pragma unroll
    for(int r=0;r<4;r++){
        float hi=fmaxf(fmaxf(p[4*r],p[4*r+1]),fmaxf(p[4*r+2],p[4*r+3]));
        #pragma unroll
        for(int j=0;j<4;j++)m[r][j]=expf(p[4*r+j]-hi);
        float denom=(m[r][0]+m[r][1])+(m[r][2]+m[r][3]);
        #pragma unroll
        for(int j=0;j<4;j++)m[r][j]=m[r][j]/denom+1.e-12f;
    }
    #pragma unroll 2
    for(int s=0;s<20;s++){
        #pragma unroll
        for(int j=0;j<4;j++){
            float denom=(m[0][j]+m[1][j])+(m[2][j]+m[3][j])+1.e-12f;
            #pragma unroll
            for(int r=0;r<4;r++)m[r][j]/=denom;
        }
        #pragma unroll
        for(int r=0;r<4;r++){
            float denom=(m[r][0]+m[r][1])+(m[r][2]+m[r][3])+1.e-12f;
            #pragma unroll
            for(int j=0;j<4;j++)m[r][j]/=denom;
        }
    }
    #pragma unroll
    for(int j=0;j<16;j++)result[16*i+j]=__float2bfloat16_rn(m[j/4][j%4]);
}
__global__ void residual(B* state,const B* branch,const B* post,const B* mix,int channels){
    int row=blockIdx.y,c=blockIdx.x*blockDim.x+threadIdx.x;
    B* y=state+(row*4)*channels+c;
    float x[4];
    #pragma unroll
    for(int j=0;j<4;j++)x[j]=__bfloat162float(y[j*channels]);
    float v=__bfloat162float(branch[row*channels+c]);
    #pragma unroll
    for(int r=0;r<4;r++){
        float sum=0;
        #pragma unroll
        for(int j=0;j<4;j++)sum=__fmaf_rn(__bfloat162float(mix[(row*4+r)*4+j]),x[j],sum);
        y[r*channels]=__float2bfloat16_rn(sum+v*__bfloat162float(post[row*4+r]));
    }
}
extern "C" int atomic_sinkhorn(const float* logits,B* mix,int n,cudaStream_t stream){
    sinkhorn<<<(n+127)/128,128,0,stream>>>(logits,mix,n);
    return int(cudaGetLastError());
}
extern "C" int atomic_residual(B* y,const B* v,const B* post,const B* mix,int n,int c,cudaStream_t stream){
    if(c<=0||c%256||n<=0||n>65535)return int(cudaErrorInvalidValue);
    residual<<<dim3(c/256,n),256,0,stream>>>(y,v,post,mix,c);
    return int(cudaGetLastError());
}

// BF16 -> INT8 per-token normalization and INT32 -> BF16 epilogue for the video branch.
__global__ void quant_rows(const B* x,signed char* y,float* scale,int cols) {
    int t=threadIdx.x;
    size_t i=size_t(blockIdx.x)*cols;
    __shared__ float maxima[8];
    float hi=0;
    for(int j=t;j<cols;j+=256)hi=fmaxf(hi,fabsf(__bfloat162float(x[i+j])));
    for(int delta=16;delta;delta>>=1)hi=fmaxf(hi,__shfl_xor_sync(0xffffffff,hi,delta));
    if((t&31)==0)maxima[t/32]=hi;
    __syncthreads();
    if(t<32){
        float a=t<8?maxima[t]:0.f;
        for(int d=4;d;d>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,d));
        if(t==0)scale[blockIdx.x]=maxima[0]=fmaxf(a*(1.f/127.f),1.e-30f);
    }
    __syncthreads();
    float sx=maxima[0];
    for(int j=t;j<cols;j+=256)
        y[i+j]=max(-127,min(127,__float2int_rn(__bfloat162float(x[i+j])/sx)));
}
__global__ void dequant_rows(const int* dot,const float* sx,const float* sw,B* out,int cols) {
    int row=blockIdx.y,c=blockIdx.x*256+threadIdx.x;
    if(c>=cols)return;
    size_t i=size_t(row)*cols+c;
    out[i]=__float2bfloat16_rn((float(dot[i])*sx[row])*sw[c]);
}
__global__ void gated_linear(const B* gu,B* y,int cols) {
    int row=blockIdx.y,c=blockIdx.x*256+threadIdx.x;
    if(c>=cols)return;
    auto p=gu+size_t(row)*2*cols+c;
    float g=fminf(__bfloat162float(*p),7.f);
    float v=fminf(7.f,fmaxf(-7.f,__bfloat162float(p[cols])));
    y[size_t(row)*cols+c]=__float2bfloat16_rn((g*(1.f/(1.f+expf(-1.702f*g))))*(v+1.f));
}
__global__ void collapse4(const B* x,const B* gates,B* out,int cols) {
    int row=blockIdx.y,c=blockIdx.x*256+threadIdx.x;
    if(c>=cols)return;
    const B* p=x+size_t(row)*4*cols+c;
    float value=0;
    #pragma unroll
    for(int i=0;i<4;i++)value=__fmaf_rn(__bfloat162float(gates[4*row+i]),__bfloat162float(p[i*cols]),value);
    out[size_t(row)*cols+c]=__float2bfloat16_rn(value);
}
extern "C" int atomic_quant_rows(const B* x,signed char* y,float* s,int n,int k,cudaStream_t stream){
    quant_rows<<<n,256,0,stream>>>(x,y,s,k);
    return int(cudaGetLastError());
}
extern "C" int atomic_dequant_rows(const int* x,const float* a,const float* b,B* y,int n,int k,cudaStream_t stream){
    dequant_rows<<<dim3((k+255)/256,n),256,0,stream>>>(x,a,b,y,k);
    return int(cudaGetLastError());
}
extern "C" int atomic_gated_linear(const B* x,B* y,int n,int k,cudaStream_t stream){
    gated_linear<<<dim3((k+255)/256,n),256,0,stream>>>(x,y,k);
    return int(cudaGetLastError());
}
extern "C" int atomic_collapse(const B* x,const B* gate,B* y,int n,int k,cudaStream_t stream){
    collapse4<<<dim3((k+255)/256,n),256,0,stream>>>(x,gate,y,k);
    return int(cudaGetLastError());
}

// One block per row of the four-stream mHC state. Read 48 KiB once. Keep the
// BF16 row in registers until its FP32 RMS is available, then expand for GEMM.
__global__ void rms_state(const uint4* in,float4* out){
    constexpr int width=24576,parts=width/8/256;
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    size_t i=size_t(blockIdx.x)*(width/8)+threadIdx.x;
    __shared__ float sums[8];
    uint4 data[parts];
    auto unpack=[](uint2 a){
        return make_float4(__uint_as_float(a.x<<16),__uint_as_float(a.x&0xffff0000u),
                           __uint_as_float(a.y<<16),__uint_as_float(a.y&0xffff0000u));
    };
    float sum=0;
    #pragma unroll
    for(int j=0;j<parts;j++){
        uint4 q=in[i+j*256];
        data[j]=q;
        auto sq=[](float4 v){return (v.x*v.x+v.y*v.y)+(v.z*v.z+v.w*v.w);};
        sum+=sq(unpack(make_uint2(q.x,q.y)))+sq(unpack(make_uint2(q.z,q.w)));
    }
    #pragma unroll
    for(int delta=16;delta;delta>>=1)sum+=__shfl_xor_sync(0xffffffff,sum,delta);
    if(lane==0)sums[warp]=sum;
    __syncthreads();
    if(warp==0){
        float a=lane<8?sums[lane]:0.f;
        #pragma unroll
        for(int d=4;d;d>>=1)a+=__shfl_xor_sync(0xffffffff,a,d);
        if(lane==0)sums[0]=rsqrtf(a*(1.f/width)+1.e-6f);
    }
    __syncthreads();
    float factor=sums[0];
    auto scale=[factor](float4 u){return make_float4(u.x*factor,u.y*factor,u.z*factor,u.w*factor);};
    #pragma unroll
    for(int j=0;j<parts;j++){
        uint4 q=data[j];
        out[(i+j*256)*2]=scale(unpack(make_uint2(q.x,q.y)));
        out[(i+j*256)*2+1]=scale(unpack(make_uint2(q.z,q.w)));
    }
}
extern "C" int atomic_rms_state(const uint4* in,float4* out,int n,cudaStream_t stream){
    rms_state<<<n,256,0,stream>>>(in,out);
    return int(cudaGetLastError());
}

// Keep both BF16 rounding boundaries used by the original attention sinks
// and projection gate. FlashAttention can return a non-contiguous head axis.
__global__ void finish_flash(const B* y,const float* mass,const float* gate,B* out,
        int n,int head_stride,int token_stride,int start){
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n*8*16)return;
    int row=i>>4,head=row%8, token=row/8, col=(i&15)*8;
    const B* p=y+token*token_stride+head*head_stride+col;
    float m=mass[head*n+token],g=gate[token*64+start+head];
    uint4 data=*reinterpret_cast<const uint4*>(p);
    unsigned pack[4]={data.x,data.y,data.z,data.w};
    #pragma unroll
    for(int j=0;j<4;j++){
        float a=float(__float2bfloat16_rn(__uint_as_float(pack[j]<<16)*m))*g;
        float b=float(__float2bfloat16_rn(__uint_as_float(pack[j]&0xffff0000u)*m))*g;
        asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(pack[j]) : "f"(b),"f"(a));
    }
    *reinterpret_cast<uint4*>(out+(token*64+start+head)*128+col)=make_uint4(pack[0],pack[1],pack[2],pack[3]);
}
extern "C" int atomic_finish_flash(const B* y,const float* mass,const float* gate,B* out,
        int n,int head_stride,int token_stride,int start,cudaStream_t stream){
    finish_flash<<<(n+1)/2,256,0,stream>>>(y,mass,gate,out,n,head_stride,token_stride,start);
    return int(cudaGetLastError());
}

// Each warp handles one 128-channel head. The four rotary bands use 48
// pairs, followed by 32 scalar channels without any position transform.
__global__ void qk_rope(const B* qkv,const float* qnorm,const float* knorm,const float* phases,
        B* q,B* k,int v,int a,int shared,int count){
    int row=(blockIdx.x*blockDim.x+threadIdx.x)/32;
    if(row>=count*72)return;
    int t=row/72,h=row%72,c=threadIdx.x&31;
    const B* p=qkv+(t*80+h)*128;
    int bank=shared?0:(t<v?0:t<v+a?1:2);
    const float* scale=(h<64?qnorm:knorm)+bank*128;
    const float* f=phases+t*96;
    B* y=(h<64?q+(t*64+h)*128:k+(t*8+h-64)*128);
    float x0=float(p[c]),x1=float(p[c+48]),z=float(p[c+96]);
    float x2=c<16?float(p[c+32]):0.f,x3=c<16?float(p[c+80]):0.f;
    float m=((x0*x0+x1*x1)+(x2*x2+x3*x3))+z*z;
    for(int d=16;d;d>>=1)m+=__shfl_xor_sync(0xffffffff,m,d);
    float r=rsqrtf(m*(1.f/128.f)+1.e-6f);
    auto pair=[&](int i,float x,float b){
        float u=(x*r)*scale[i],w=(b*r)*scale[i+48];
        y[i]=__float2bfloat16_rn(__fmul_rn(u,f[i+48])-__fmul_rn(w,f[i]));
        y[i+48]=__float2bfloat16_rn(__fmul_rn(w,f[i+48])+__fmul_rn(u,f[i]));
    };
    pair(c,x0,x1);
    if(c<16)pair(c+32,x2,x3);
    y[c+96]=__float2bfloat16_rn((z*r)*scale[c+96]);
}
extern "C" int atomic_qk_rope(const B* x,const float* qnorm,const float* knorm,const float* phases,B* q,B* k,
        int v,int a,int shared,int n,cudaStream_t stream){
    qk_rope<<<n*9,256,0,stream>>>(x,qnorm,knorm,phases,q,k,v,a,shared,n);
    return int(cudaGetLastError());
}

// Normalize a complete 6144-channel input to the attention or MLP branch.
// One CTA retains the BF16 input locally, applies the modality's FP32 norm
// and stores the final BF16 values without materializing the FP32 matrix.
__global__ void norm6144(const uint4* in,const float* w,uint4* out,int v,int a,int shared){
    int lane=threadIdx.x&31,warp=threadIdx.x>>5,token=blockIdx.x;
    size_t i=size_t(token)*768+threadIdx.x;
    __shared__ float sums[8];
    float x[3][8];
    float sum=0.f;
    #pragma unroll
    for(int j=0;j<3;j++){
        auto q=in[i+j*256];
        unsigned u[]={q.x,q.y,q.z,q.w};
        #pragma unroll
        for(int p=0;p<4;p++){
            float l=__uint_as_float(u[p]<<16),h=__uint_as_float(u[p]&0xffff0000u);
            x[j][2*p]=l;
            x[j][2*p+1]=h;
            sum+=l*l+h*h;
        }
    }
    for(int d=16;d;d>>=1)sum+=__shfl_xor_sync(0xffffffff,sum,d);
    if(!lane)sums[warp]=sum;
    __syncthreads();
    if(!warp){
        float u=lane<8?sums[lane]:0.f;
        for(int d=4;d;d>>=1)u+=__shfl_xor_sync(0xffffffff,u,d);
        if(!lane)sums[0]=rsqrtf(u*(1.f/6144)+1.e-6f);
    }
    __syncthreads();
    float r=sums[0];
    const float* scale=w+(shared?0:token<v?0:token<v+a?6144:12288);
    #pragma unroll
    for(int j=0;j<3;j++){
        unsigned u[4];
        int start=(j*256+threadIdx.x)*8;
        #pragma unroll
        for(int p=0;p<4;p++){
            float l=x[j][p*2]*r*scale[start+p*2],h=x[j][p*2+1]*r*scale[start+p*2+1];
            asm("cvt.rn.bf16x2.f32 %0,%1,%2;" : "=r"(u[p]) : "f"(h),"f"(l));
        }
        out[i+j*256]=make_uint4(u[0],u[1],u[2],u[3]);
    }
}
extern "C" int atomic_norm6144(const uint4* in,const float* w,uint4* out,int n,int v,int a,int shared,cudaStream_t stream){
    norm6144<<<n,256,0,stream>>>(in,w,out,v,a,shared);
    return int(cudaGetLastError());
}
extern "C" int atomic_rotate(const uint2* x,uint2* dst,int groups,cudaStream_t stream){
    atomic_h256<<<(groups+7)/8,128,0,stream>>>(x,dst,groups);
    return int(cudaGetLastError());
}
