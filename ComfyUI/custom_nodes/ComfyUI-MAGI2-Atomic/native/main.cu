// Standalone CUDA runner for one complete MAGI-2 routed head, including the actual router.
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <nlohmann/json.hpp>
#include <iostream>
#include <fstream>
#include <vector>
#include <cstdint>
#include <random>
#include <stdexcept>
using json=nlohmann::json;
using B=__nv_bfloat16;
using U=unsigned char;
using namespace std;
extern "C" void atomic_set_bench_events(cudaEvent_t*);
extern "C" size_t atomic_workspace_for(int,int);
extern "C" int atomic_experts(int,int,const B*,const int64_t*,const float*,
    const U*,const U*,const float*,const float*,const U*,const U*,const float*,const float*,
    void*,size_t,B*,cudaStream_t,const U*,const U*);

__global__ void router(const B* x,const float* w,const float* bias,int64_t* ids,float* prob) {
    int t=blockIdx.x,e=threadIdx.x;
    __shared__ float s[256],v[256];
    __shared__ int index[256];
    float sum=0;
    for(int k=0;k<512;k++)sum+=__bfloat162float(x[t*512+k])*w[e*512+k];
    s[e]=1.f/(1.f+expf(-sum));
    float b=s[e]+bias[e], norm=0.f;
    for(int r=0;r<8;r++) {
        v[e]=b; index[e]=e;
        __syncthreads();
        for(int st=128;st;st>>=1){
            if(e<st && v[e+st]>v[e]){v[e]=v[e+st];index[e]=index[e+st];}
            __syncthreads();
        }
        int j=index[0];
        if(e==j)b=-1.e35f;
        if(!e){ids[t*8+r]=j; prob[t*8+r]=s[j]; norm+=s[j];}
        __syncthreads();
    }
    if(!e)for(int r=0;r<8;r++)prob[t*8+r]*=5.16f/fmaxf(1.e-12f,norm);
}
static void check(cudaError_t status){if(status!=cudaSuccess)throw runtime_error(cudaGetErrorString(status));}
template<typename T> T* gpu(size_t n) {T* p;check(cudaMalloc(&p,n*sizeof(T)));return p;}
struct File {
    ifstream f;
    size_t off;
    json header;
    File(const char* path):f(path,ios::binary){
        uint64_t n;
        if(!f.read((char*)&n,8)||n>100000000)throw runtime_error("invalid header");
        string buf(n,' ');
        if(!f.read(buf.data(),n))throw runtime_error("short header");
        header=json::parse(buf);off=n+8;
    }
    template<typename T>T* take(const string& key,size_t count,int head,const string& dtype,bool shared=false) {
        const auto& item=header.at(key);
        auto a=item.at("data_offsets").at(0).get<uint64_t>(), b=item.at("data_offsets").at(1).get<uint64_t>();
        auto bytes=count*sizeof(T);
        if(header.contains("__metadata__") && header.at("__metadata__").value("layout","")=="atomic-single-head"){
            if(head!=0)throw runtime_error("fixture is restricted to head zero");
            shared=true;
        }
        if(b<a||b-a!=bytes*(shared?1:16)||item.at("dtype")!=dtype)throw runtime_error("invalid field "+key);
        vector<T> data(count);
        f.seekg(off+a+(shared?0:head*bytes));
        if(!f.read((char*)data.data(),bytes))throw runtime_error("truncated "+key);
        auto dst=gpu<T>(count);check(cudaMemcpy(dst,data.data(),bytes,cudaMemcpyHostToDevice));return dst;
    }
};
template<class T> void save(string name,T* dev,size_t n) {
    vector<T> data(n);check(cudaMemcpy(data.data(),dev,n*sizeof(T),cudaMemcpyDeviceToHost));
    if(!ofstream(name,ios::binary).write((char*)data.data(),data.size()*sizeof(T)))throw runtime_error("output write failed");
}
int main(int argc,char** argv) try {
    if(argc!=8){cerr<<"magi-head SHARD LAYER HEAD TOKENS INPUT.bf16|demo OUTPUT.bf16 REPEATS\n";return 2;}
    int layer=stoi(argv[2]),h=stoi(argv[3]),n=stoi(argv[4]),reps=stoi(argv[7]);
    if(layer<2||layer>37||h<0||h>=16||n<1||n>125000||reps<1||reps>1000)throw runtime_error("invalid dimensions");
    File file(argv[1]);
    string p="block.layers."+to_string(layer)+".mlp.moe_mlp.",gu=p+"W_gate_up.",dn=p+"W_down.";
    bool e8=file.header.contains(gu+"weight_idx");
    int levels=e8?2048:file.header.at(gu+"weight_codebook").at("shape").at(0).get<int>();
    int bits=e8?2:levels==2?1:levels==8?3:levels==16?4:0;
    if(!bits)throw runtime_error("unsupported codebook");
    auto weights=[&](string key,int k,int r) {
        struct Bank {U *q,*sr;float *sc,*cb;U* signs=nullptr;};
        size_t rows=256*r;
        if(e8)return Bank{file.take<U>(key+"weight_idx",rows*k/8,h,"U8"),
            file.take<U>(key+"weight_s_rel",rows*k/64,h,"F8_E4M3"),
            file.take<float>(key+"weight_s_channel",rows,h,"F32"),
            file.take<float>(key+"weight_codebook_e8p",levels,h,"F32",true),
            file.take<U>(key+"weight_signs",rows*k/8,h,"U8")};
        return Bank{file.take<U>(key+"weight",rows*k*bits/8,h,"I8"),
            file.take<U>(key+"weight_s_rel",rows*k/16,h,bits==1?"U8":"F8_E4M3"),
            file.take<float>(key+"weight_s_channel",rows,h,"F32"),
            file.take<float>(key+"weight_codebook",levels,h,"F32",true)};
    };
    auto g=weights(gu,512,4096),d=weights(dn,2048,512);
    auto gate=file.take<float>(p+"router.weight",256*512,h,"F32");
    auto bias=file.take<float>(p+"router.expert_bias",256,h,"F32");
    size_t len=size_t(n)*512;
    vector<B> host(len);
    bool demo=string(argv[5])=="demo";
    if(demo){mt19937 prng(42);normal_distribution<float> dist; for(auto& x:host)x=dist(prng);}
    else {
        ifstream input(argv[5],ios::binary);
        if(!input.read((char*)host.data(),len*2)||input.peek()!=EOF)throw runtime_error("expected N x 512 raw BF16");
    }
    auto x=gpu<B>(len), out=gpu<B>(len);
    check(cudaMemcpy(x,host.data(),len*2,cudaMemcpyHostToDevice));
    auto ids=gpu<int64_t>(n*8);auto prob=gpu<float>(n*8);
    auto bytes=atomic_workspace_for(n,bits);auto scratch=gpu<U>(bytes);
    cudaStream_t stream;check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    bool profile=std::getenv("ATOMIC_PROFILE_HEAD")!=nullptr;
    if(profile && n<4096)throw runtime_error("profiling needs at least 4096 tokens");
    auto route=[&](){router<<<n,256,0,stream>>>(x,gate,bias,ids,prob);};
    if(profile)route();
    auto run=[&](){
        if(!profile)route();
        check((cudaError_t)atomic_experts(n,bits,x,ids,prob,g.q,g.sr,g.sc,g.cb,d.q,d.sr,d.sc,d.cb,scratch,bytes,out,stream,g.signs,d.signs));};
    run();check(cudaStreamSynchronize(stream));
    cudaGraph_t graph;cudaGraphExec_t executable;
    check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));run();
    check(cudaStreamEndCapture(stream,&graph));check(cudaGraphInstantiate(&executable,graph,0));
    check(cudaGraphLaunch(executable,stream));check(cudaStreamSynchronize(stream));
    cudaEvent_t a,b;check(cudaEventCreate(&a));check(cudaEventCreate(&b));
    check(cudaEventRecord(a,stream));
    for(int i=0;i<reps;i++)check(cudaGraphLaunch(executable,stream));
    check(cudaEventRecord(b,stream));check(cudaEventSynchronize(b));
    float ms;check(cudaEventElapsedTime(&ms,a,b));
    json segments;
    if(profile){
        const char* names[]={"slots","rotate_x","gather","decode_gu","gate_up","rotate_h","decode_dn","down","combine"};
        cudaEvent_t events[10];
        for(auto& e:events)check(cudaEventCreate(&e));
        atomic_set_bench_events(events);
        double times[9]={};
        for(int i=0;i<reps;++i){
            run();
            check(cudaEventSynchronize(events[9]));
            for(int j=0;j<9;++j){
                float dt;check(cudaEventElapsedTime(&dt,events[j],events[j+1]));
                times[j]+=dt;
            }
        }
        atomic_set_bench_events(nullptr);
        for(int j=0;j<9;++j)segments[names[j]]=times[j]/reps;
        for(auto& e:events)check(cudaEventDestroy(e));
    }
    string dest=argv[6];
    save(dest,out,len);
    if(demo){save(dest+".x",x,len);save(dest+".ids",ids,n*8);save(dest+".prob",prob,n*8);}
    cout<<json{{"layer",layer},{"head",h},{"tokens",n},{"bits",bits},{"graph_replays",reps},{"ms_per_head",ms/reps},{"includes_router",!profile},{"parts_ms",segments},{"scratch_bytes",bytes},{"demo",demo}}<<endl;
    return 0;
} catch(const exception& e){cerr<<e.what()<<endl;return 1;}
