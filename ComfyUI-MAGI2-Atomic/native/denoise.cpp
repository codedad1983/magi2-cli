// Atomic MAGI-2. Standalone text-conditioned T2V denoising with C++ ATen and CUDA.
// Adapted from the Sand AI inference implementation and alisson-anjos's streaming backend.
// Copyright © 2026 SANDAI PTE. LIMITED. All rights reserved. See ../LICENSE and ../NOTICE.
#include "experts.hpp"
#include <chrono>
#include <iomanip>
#include <cstring>

static double now(){
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}
static void sync_device(){
#ifdef ATOMIC_CUDA
    auto error=cudaDeviceSynchronize();
    require(error==cudaSuccess,cudaGetErrorString(error));
#endif
}
static uint64_t disk_bytes(){
    std::ifstream f("/proc/self/io");string name;uint64_t v;
    while(f>>name>>v)if(name=="read_bytes:")return v;
    return 0;
}
static void report(JSON j){
#ifdef ATOMIC_CUDA
    size_t free=0,all=0;
    if(cudaMemGetInfo(&free,&all)==cudaSuccess)j["used_gib"]=double(all-free)/1073741824;
#endif
    std::cout<<j.dump()<<std::endl;
}
static string fingerprint(const T& t){
    auto d=t.contiguous();
    unsigned char hash[32];SHA256((const unsigned char*)d.data_ptr(),d.nbytes(),hash);
    std::ostringstream s;
    for(unsigned char b:hash)s<<std::hex<<std::setfill('0')<<std::setw(2)<<int(b);
    return s.str();
}
struct Clip {
    string initial_v,initial_a;
    int t,h,w,a,v;
    vector<i64> sizes;
    T text,video,audio,features,state;
    Clip(const Shape& s,at::Device d,T embed,int width,int height,double fps,double seconds,uint64_t seed) {
        h=height/16;w=width/16;
        int tail=fps==25.;
        t=std::max(1,int(std::ceil((seconds*fps-1-tail-1.e-6)/4))+1);
        a=std::max(1,int(std::ceil((1+4*(t-1)+tail)/fps*44100./1024.)));
        v=t*h*w;
        require(embed.dim()==2 && embed.size(0)>1 && embed.size(0)<32768,"invalid prompt embedding");
        text=embed.to(d).to(F32);
        sizes={v,a,text.size(0)};
        auto nv=noise({1,48,t,h,w},seed,"base_video");initial_v=fingerprint(nv);video=nv[0].to(d);
        auto na=noise({1,a,64},seed,"base_audio");initial_a=fingerprint(na);audio=na[0].to(d);
        const double seconds_span=std::max((1+4*(t-1))/fps,a/43.066);
        auto coords=at::zeros({v+a+text.size(0),4},F32);
        auto c=coords.accessor<float,2>();
        for(int i=0;i<v;i++){
            int frame=i/(h*w);
            c[i][1]=frame==0?0:float(5.*(1./fps+(seconds_span-1./fps)*(frame-.5)/(t-1)));
            c[i][2]=i/w%h-(h-1)*.5f;c[i][3]=i%w-(w-1)*.5f;
        }
        for(int i=0;i<a;i++){c[i+v][0]=1;c[i+v][1]=float(5.*(i+.5)*seconds_span/a);}
        for(int i=0;i<text.size(0);i++)c[i+v+a][0]=i+2;
        int nb=s.C/s.H/8;
        auto bands=at::reciprocal(at::pow(10000.,at::arange(nb,F32)/nb));
        auto pos=coords.to(d).unsqueeze(2)*bands.to(d);
        features=at::cat({pos.sin(),pos.cos()},1).flatten(1);
    }
    void start(const Shape& s,const std::map<string,T>& adapters,float tv,float ta){
        auto x=at::empty({v+a+text.size(0),s.C*4},video.options().dtype(BF));
        int begin=0;
        auto project=[&](string name,T rows) {
            auto key="pre_adapter."+name+"_embedder.";
            for(i64 j=0;j<rows.size(0);j+=2048){
                i64 len=std::min<i64>(2048,rows.size(0)-j);
                x.narrow(0,begin+j,len).copy_(at::linear(rows.narrow(0,j,len),adapters.at(key+"weight"),adapters.at(key+"bias")));
            }
            begin+=rows.size(0);
        };
        project("video",video.flatten(1).t());project("audio",audio);project("text",text);
        auto timestamps=at::zeros({x.size(0)},video.options());
        timestamps.narrow(0,0,v).fill_(tv);timestamps.narrow(0,v,a).fill_(ta);
        auto freqs=at::exp(-std::log(10000.)*at::arange(32,video.options())/32.);
        auto arg=timestamps.unsqueeze(1)*1000.f*freqs;
        x.narrow(1,0,64).copy_(at::cat({arg.cos(),arg.sin()},1));
        state=x.view({-1,4,s.C});
    }
    void advance(const std::map<string,T>& adapters,float dv,float da){
        auto project=[&](string name,int begin,int n) {
            auto weight=adapters.at("post_adapter.final_linear_"+name+".weight");
            auto y=at::empty({n,weight.size(0)},video.options());
            for(int j=0;j<n;j+=2048){
                int len=std::min(2048,n-j);
                y.narrow(0,j,len).copy_(at::mm(rms_base(state.narrow(0,j+begin,len).flatten(1)),weight.t()));
            }
            return y;
        };
        video=video-project("video",0,v).t().reshape_as(video)*dv;
        audio=audio-project("audio",v,a)*da;
        state=T();
    }
};
static void layer_step(Layer& l,vector<Clip>& clips,Stager& store){
    // A layer's expert weights are independent of its attention activations.
    std::future<Pair> pending;
    if(!l.dense && !std::getenv("ATOMIC_LATE_READ"))pending=store.next(l,0);
    vector<Layer::Pre> saved;
    vector<T> heads,inputs;
    for(auto& c:clips){
        auto& z=c.sizes;
        sections.mark(l.dense?"dense_mlp":"split");
        l.attn(c.state,z,c.features);
        sections.mark("attn_finish");
        auto p=l.pre("mhc_mlp",c.state,z);
        T x=l.rms("mlp.pre_norm",p.input,z);
        if(l.dense) {
            auto a=swiglu(l.linear("mlp.gate_up_proj",x,z,l.multi));
            l.post(c.state,p,l.linear("mlp.down_proj",a,z,l.multi));
        } else {
            p.input=T();
            saved.push_back(p);inputs.push_back(x);
            heads.push_back(l.linear("mlp.split_linear",x,z,false));
        }
    }
    sections.mark(l.dense?"dense_mlp":"split");
    if(l.dense)return;
    T result=store.routed(l,heads,std::move(pending));
    sections.mark("routed_inclusive");
    heads.clear();
    int start=0;
    for(size_t b=0;b<clips.size();++b) {
        auto& c=clips[b];auto& z=c.sizes;auto x=inputs[b];
        auto out=l.linear("mlp.merge_linear",result.narrow(0,start,x.size(0)),z,false);
        auto shared=l.linear("mlp.shared_down_proj",swiglu(l.linear("mlp.shared_gate_up_proj",x,z,false)),z,false);
        auto specific=l.linear("mlp.modality_down_proj",swiglu(l.linear("mlp.modality_gate_up_proj",x,z,true)),z,true);
        l.post(c.state,saved[b],out+(shared+specific));
        start+=x.size(0);
    }
    sections.mark("merge_and_shared");
}
int main(int argc,char** argv)try{
    c10::InferenceMode mode;
    int limit=0;
    if(argc>=3 && string(argv[argc-2])=="--probe-steps"){
        limit=std::stoi(argv[argc-1]);
        require(limit==1||limit==2,"probes only support the first one or two steps");
        argc-=2;
    }
    if(argc!=12 && argc!=14){std::cerr<<"magi-denoise MODEL_FILE_OR_DIR CONDITIONING.safetensors OUTPUT.safetensors WIDTH HEIGHT FPS SECONDS STEPS SEED VRAM_CACHE_GiB RAM_CACHE_GiB [LORA.safetensors STRENGTH] [--probe-steps 1|2]\n";return 2;}
    int w=std::stoi(argv[4]),h=std::stoi(argv[5]),steps=std::stoi(argv[8]);
    double fps=std::stod(argv[6]),dur=std::stod(argv[7]),gpu=std::stod(argv[10]),ram=std::stod(argv[11]);
    uint64_t seed=std::stoull(argv[9]);
    require(steps>=1&&steps<=100&&w>=16&&h>=16&&w%16==0&&h%16==0&&w<=2048&&h<=2048&&
            (fps==12.5||fps==25.)&&dur>0&&dur<=30&&gpu>=0&&gpu<=256&&ram>=0&&ram<=4096,"invalid arguments");
    require(!fs::exists(argv[3]),"output already exists");
    auto begin=now();
#ifdef ATOMIC_CUDA
    if(!std::getenv("ATOMIC_GEMM"))setenv("ATOMIC_GEMM","mma",0);
    at::globalContext().setAllowTF32CuBLAS(false);
    at::globalContext().setAllowBF16ReductionCuBLAS(false);
    at::Device dev(at::kCUDA,0);
    require(cudaSetDevice(0)==cudaSuccess,"CUDA device unavailable");
#else
    at::Device dev(at::kCPU);
#endif
    Model model(argv[1]);Shape s(model.config);
    if(dev.is_cpu())require(s.C<=1024,"CPU reference is for compact fixtures only");
    Adapter adapter;
    if(argc==14)adapter.load(argv[12],dev,std::stod(argv[13]));
    Mapping source(argv[2]);
    std::map<string,T> adapters,output;
    for(auto& e:model.index.items())if(!e.key().starts_with("block."))adapters[e.key()]=model.get(e.key()).to(dev).to(F32);
    vector<Clip> clips;
    for(int i=0;i<16&&source.meta.contains(std::to_string(i));i++)
        clips.emplace_back(s,dev,source.tensor(std::to_string(i)),w,h,fps,dur,seed+i);
    require(!clips.empty()&&clips.size()+source.meta.contains("__metadata__")==source.meta.size(),"conditioning keys must be contiguous from 0");
    vector<string> hashes;
    for(auto& c:clips){hashes.push_back(c.initial_v);hashes.push_back(c.initial_a);}
    report({{"event","initial_noise"},{"sha256",hashes}});
    auto had=hadamard(dev);
    Stager store(dev,size_t(gpu*1073741824.),size_t(ram*1073741824.));
    auto schedule=at::linspace(1.,0.,steps+1,F32);
    auto shift=[&](float a){return a*schedule/(1+(a-1)*schedule);};
    auto vt=shift(7),atime=shift(3);
    sync_device();
    report({{"event","start"},{"clips",clips.size()},{"layers",s.L},{"lora_modules",adapter.pairs.size()},{"steps",steps},{"init_s",now()-begin}});
    if(limit)report({{"event","probe_start"},{"limit",limit},{"schedule_steps",steps}});
    for(int i=0;i<(limit?std::min(limit,steps):steps);i++){
        sections.begin(limit>0);
        auto start=now();auto r0=disk_bytes();store.start_step(i+1);
        float tv=vt[i].item<float>(),ta=atime[i].item<float>();
        for(auto& c:clips)c.start(s,adapters,tv,ta);
        for(int j=0;j<s.L;j++){
            Layer layer(model,s,dev,j,had,adapter);
            if(layer.dense && store.scratch.defined())store.scratch=T();
            sections.mark("other");
            layer_step(layer,clips,store);
            if(i==0 && (j<3 || (j+1)%10==0))
                report({{"event","submitted_layer"},{"layer",j+1},{"wall_s",now()-start}});
        }
        for(auto& c:clips)c.advance(adapters,tv-vt[i+1].item<float>(),ta-atime[i+1].item<float>());
        sync_device();
        report({{"event","step"},{"step",i+1},{"seconds",now()-start},{"read_bytes",disk_bytes()-r0},
                {"gpu_heads",store.gpu_heads()},{"ram_heads",store.ram_heads()},{"profile",store.stats()},{"sections",sections.read()}});
    }
    for(size_t i=0;i<clips.size();++i){
        output["video_lats"+std::to_string(i)]=clips[i].video.cpu().contiguous();
        output["audio_lats"+std::to_string(i)]=clips[i].audio.cpu().contiguous();
    }
    write_latents(argv[3],output);
    report({{"event",limit?"probe_done":"done"},{"total_s",now()-begin}});
    return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
