#pragma once
#include "network.hpp"
#ifdef ATOMIC_CUDA
#include "transfers.hpp"
#include <c10/cuda/CUDAException.h>
#endif
#include <chrono>
struct Bank {
    T q,rel,scale,book,signs;
    int bits()const {
        if(signs.defined()){
            require(signs.sizes()==q.sizes()&&q.scalar_type()==at::kByte&&signs.scalar_type()==at::kByte&&
                    book.sizes()==at::IntArrayRef({256,8})&&rel.scalar_type()==at::kFloat8_e4m3fn,"invalid E8P layout");
            return 2;
        }
        auto k=16*rel.size(-1);
        auto b=int(q.size(-1)*8/k);
        require((b==1||b==3||b==4)&&q.size(-1)*8==k*b&&book.numel()==(1<<b),"invalid expert packing");
        return b;
    }
    void validate(int e,int rows,int width) const {
        auto b=bits();
        require(q.sizes()==at::IntArrayRef({e,rows,b==2?width/8:width*b/8})&&q.element_size()==1
                &&rel.sizes()==at::IntArrayRef({e,rows,width/(b==2?64:16)})&&rel.element_size()==1
                &&scale.sizes()==at::IntArrayRef({e,rows})&&scale.scalar_type()==F32&&book.scalar_type()==F32,
                "invalid expert shapes");
    }
    T reference(int expert)const{
        if(signs.defined()){
            auto idx=q[expert],sg=signs[expert];
            auto val=book.index_select(0,idx.flatten().to(at::kLong)).view({idx.size(0),idx.size(1),8});
            auto shifts=at::arange(8,sg.options());
            auto mask=at::bitwise_and(at::bitwise_right_shift(sg.unsqueeze(-1),shifts),1).to(at::kBool);
            auto scale64=rel[expert].to(F32)*scale[expert].unsqueeze(1);
            return (at::where(mask,-val,val).view({idx.size(0),-1,64})*scale64.unsqueeze(2)).flatten(1).to(BF);
        }
        return (ungrid(q[expert],rel[expert],book).to(F32)*scale[expert].unsqueeze(1)).to(BF);
    }
};
struct Pair {
    Bank gu,dn;
#ifdef ATOMIC_CUDA
    direct::Ticket ticket;
    direct::Payload payload(const Model& model)const{
        direct::Payload data;
        auto put=[&](int i,const T& t){
            require(t.is_contiguous()&&t.is_cpu(),"expert field is not contiguous host data");
            uintptr_t a=reinterpret_cast<uintptr_t>(t.data_ptr());
            for(auto& entry:model.files){
                auto& map=*entry.second;
                auto base=reinterpret_cast<uintptr_t>(map.base);
                if(a>=base && a-base<map.size && t.nbytes()<=map.size-(a-base)){
                    data.add(i,t.data_ptr(),t.nbytes(),map.direct_fd,a-base);
                    return;
                }
            }
            throw std::runtime_error("unmapped expert field");
        };
        put(0,gu.q);put(1,gu.rel);put(2,gu.scale);put(3,gu.book);
        put(4,dn.q);put(5,dn.rel);put(6,dn.scale);put(7,dn.book);
        if(gu.signs.defined()){put(8,gu.signs);put(9,dn.signs);}
        return data;
    }
#endif
};
static Pair head_slice(const Layer& layer,int a){
    auto one=[&](string name){
        auto prefix=layer.prefix+"mlp.moe_mlp."+name+".";
        int e=layer.s.E;
        auto get=[&](string k){return layer.model.get(prefix+k).narrow(0,a*e,e);};
        bool e8=layer.model.has(prefix+"weight_idx");
        Bank b{get(e8?"weight_idx":"weight"),get("weight_s_rel"),get("weight_s_channel"),
               layer.model.get(prefix+(e8?"weight_codebook_e8p":"weight_codebook")),e8?get("weight_signs"):T()};
        bool gu=name=="W_gate_up";
        b.validate(e,gu?2*layer.s.F:layer.s.K,gu?layer.s.K:layer.s.F);
        return b;
    };
    auto p=Pair{one("W_gate_up"),one("W_down")};
    require(p.gu.bits()==p.dn.bits(),"mixed expert pair");
    return p;
}
struct Stager {
    // One active input and one look-ahead. Store a full head for every clip in this batch.
    at::Device dev;
    size_t gpu_limit,host_limit;
    T scratch;
    double cpu_wait_s=0.;
    size_t copied=0;
#ifdef ATOMIC_CUDA
    direct::Transport pipe;
    struct Span {cudaEvent_t a,b,c;};
    vector<Span> times;
    bool profile=false;
    void stamp(cudaEvent_t& event){
        C10_CUDA_CHECK(cudaEventCreate(&event));
        C10_CUDA_CHECK(cudaEventRecord(event,c10::cuda::getCurrentCUDAStream(dev.index()).stream()));
    }
#endif
    void start_step(int step){
        cpu_wait_s=0.;copied=0;
#ifdef ATOMIC_CUDA
        pipe.direct_bytes=0;profile=step==1||step==2;
#endif
    }
    JSON stats(){
        JSON out={{"cpu_future_wait_s",cpu_wait_s},{"host_to_device_bytes",copied}};
#ifdef ATOMIC_CUDA
        out["direct_io_bytes"]=pipe.direct_bytes;out["pinned_heads"]=pipe.pinned_heads;
        if(!times.empty()){
            double waiting=0,compute=0;
            for(auto& t:times){
                float a,b;
                C10_CUDA_CHECK(cudaEventElapsedTime(&a,t.a,t.b));
                C10_CUDA_CHECK(cudaEventElapsedTime(&b,t.b,t.c));
                waiting+=a;compute+=b;
                cudaEventDestroy(t.a);cudaEventDestroy(t.b);cudaEventDestroy(t.c);
            }
            out["cuda_wait_s"]=waiting/1000.;out["cuda_experts_s"]=compute/1000.;out["timed_heads"]=times.size();
            times.clear();
        }
#endif
        return out;
    }
    explicit Stager(at::Device d,size_t gpu,size_t host):dev(d),gpu_limit(gpu),host_limit(host){}
    size_t gpu_heads()const{
#ifdef ATOMIC_CUDA
        return pipe.resident.size();
#else
        return 0;
#endif
    }
    size_t ram_heads()const{
#ifdef ATOMIC_CUDA
        return pipe.cached.size();
#else
        return 0;
#endif
    }
    std::future<Pair> next(const Layer& layer,int a){
        auto p=head_slice(layer,a);
#ifdef ATOMIC_CUDA
        auto key=layer.prefix+std::to_string(a);
        auto cached=pipe.resident.find(key);
        if(cached!=pipe.resident.end()){
            p.ticket={cached->second,nullptr,0};
        }else{
            auto payload=p.payload(layer.model);
            if(!pipe.stride){
                pipe.init(payload.stride,gpu_limit,host_limit);
                if(const auto* stripe=std::getenv("ATOMIC_STRIPE");stripe && !std::strcmp(stripe,"1")){
                    vector<string> layers;
                    for(int i=0;i<layer.s.L;++i){
                        string base="block.layers."+std::to_string(i)+".";
                        if(layer.model.has(base+"mlp.moe_mlp.W_gate_up.weight_s_channel") ||
                           layer.model.has(base+"mlp.moe_mlp.W_gate_up.weight"))layers.push_back(base);
                    }
                    pipe.distribute(layers,layer.s.A);
                }
            }
            string following;
            direct::Payload next_payload;
            if(pipe.lookahead && a+1<layer.s.A){
                following=layer.prefix+std::to_string(a+1);
                if(!pipe.resident.count(following) && !pipe.cached.count(following))
                    next_payload=head_slice(layer,a+1).payload(layer.model);
            }
            return std::async(std::launch::async,[this,p,key,payload,following,next_payload]()mutable{
                p.ticket=pipe.stage(key,payload,following,next_payload);
                return p;
            });
        }
#endif
        return std::async(std::launch::deferred,[p](){return p;});
    }
    T head(const Layer& l,T x,T ids,T prob,const Pair& p){
        const auto& s=l.s;
        int n=x.size(0);
        auto y=at::empty_like(x);
        require(x.is_contiguous()&&ids.is_contiguous()&&prob.is_contiguous()&&x.scalar_type()==BF
                &&ids.scalar_type()==at::kLong&&prob.scalar_type()==F32,"invalid head input");
#ifdef ATOMIC_CUDA
        if(dev.is_cuda()){
            require(s.K==512&&s.E==256&&s.F==2048&&n<=125000,"invalid CUDA head shape");
            i64 bytes=atomic_workspace_for(n,p.gu.bits());
            if(!scratch.defined()||scratch.numel()<bytes)scratch=at::empty({bytes},x.options().dtype(at::kByte));
            auto stream=c10::cuda::getCurrentCUDAStream(dev.index()).stream();
            const auto& d=p.ticket.device.fields;
            int rc=atomic_experts(n,p.gu.bits(),x.data_ptr(),ids.data_ptr(),prob.data_ptr(),
                  d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7],
                  scratch.data_ptr(),scratch.nbytes(),y.data_ptr(),stream,d[8],d[9]);
            require(rc==0,"native expert kernel failed: "+string(cudaGetErrorString((cudaError_t)rc)));
            return y;
        }
#endif
        auto xr=rotate(x,l.h);
        auto all=at::empty({n*8,s.K},x.options());
        for(int e=0;e<s.E;e++){
            auto flat=at::nonzero(ids.reshape({-1})==e).flatten();
            if(flat.numel()==0)continue;
            auto tokens=at::floor_divide(flat,8);
            auto gu=at::mm(xr.index_select(0,tokens),p.gu.reference(e).t());
            auto z=rotate(swiglu(gu),l.h);
            all.index_copy_(0,flat,at::mm(z,p.dn.reference(e).t()));
        }
        return (all.view({n,8,s.K}).to(F32)*prob.unsqueeze(-1)).sum(1).to(BF);
    }
    T routed(Layer& l,const vector<T>& heads,std::future<Pair> pending) {
        const auto& s=l.s;
        auto x=at::cat(heads,0).view({-1,s.A,s.K}).transpose(0,1).contiguous();
        auto gate=l.get("mlp.moe_mlp.router.weight").view({s.A,s.E,s.K});
        auto bias=l.get("mlp.moe_mlp.router.expert_bias").view({s.A,1,s.E});
        if(!pending.valid())pending=next(l,0);
        // Keep only one head's FP32 score matrix live at a time.
        for(int a=0;a<s.A;++a){
            auto probs=at::sigmoid(at::mm(x[a].to(F32),gate[a].t()));
            auto ids=std::get<1>((probs+bias[a]).topk(8,-1,true,true)).contiguous();
            auto selected=probs.gather(1,ids);
            auto pr=(selected/selected.sum(1,true).clamp_min(1e-12)*5.16).contiguous();
#ifdef ATOMIC_CUDA
            if(profile){times.emplace_back();stamp(times.back().a);}
#endif
            auto before=std::chrono::steady_clock::now();
            auto w=pending.get();
            cpu_wait_s+=std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count();
            if(a+1<s.A)pending=next(l,a+1);
#ifdef ATOMIC_CUDA
            auto main=c10::cuda::getCurrentCUDAStream(dev.index()).stream();
            copied+=w.ticket.transferred;
            w.ticket.acquire(main);
            if(profile)stamp(times.back().b);
#endif
            x[a].copy_(head(l,x[a],ids,pr,w));
#ifdef ATOMIC_CUDA
            w.ticket.release(main);
            if(profile)stamp(times.back().c);
#endif
        }
        return x.transpose(0,1).contiguous().view({-1,s.A*s.K});
    }
};
