#pragma once
#include "adapter.hpp"
#include <ATen/ops/_scaled_dot_product_flash_attention.h>
#include <array>
#ifdef ATOMIC_CUDA
#include <cuda_runtime_api.h>
#include <c10/cuda/CUDAStream.h>
extern "C" int atomic_rotate_grid(const void*,const void*,void*,int,int,cudaStream_t);
extern "C" int atomic_rotate(const void*,void*,int,cudaStream_t);
extern "C" int atomic_norm6144(const void*,const void*,void*,int,int,int,int,cudaStream_t);
extern "C" int atomic_qk_rope(const void*,const void*,const void*,const void*,void*,void*,int,int,int,int,cudaStream_t);
extern "C" int atomic_finish_flash(const void*,const void*,const void*,void*,int,int,int,int,cudaStream_t);
extern "C" int atomic_integer_grid(int,int,int,const void*,const void*,const void*,void*,cudaStream_t);
extern "C" int atomic_rms_state(const void*,void*,int,cudaStream_t);
extern "C" int atomic_quant_rows(const void*,void*,void*,int,int,cudaStream_t);
extern "C" int atomic_dequant_rows(const void*,const void*,const void*,void*,int,int,cudaStream_t);
extern "C" int atomic_gated_linear(const void*,void*,int,int,cudaStream_t);
extern "C" int atomic_collapse(const void*,const void*,void*,int,int,cudaStream_t);
extern "C" int atomic_sinkhorn(const void*,void*,int,cudaStream_t);
extern "C" int atomic_residual(void*,const void*,const void*,const void*,int,int,cudaStream_t);
extern "C" size_t atomic_workspace_for(int,int);
extern "C" int atomic_experts(int,int,const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,const void*,void*,size_t,void*,cudaStream_t,const void*,const void*);
#endif

// Timed only by an explicit first-step probe. These are non-overlapping spans
// of the main CUDA stream, so any stalls on the host are visible as well.
struct Sections {
#ifdef ATOMIC_CUDA
    bool on=false;
    vector<std::pair<string,cudaEvent_t>> stamps;
    void mark(const char* name){
        if(!on)return;
        cudaEvent_t e;
        require(cudaEventCreate(&e)==cudaSuccess,"profile event");
        require(cudaEventRecord(e,c10::cuda::getCurrentCUDAStream().stream())==cudaSuccess,"profile record");
        stamps.emplace_back(name,e);
    }
    void begin(bool enabled){on=enabled;mark("start");}
    JSON read(){
        std::map<string,double> totals;
        for(size_t i=1;i<stamps.size();i++){
            float ms=0;
            require(cudaEventElapsedTime(&ms,stamps[i-1].second,stamps[i].second)==cudaSuccess,"profile elapsed");
            totals[stamps[i].first]+=ms/1000.;
        }
        for(auto& e:stamps)cudaEventDestroy(e.second);
        stamps.clear();
        return totals;
    }
#else
    void mark(const char*){}
    void begin(bool){}
    JSON read(){return JSON::object();}
#endif
};
static thread_local Sections sections;
// T2V packs video, audio and text in that order. Attention and MoE never mix clip contexts.
struct Shape {
    int C,H,G,D,L,E,F,A,K;
    Shape(JSON c){
        C=c.at("hidden_size");H=c.at("num_heads_q");G=c.at("num_heads_kv");D=c.at("head_dim");L=c.at("num_layers");
        auto m=c.at("moe_config");
        E=m.at("num_experts");F=m.at("expert_intermediate_size");A=m.at("num_heads");
        K=int(m.at("split_merge_intermediate_size"))/A;
        require(c.at("mhc_config").at("num_stream")==4 && m.at("top_k")==8 && E>=8 &&
                K%256==0 && F%256==0 && C%256==0 && D>=C/H && G>0 && H%G==0 && L>0,"invalid MAGI layout");
    }
};
static T hadamard(at::Device dev) {
    auto h=at::ones({4,4},F32)-at::eye(4,F32).flip({1})*2;
    auto q=at::kron(h,h);
    return (at::kron(q,q)/16).to(dev);
}
static T rotate(const T& x,const T& h){
    require(x.size(-1)%256==0,"invalid rotation width");
    return at::mm(x.reshape({-1,256}),h.to(x.scalar_type())).reshape_as(x);
}
static T swiglu(const T& x){
#ifdef ATOMIC_CUDA
    if(x.is_cuda() && x.scalar_type()==BF && x.dim()==2 && x.size(0)<=65535 && x.is_contiguous()
           && !std::getenv("ATOMIC_NO_GATE")){
        auto y=at::empty({x.size(0),x.size(1)/2},x.options());
        require(!atomic_gated_linear(x.data_ptr(),y.data_ptr(),x.size(0),y.size(1),
                      c10::cuda::getCurrentCUDAStream().stream()),"SwiGLU failed");
        return y;
    }
#endif
    auto t=x.chunk(2,-1);
    auto g=t[0].to(F32).clamp_max(7.);
    return (g*at::sigmoid(g*1.702)*(t[1].to(F32).clamp(-7.,7.)+1)).to(BF);
}
static T rms_base(T x){
#ifdef ATOMIC_CUDA
    if(x.is_cuda() && x.scalar_type()==BF && x.dim()==2 && x.size(1)==24576 && x.is_contiguous()
       && std::getenv("ATOMIC_RMS") && !std::strcmp(std::getenv("ATOMIC_RMS"),"1")){
        auto y=at::empty(x.sizes(),x.options().dtype(F32));
        require(!atomic_rms_state(x.data_ptr(),y.data_ptr(),x.size(0),c10::cuda::getCurrentCUDAStream().stream()),
                "state RMS failed");
        return y;
    }
#endif
    auto y=x.to(F32);
    return y*at::rsqrt(y.square().mean(-1,true)+1e-6);
}
static T ungrid(const T& q,const T& sr,const T& cb){
    // CPU reference and non-expert INT8 projection decoder. Chunk expanded indices for wide layers.
    i64 k=sr.size(-1)*16, bits=q.size(-1)*8/k;
    require((bits==1||bits==3||bits==4)&&k*bits==q.size(-1)*8&&cb.numel()==(1<<bits),"invalid codebook");
    i64 r=q.numel()/q.size(-1);
    auto z=q.view({r,-1});
    auto scales=sr.view({r,-1});
    auto result=at::empty({r,k},q.options().dtype(at::kChar));
#ifdef ATOMIC_CUDA
    if(q.is_cuda() && (bits==3||bits==4) && sr.scalar_type()==at::kFloat8_e4m3fn && k%256==0){
        require(q.is_contiguous()&&q.element_size()==1&&sr.is_contiguous()&&cb.is_contiguous()&&cb.scalar_type()==F32&&
                sr.numel()==r*k/16 && r<=2147483647/k,"invalid ConvRot matrix");
        auto stream=c10::cuda::getCurrentCUDAStream(q.device().index()).stream();
        require(!atomic_integer_grid(k,r,bits,q.data_ptr(),sr.data_ptr(),cb.data_ptr(),result.data_ptr(),stream),"invalid integer grid");
        return result;
    }
#endif
    auto shifts=at::arange(8,q.options().dtype(at::kByte));
    auto expand=[&](T v,int count,int width) {
        return at::bitwise_and(at::bitwise_right_shift(v.unsqueeze(-1),shifts.narrow(0,0,count)*width),(1<<width)-1).flatten(1);
    };
    for(i64 start=0;start<r;start+=std::max<i64>(1,8388608/k)){
        auto n=std::min<i64>(r-start,std::max<i64>(1,8388608/k));
        auto b=z.narrow(0,start,n).to(at::kByte);
        T code;
        if(bits==3)code=expand(b.narrow(1,0,k/4),4,2)+expand(b.narrow(1,k/4,k/8),8,1)*4;
        else if(bits==4)code=expand(b,2,4);
        else code=expand(b,8,1);
        auto val=cb.view({-1}).index_select(0,code.flatten().to(at::kLong)).view({n,k/16,16});
        auto w=(val*scales.narrow(0,start,n).to(F32).unsqueeze(-1)).round().clamp(-127,127);
        result.narrow(0,start,n).copy_(w.view({n,k}));
    }
    return result;
}
struct Projection {
    T rows,scale;
    mutable std::array<T,3> dequant;
    T apply(T x,const vector<i64>& sizes,bool multi,const T& h) const {
        i64 n=rows.size(0)/(multi?3:1), start=0;
        auto out=at::empty({x.size(0),n},x.options());
        for(int i=0;i<3;i++){
            i64 len=sizes[i];
            if(!len)continue;
            i64 off=multi?i*n:0;
            auto w=rows.narrow(0,off,n);
            auto v=x.narrow(0,start,len);
            auto target=out.narrow(0,start,len);
            if(!scale.defined())target.copy_(at::mm(v.to(w.scalar_type()),w.t()));
            else {
                auto sc=scale.narrow(0,off,n);
                if(i==0){
                    T xr;
#ifdef ATOMIC_CUDA
                    if(std::getenv("ATOMIC_H256") && v.is_cuda() && v.is_contiguous() &&
                        v.scalar_type()==BF && v.size(1)%256==0 && v.numel()<=2147483647){
                        xr=at::empty_like(v);
                        require(!atomic_rotate(v.data_ptr(),xr.data_ptr(),int(v.numel()/256),
                                    c10::cuda::getCurrentCUDAStream().stream()),"projection rotation failed");
                    }else
#endif
                    xr=rotate(v,h);
#ifdef ATOMIC_CUDA
                    if(xr.is_cuda() && len>=16 && len%8==0 && len<=65535 && xr.is_contiguous()
                       && xr.scalar_type()==BF && sc.scalar_type()==F32 && target.scalar_type()==BF
                       && sc.is_contiguous() && target.is_contiguous() && !std::getenv("ATOMIC_NO_INT8")){
                        auto stream=c10::cuda::getCurrentCUDAStream().stream();
                        auto sx=at::empty({len,1},xr.options().dtype(F32));
                        auto x8=at::empty_like(xr,xr.options().dtype(at::kChar));
                        require(!atomic_quant_rows(xr.data_ptr(),x8.data_ptr(),sx.data_ptr(),len,xr.size(1),stream),
                                "activation quantization failed");
                        auto y=at::_int_mm(x8,w.t());
                        require(y.is_contiguous() && y.scalar_type()==at::kInt &&
                            !atomic_dequant_rows(y.data_ptr(),sx.data_ptr(),sc.data_ptr(),target.data_ptr(),len,n,stream),
                            "activation epilogue failed");
                        start+=len;
                        continue;
                    }
#endif
                    auto sx=(xr.abs().amax(-1,true).to(F32)/127.).clamp_min(1e-30);
                    auto x8=(xr.to(F32)/sx).round().clamp(-127,127).to(at::kChar);
                    if(x.is_cuda() && len>=16 && len%8==0){
                        auto y=at::_int_mm(x8,w.t());
                        target.copy_(y.to(F32)*sx*sc);
                    } else target.copy_(at::mm(x8.to(F32),w.t().to(F32))*sx*sc);
                } else {
                    auto& wbf=dequant[multi?i:0];
                    if(!wbf.defined()){
#ifdef ATOMIC_CUDA
                        if(std::getenv("ATOMIC_PROJ") && w.is_cuda() && w.is_contiguous() && sc.is_contiguous() &&
                           w.scalar_type()==at::kChar && sc.scalar_type()==F32 && w.size(1)%256==0 && w.numel()<=2147483647){
                            wbf=at::empty_like(w,w.options().dtype(BF));
                            require(!atomic_rotate_grid(w.data_ptr(),sc.data_ptr(),wbf.data_ptr(),n,w.size(1),
                                c10::cuda::getCurrentCUDAStream().stream()),"channel rotation failed");
                        }else
#endif
                        wbf=rotate(w.to(F32)*sc.unsqueeze(1),h).to(BF);
                    }
                    target.copy_(at::mm(v.to(BF),wbf.t()));
                }
            }
            start+=len;
        }
        require(start==x.size(0),"invalid modality layout");
        return out;
    }
};
struct Layer {
    const Model& model;
    const Adapter& adapter;
    const Shape& s;
    at::Device dev;
    string prefix;
    bool dense,multi;
    T h;
    std::map<string,T> values;
    std::map<string,Projection> weights;
    Layer(const Model& m,const Shape& cfg,at::Device d,int id,T h,const Adapter& a):model(m),adapter(a),s(cfg),dev(d),prefix("block.layers."+std::to_string(id)+"."),h(h){
        dense=!model.has(prefix+"mlp.moe_mlp.W_gate_up.weight_s_channel") && !model.has(prefix+"mlp.moe_mlp.W_gate_up.weight");
        multi=model.get(prefix+"attention.pre_norm.weight").numel()>s.C;
    }
    T get(const string& name){
        if(!values.count(name))values[name]=model.get(prefix+name).to(dev);
        return values.at(name);
    }
    T linear(const string& name,T x,const vector<i64>& sizes,bool grouped){
        if(!weights.count(name)){
            string p=prefix+name+".";
            T w=model.get(p+"weight").to(dev), sc;
            if(model.has(p+"weight_s_rel")){
                auto rel=model.get(p+"weight_s_rel").to(dev);
                auto book=model.get(p+"weight_codebook").to(dev);
                sc=model.get(p+"weight_s_channel").to(dev);
                w=ungrid(w,rel,book);
            }
            weights[name]={w,sc};
        }
        auto out=weights.at(name).apply(x,sizes,grouped,h);
        if(!adapter.pairs.empty())adapter.add(prefix+name,out,x,sizes,grouped);
        return out;
    }
    T rms(const string& name,T x,const vector<i64>& sizes,at::ScalarType dtype=BF){
        auto w=get(name+".weight").view({-1,x.size(-1)});
        require(w.size(0)==1||w.size(0)==3,"invalid norm width");
#ifdef ATOMIC_CUDA
        if(std::getenv("ATOMIC_NORM") && dtype==BF && x.is_cuda() && x.scalar_type()==BF && x.dim()==2 &&
               x.size(1)==6144 && x.is_contiguous() && w.is_contiguous() && w.scalar_type()==F32){
            auto y=at::empty_like(x);
            require(!atomic_norm6144(x.data_ptr(),w.data_ptr(),y.data_ptr(),x.size(0),sizes[0],sizes[1],w.size(0)==1,
                      c10::cuda::getCurrentCUDAStream().stream()),"branch normalization failed");
            return y;
        }
#endif
        auto z=rms_base(x);i64 start=0;
        for(int i=0;i<3;++i){z.narrow(0,start,sizes[i]).mul_(w[w.size(0)>1?i:0]);start+=sizes[i];}
        return z.to(dtype);
    }
    struct Pre {T post,mix,input;};
    Pre pre(string p,const T& state,const vector<i64>& sizes){
        auto count=state.size(0);
        auto post=at::empty({count,4},state.options()),mix=at::empty({count,4,4},state.options());
        auto x=at::empty({count,s.C},state.options());
        i64 start=0;
        for(int i=0;i<3;i++) {
            for(i64 j=0;j<sizes[i];j+=2048){
                i64 len=std::min<i64>(2048,sizes[i]-j);
                auto v=state.narrow(0,start+j,len);
                vector<i64> local(3);local[i]=len;
                auto a=linear(p+".proj",rms_base(v.flatten(1)),local,multi)+get(p+".bias");
                auto m_out=mix.narrow(0,start+j,len);
#ifdef ATOMIC_CUDA
                if(dev.is_cuda()){
                    auto stream=c10::cuda::getCurrentCUDAStream(dev.index()).stream();
                    require(a.is_contiguous()&&a.scalar_type()==F32&&a.size(1)==24&&
                            !atomic_sinkhorn(a.data_ptr(),m_out.data_ptr(),len,stream),"invalid sinkhorn logits");
                }else
#endif
                {
                auto m=at::softmax(a.narrow(1,8,16).reshape({len,4,4}),-1)+1e-12;
                for(int r=0;r<20;r++){m=m/(m.sum(-2,true)+1e-12);m=m/(m.sum(-1,true)+1e-12);}
                m_out.copy_(m);
                }
                auto gate=at::sigmoid(a.narrow(1,0,4)).to(BF).contiguous();
#ifdef ATOMIC_CUDA
                if(dev.is_cuda() && v.is_contiguous() && v.scalar_type()==BF && !std::getenv("ATOMIC_NO_COLLAPSE")){
                    require(!atomic_collapse(v.data_ptr(),gate.data_ptr(),x.narrow(0,start+j,len).data_ptr(),
                                len,s.C,c10::cuda::getCurrentCUDAStream().stream()),"mHC collapse failed");
                }else
#endif
                x.narrow(0,start+j,len).copy_(at::bmm(gate.to(F32).unsqueeze(1),v.to(F32)).squeeze(1));
                post.narrow(0,start+j,len).copy_(2*at::sigmoid(a.narrow(1,4,4)));

            }
            start+=sizes[i];
        }
        return {post,mix,x};
    }
    void post(T state,const Pre& p,T branch){
#ifdef ATOMIC_CUDA
        if(dev.is_cuda()&&state.size(0)<=65535&&state.is_contiguous()&&branch.is_contiguous()&&branch.scalar_type()==BF){
            auto stream=c10::cuda::getCurrentCUDAStream(dev.index()).stream();
            require(branch.numel()==state.size(0)*s.C&&
                    !atomic_residual(state.data_ptr(),branch.data_ptr(),p.post.data_ptr(),p.mix.data_ptr(),state.size(0),s.C,stream),
                    "invalid residual block");
            return;
        }
#endif
        for(i64 pos=0;pos<state.size(0);pos+=2048) {
            i64 n=std::min<i64>(2048,state.size(0)-pos);
            auto v=state.narrow(0,pos,n);
            auto spread=p.post.narrow(0,pos,n).to(F32).unsqueeze(2)*branch.narrow(0,pos,n).to(F32).unsqueeze(1);
            v.copy_(at::bmm(p.mix.narrow(0,pos,n).to(F32),v.to(F32))+spread);
        }
    }
    T rope(T x,T features){
        i64 r=features.size(1)/2;
        auto sin=features.narrow(1,0,r).unsqueeze(1),cos=features.narrow(1,r,r).unsqueeze(1);
        auto a=x.narrow(2,0,r),b=x.narrow(2,r,r);
        return at::cat({a*cos-b*sin,b*cos+a*sin,x.narrow(2,2*r,s.D-2*r)},2).to(BF);
    }
    void attn(T state,const vector<i64>& sizes,T features){
        auto p=pre("mhc_attn",state,sizes);
        auto x=rms("attention.pre_norm",p.input,sizes);
        sections.mark("attn_pre");
        auto gate=at::sigmoid(linear("attention.linear_g",x.to(F32),sizes,multi));
        auto qkv=linear("attention.linear_qkv",x,sizes,multi).view({-1,s.H+2*s.G,s.D});
        T q,k;
        bool fused_gate=false;
#ifdef ATOMIC_CUDA
        bool magi=x.is_cuda() && s.D==128 && s.H==64 && s.G==8 && features.size(1)==96 &&
             qkv.is_contiguous() && qkv.scalar_type()==BF && features.scalar_type()==F32 &&
             features.is_contiguous() && x.size(0)<=125000;
        fused_gate=magi && gate.scalar_type()==F32 && gate.is_contiguous() && !std::getenv("ATOMIC_NO_SINK_GATE");
        if(magi && std::getenv("ATOMIC_ROPE")){
            auto wq=get("attention.q_norm.weight"),wk=get("attention.k_norm.weight");
            require(wq.scalar_type()==F32 && wk.scalar_type()==F32 && wq.is_contiguous() && wk.is_contiguous() &&
                   wq.numel()==wk.numel() && (wk.numel()==128||wk.numel()==384),"invalid QK RMS weights");
            q=at::empty({x.size(0),64,128},qkv.options());
            k=at::empty({x.size(0),8,128},qkv.options());
            require(!atomic_qk_rope(qkv.data_ptr(),wq.data_ptr(),wk.data_ptr(),features.data_ptr(),q.data_ptr(),
                         k.data_ptr(),sizes[0],sizes[1],wk.numel()==128,x.size(0),c10::cuda::getCurrentCUDAStream().stream()),
                    "QK normalization failed");
        }else
#endif
        {
            q=rope(rms("attention.q_norm",qkv.narrow(1,0,s.H),sizes,F32),features);
            k=rope(rms("attention.k_norm",qkv.narrow(1,s.H,s.G),sizes,F32),features);
        }
        auto v=qkv.narrow(1,s.H+s.G,s.G);
        auto bias=get("attention.sinks");
        int group=s.H/s.G;
        auto out=at::empty(q.sizes(),q.options());
        sections.mark("qkv_rope");
        for(int g=0;g<s.G;g++){
            auto query=q.narrow(1,g*group,group).transpose(0,1).unsqueeze(0);
            auto repeat=[&](const T& a){
                auto view=a.select(1,g).unsqueeze(0).unsqueeze(0).expand({1,group,-1,-1});
                // Keep the expanded head dimension at stride 0. No materialized K/V copies.
                return x.is_cuda() && !std::getenv("ATOMIC_COPY_KV")?view:view.contiguous();
            };
            auto key=repeat(k),val=repeat(v);T y,lse;
            if(x.is_cuda()){
                auto f=at::_scaled_dot_product_flash_attention(query,key,val,0.,false,false);
                y=std::get<0>(f)[0];lse=std::get<1>(f)[0].narrow(-1,0,x.size(0)).to(F32);
            } else {
                auto score=at::matmul(query[0].to(F32),key[0].transpose(-1,-2).to(F32))/std::sqrt(float(s.D));
                lse=at::logsumexp(score,{-1});y=at::matmul(at::softmax(score,-1),val[0].to(F32));
            }
            auto mass=at::sigmoid(lse-bias.narrow(0,g*group,group).unsqueeze(1));
#ifdef ATOMIC_CUDA
            if(fused_gate){
                mass=mass.contiguous();
                require(y.stride(2)==1 && y.stride(0)%8==0 && y.stride(1)%8==0 && y.scalar_type()==BF &&
                      mass.scalar_type()==F32 && mass.numel()==8*x.size(0) &&
                      !atomic_finish_flash(y.data_ptr(),mass.data_ptr(),gate.data_ptr(),out.data_ptr(),
                         x.size(0),y.stride(0),y.stride(1),g*group,c10::cuda::getCurrentCUDAStream().stream()),
                      "flash epilogue failed");
            }else
#endif
            out.narrow(1,g*group,group).copy_((y.to(F32)*mass.unsqueeze(-1)).transpose(0,1));
        }
        sections.mark("flash_sinks");
        if(!fused_gate)out=(out.to(F32)*gate.unsqueeze(2)).to(BF);
        auto projected=linear("attention.linear_proj",out.flatten(1),sizes,multi);
        post(state,p,projected);
    }
};
