#pragma once
#include "storage.hpp"

// Activation-space LoRA. The original ConvRot/E8P banks are never rewritten.
struct Adapter {
    struct Entry { T a,b; double scale; };
    std::map<string,Entry> pairs;
    void load(const fs::path& path,at::Device dev,double strength){
        Mapping data(path);
        auto info=data.meta.value("__metadata__",JSON::object());
        for(auto& item:data.meta.items()){
            const auto& name=item.key();
            if(!name.ends_with(".lora_A"))continue;
            string prefix=name.substr(0,name.size()-7);
            require(prefix.starts_with("block.layers."),"unexpected adapter key");
            auto a=data.tensor(name),b=data.tensor(prefix+".lora_B");
            require((a.dim()==2||a.dim()==3)&&a.dim()==b.dim()&&a.size(-2)==b.size(-1)
                    &&(a.dim()==2||(a.size(0)==3&&b.size(0)==3)),"invalid adapter at "+prefix);
            double alpha=a.size(-2);
            if(info.contains("lora_alpha"))alpha=std::stod(info.at("lora_alpha").get<string>());
            if(data.meta.contains(prefix+".alpha"))alpha=data.tensor(prefix+".alpha").item<float>();
            require(std::isfinite(alpha)&&std::isfinite(strength),"non-finite LoRA scale");
            auto take=[&](const T& v){return v.to(dev,BF,false,true);};
            pairs.emplace(prefix,Entry{take(a),take(b),strength*alpha/a.size(-2)});
        }
        require(!pairs.empty(),"no LoRA matrices found");
    }
    void add(const string& prefix,T target,const T& x,const vector<i64>& sizes,bool multi) const {
        auto it=pairs.find(prefix);
        if(it==pairs.end())return;
        auto& e=it->second;
        require((e.a.dim()==3)==multi && x.size(1)==e.a.size(-1)
                && target.size(1)==e.b.size(-2),"LoRA modality or width mismatch at "+prefix);
        i64 start=0;
        for(int i=0;i<(multi?3:1);++i){
            auto a=multi?e.a[i]:e.a;
            auto b=multi?e.b[i]:e.b;
            auto n=multi?sizes[i]:x.size(0);
            if(n){
                auto h=at::mm(x.narrow(0,start,n).to(BF),a.t());
                target.narrow(0,start,n).add_((at::mm(h,b.t())*e.scale).to(target.scalar_type()));
            }
            start+=n;
        }
    }
};
