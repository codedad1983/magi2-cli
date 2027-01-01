#pragma once
#include <ATen/ATen.h>
#include <ATen/CPUGeneratorImpl.h>
#include <ATen/Parallel.h>
#include <c10/core/InferenceMode.h>
#include <nlohmann/json.hpp>
#include <openssl/sha.h>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#include <filesystem>
#include <iostream>
#include <fstream>
#include <future>
#include <map>
#include <set>
#include <string>
#include <cmath>

using T=at::Tensor;
using JSON=nlohmann::json;
using std::string;
using std::vector;
using i64=int64_t;
namespace fs=std::filesystem;
constexpr auto F32=at::kFloat, BF=at::kBFloat16;
static void require(bool ok,const string& msg){if(!ok)throw std::runtime_error(msg);}
static JSON read_json(const fs::path& path) {
    std::ifstream f(path);require(f.good(),"cannot read "+path.string());return JSON::parse(f);
}
struct Mapping {
    size_t size=0;void* base=MAP_FAILED;
    int direct_fd=-1;
    JSON meta;
    size_t offset=0;
    explicit Mapping(const fs::path& file){
        size=fs::file_size(file);
        require(size>=10,"invalid safetensors length");
        std::ifstream f(file,std::ios::binary);
        uint64_t len=0; f.read((char*)&len,8);
        require(f && len>1 && len<=100000000 && len<=size-8,"invalid header in "+file.string());
        string data(len,' ');f.read(data.data(),len);require(f.good(),"short header");
        offset=8+len;
        meta=JSON::parse(data);
        int fd=open(file.c_str(),O_RDONLY);
        require(fd>=0,"cannot open "+file.string());
        base=mmap(nullptr,size,PROT_READ,MAP_PRIVATE,fd,0);close(fd);
        require(base!=MAP_FAILED,"mmap failed on "+file.string());
#if defined(ATOMIC_CUDA) && defined(__linux__)
        if(!std::getenv("ATOMIC_NO_DIRECT_IO"))
            direct_fd=open(file.c_str(),O_RDONLY|O_DIRECT|O_CLOEXEC);
#endif
    }
    Mapping(const Mapping&)=delete;
    ~Mapping(){if(base!=MAP_FAILED)munmap(base,size);if(direct_fd>=0)close(direct_fd);}
    T tensor(const string& key) const {
        auto& desc=meta.at(key);
        static const std::map<string,at::ScalarType> types={{"U8",at::kByte},{"I8",at::kChar},
            {"F8_E4M3",at::kFloat8_e4m3fn},{"BF16",BF},{"F32",F32},{"F16",at::kHalf}};
        auto dtype=types.at(desc.at("dtype").get<string>());
        auto shape=desc.at("shape").get<vector<i64>>();
        auto offsets=desc.at("data_offsets").get<vector<uint64_t>>();
        require(offsets.size()==2 && offsets[1]>=offsets[0] && offsets[1]<=size-offset,"invalid offsets in "+key);
        uint64_t bytes=c10::elementSize(dtype);
        for(auto n:shape){require(n>0&&uint64_t(n)<=size/bytes,"invalid shape in "+key);bytes*=n;}
        require(bytes==offsets[1]-offsets[0],"tensor length mismatch in "+key);
        return at::from_blob((char*)base+offset+offsets[0],shape,at::TensorOptions().device(at::kCPU).dtype(dtype));
    }
};
struct Model {
    JSON index, config;
    std::map<string,std::unique_ptr<Mapping>> files;
    explicit Model(const fs::path& dir){
        if(fs::is_regular_file(dir)){
            require(dir.extension()==".safetensors","expected a single E8P safetensors file");
            auto name=dir.filename().string();
            auto file=std::make_unique<Mapping>(dir);
            for(auto& e:file->meta.items())if(e.key()!="__metadata__")index[e.key()]=name;
            require(index.contains("block.layers.2.mlp.moe_mlp.W_gate_up.weight_codebook_e8p")
                    &&index.contains("block.layers.39.attention.pre_norm.weight"),"expected MAGI-2 E8P");
            files[name]=std::move(file);
            config=JSON::parse(R"CONFIG({
  "num_layers": 40,
  "hidden_size": 6144,
  "head_dim": 128,
  "num_heads_q": 64,
  "num_heads_kv": 8,
  "video_in_channels": 48,
  "audio_in_channels": 64,
  "text_in_channels": 5120,
  "intermediate_size": 16384,
  "mm_layers": [0, 1, 38, 39],
  "use_multimodal_rope": true,
  "mhc_config": {
    "num_stream": 4
  },
  "moe_config": {
    "num_experts": 256,
    "top_k": 8,
    "route_scale": 5.16,
    "num_heads": 16,
    "moe_layers": [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37],
    "expert_intermediate_size": 2048,
    "shared_expert_intermediate_size": 2048,
    "modality_specific_expert_intermediate_size": 2048,
    "split_merge_intermediate_size": 8192
  }
})CONFIG");
            return;
        }
        index=read_json(dir/"model.safetensors.index.json").at("weight_map");
        config=read_json(dir/"config.json");
        for(auto& e:index.items()){
            auto name=e.value().get<string>();
            require(!name.empty()&&fs::path(name).filename()==name&&fs::path(name).extension()==".safetensors","invalid shard name");
            if(!files.count(name))files[name]=std::make_unique<Mapping>(dir/name);
            require(files.at(name)->meta.contains(e.key()),"missing "+e.key());
        }
    }
    T get(const string& key)const{return files.at(index.at(key).get<string>())->tensor(key);}
    bool has(const string& key)const{return index.contains(key);}
};
static void write_latents(const fs::path& file,const std::map<string,T>& tensors){
    JSON meta=JSON::object();
    uint64_t pos=0;
    for(auto& [key,t]:tensors){
        require(t.is_cpu()&&t.is_contiguous()&&t.scalar_type()==F32,"output must be contiguous FP32");
        require(at::isfinite(t).all().item<bool>(),"non-finite latents");
        meta[key]={{"shape",t.sizes().vec()},{"dtype","F32"},{"data_offsets",{pos,pos+t.nbytes()}}};
        pos+=t.nbytes();
    }
    auto hdr=meta.dump();while(hdr.size()%8)hdr.push_back(' ');
    uint64_t len=hdr.size();auto tmp=file.string()+".partial";
    require(!fs::exists(file)&&!fs::exists(tmp),"output exists");
    std::ofstream out(tmp,std::ios::binary);out.write((char*)&len,8);out<<hdr;
    for(auto& [k,t]:tensors)out.write((const char*)t.data_ptr(),t.nbytes());
    out.close();require(out.good(),"could not save latents");
    fs::rename(tmp,file);
}
static T noise(const vector<i64>& shape,uint64_t seed,const string& stream){
    auto s=std::to_string(seed)+":"+stream;
    unsigned char hash[32];SHA256((const unsigned char*)s.data(),s.size(),hash);
    uint64_t value=0;for(int i=7;i>=0;i--)value=value*256+hash[i];
    auto gen=at::detail::createCPUGenerator(value&0x7fffffffffffffffULL);
    return at::randn(shape,gen,at::TensorOptions().dtype(F32).device(at::kCPU));
}
