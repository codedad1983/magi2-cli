#pragma once
// Raw CUDA Runtime transport. No tensor, framework or Python dependencies.
// A head includes both routed projections. Host cache is pageable, staging is
// bounded to two pinned allocations. Each bank layout is checked by the reader.
#include <cuda_runtime_api.h>
#include <array>
#include <future>
#include <vector>
#include <atomic>
#include <thread>
#include <unistd.h>
#include <sys/mman.h>
#include <cstdlib>
#include <cerrno>
#include <memory>
#include <map>
#include <stdexcept>
#include <string>
#include <cstring>
#include <algorithm>
#include <cstdint>

namespace direct {
inline void check(cudaError_t err){
    if(err!=cudaSuccess)throw std::runtime_error(std::string("CUDA transport: ")+cudaGetErrorString(err));
}
using Ptr=unsigned char*;
struct Payload {
    std::array<const void*,10> fields{};
    std::array<size_t,10> size{};
    std::array<int,10> fds{};
    std::array<size_t,10> offsets{};
    static constexpr size_t page=4096, chunk=4<<20;
    static size_t round_page(size_t n){return (n+page-1)&~(page-1);}
    size_t stride=0;
    void add(int i,const void* ptr,size_t n,int fd,size_t offset){
        if(!ptr||!n||n>size_t(1)<<30)throw std::invalid_argument("invalid expert field");
        fields.at(i)=ptr;size.at(i)=n;
        offsets.at(i)=offset;
        fds.at(i)=fd;
        // A fixed slot layout across all shards, even when headers are unaligned.
        stride+=round_page(n)+page;
    }
    size_t pack(Ptr target)const{
        struct Task {int fd;size_t offset,bytes;Ptr dst;const void* src;size_t skip,valid;};
        std::vector<Task> tasks;
        for(size_t i=0;i<size.size();++i)if(size[i]){
            size_t skip=offsets[i]&(page-1);
            if(fds[i]<0 || size[i]<65536 || (reinterpret_cast<uintptr_t>(target)&(page-1))){
                std::memcpy(target+skip,fields[i],size[i]);
            }else{
                auto padded=round_page(size[i]+skip);
                for(size_t pos=0;pos<padded;pos+=chunk){
                    size_t begin=pos?0:skip;
                    size_t valid=std::min(chunk,size[i]+skip-pos)-begin;
                    auto src=static_cast<const unsigned char*>(fields[i])+(pos+begin-skip);
                    tasks.push_back({fds[i],offsets[i]-skip+pos,std::min(chunk,padded-pos),
                                     target+pos,src,begin,valid});
                }
            }
            target+=round_page(size[i])+page;
        }
        if(tasks.empty())return 0;
        std::atomic<size_t> next{0},done{0};
        auto work=[&](){
            for(;;){
                size_t id=next.fetch_add(1,std::memory_order_relaxed);
                if(id>=tasks.size())return;
                const Task& t=tasks[id];
                ssize_t received;
                do {received=pread(t.fd,t.dst,t.bytes,t.offset);} while(received<0 && errno==EINTR);
                if(received>=0 && size_t(received)>=t.skip+t.valid)done+=t.valid;
                else std::memcpy(t.dst+t.skip,t.src,t.valid);
            }
        };
        std::vector<std::jthread> pool;
        for(size_t j=1;j<std::min<size_t>(12,tasks.size());++j)pool.emplace_back(work);
        work();
        pool.clear();
        return done.load();
    }
    Payload at(Ptr src)const{
        auto block=*this;
        for(size_t i=0;i<size.size();++i)if(size[i]){
            block.fields[i]=src+(offsets[i]&(page-1));
            src+=round_page(size[i])+page;
        }
        return block;
    }
};
struct CudaBuffer {
    Ptr dev=nullptr,host=nullptr;
    cudaEvent_t ready=nullptr,consumed=nullptr;
    void init(size_t n){
        check(cudaHostAlloc((void**)&host,n,cudaHostAllocDefault));
        check(cudaMalloc((void**)&dev,n));
        check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
        check(cudaEventCreateWithFlags(&consumed,cudaEventDisableTiming));
        std::memset(host,0,n);
    }
    ~CudaBuffer(){
        if(ready)cudaEventDestroy(ready);
        if(consumed)cudaEventDestroy(consumed);
        if(dev)cudaFree(dev);
        if(host)cudaFreeHost(host);
    }
};
struct Ticket {
    Payload device;
    CudaBuffer* slot=nullptr;
    size_t transferred=0;
    void acquire(cudaStream_t math) const{
        if(slot)check(cudaStreamWaitEvent(math,slot->ready,0));
    }
    void release(cudaStream_t math) const{
        if(slot)check(cudaEventRecord(slot->consumed,math));
    }
};
struct CachedHead {
    Ptr ptr=nullptr;
    bool pinned=false;
    CachedHead(size_t bytes,bool pin){
        if(pin){
            auto status=cudaHostAlloc((void**)&ptr,bytes,cudaHostAllocDefault);
            if(status==cudaSuccess){pinned=true;return;}
            if(status!=cudaErrorMemoryAllocation)check(status);
            (void)cudaGetLastError();
        }
        ptr=static_cast<Ptr>(std::aligned_alloc(Payload::page,bytes));
        if(!ptr)throw std::bad_alloc();
#ifdef MADV_NOHUGEPAGE
        madvise(ptr,bytes,MADV_NOHUGEPAGE);
#endif
    }
    CachedHead(const CachedHead&)=delete;
    ~CachedHead(){if(pinned)cudaFreeHost(ptr);else std::free(ptr);}
};
struct Transport {
    CudaBuffer slots[2];
    cudaStream_t copies=nullptr;
    Ptr arena=nullptr;
    int ordinal=0;
    unsigned sequence=0;
    size_t direct_bytes=0;
    size_t stride=0,capacity=0,host_capacity=0;
    std::map<std::string,Payload> resident;
    std::map<std::string,std::unique_ptr<CachedHead>> cached;
    size_t pin_capacity=0,pinned_heads=0;
    struct Prefetch {
        std::string key;
        std::unique_ptr<CachedHead> mem;
        Ptr target=nullptr;
        size_t bytes=0;
    };
    std::future<Prefetch> queued;
    bool lookahead=false;
    Transport()=default;
    Transport(const Transport&)=delete;
    ~Transport(){
        if(queued.valid())queued.wait();
        if(copies){
            cudaStreamSynchronize(copies);
            for(auto& slot:slots)if(slot.consumed)cudaEventSynchronize(slot.consumed);
            cudaStreamDestroy(copies);
        }
        if(arena)cudaFree(arena);
    }
    void init(size_t n,size_t vram,size_t ram){
        check(cudaGetDevice(&ordinal));
        check(cudaStreamCreateWithFlags(&copies,cudaStreamNonBlocking));
        stride=n;capacity=std::min<size_t>(576,vram/n);host_capacity=ram/n;
        if(const char* limit=std::getenv("ATOMIC_PIN_GIB")){
            int gib=std::stoi(limit);
            if(gib<0||gib>4096)throw std::invalid_argument("invalid ATOMIC_PIN_GIB");
            pin_capacity=std::min(host_capacity,(size_t(gib)<<30)/n);
        }
        const char* ahead=std::getenv("ATOMIC_READ_AHEAD");
        lookahead=!ahead || std::strcmp(ahead,"0");
        for(auto& slot:slots)slot.init(n);
        if(capacity)check(cudaMalloc((void**)&arena,n*capacity));
    }
    // Spread SSD misses over layers, with the first disk head already
    // requested before attention. This keeps the same byte budgets as
    // greedy filling. Use the same immutable assignment on every step.
    enum class Place {Disk, Host, Device};
    std::map<std::string,Place> plan;
    void distribute(const std::vector<std::string>& layers,int heads){
        if(layers.empty() || heads<1)throw std::invalid_argument("empty MoE layout");
        const size_t count=layers.size()*size_t(heads);
        size_t dev=std::min(count,capacity);
        size_t host=std::min(count-dev,host_capacity);
        size_t disk=count-dev-host;
        // Interleave layer indices within each tier, starting with disk:
        // prefetch runs while the attention stream still handles the layer.
        for(size_t i=0;i<count;++i){
            auto& base=layers[i%layers.size()];
            auto key=base+std::to_string(i/layers.size());
            plan.emplace(key,i<disk?Place::Disk:(i<disk+dev?Place::Device:Place::Host));
        }
    }
    static void copy_to_pinned(Ptr dst,const unsigned char* src,size_t n){
        static const int workers=[](){
            const char* opt=std::getenv("ATOMIC_COPY_THREADS");
            return opt?std::clamp(std::stoi(opt),1,8):2;
        }();
        if(workers==1){std::memcpy(dst,src,n);return;}
        std::vector<std::jthread> pool;
        size_t step=(n/workers)&~size_t(4095);
        for(int i=1;i<workers;i++){
            size_t pos=i*step;
            pool.emplace_back([=](){std::memcpy(dst+pos,src+pos,i==workers-1?n-pos:step);});
        }
        std::memcpy(dst,src,step);
    }
    // One producer thread at a time. The consumer may already be executing
    // head i when the producer stages and uploads i+1, on a distinct slot.
    Ticket stage(const std::string& key,const Payload& input,
                 const std::string& following,const Payload& next){
        if(input.stride!=stride)throw std::invalid_argument("expert stride changed");
        check(cudaSetDevice(ordinal));
        auto& slot=slots[sequence++&1];
        check(cudaEventSynchronize(slot.ready));
        bool keep=plan.empty()?resident.size()<capacity:plan.at(key)==Place::Device;
        Ptr source=slot.host;
        auto found=cached.find(key);
        bool fill=!keep && found==cached.end() && cached.size()<host_capacity
                  && (plan.empty() || plan.at(key)==Place::Host);
        auto reading=std::move(queued);
        // The next read only writes unowned CPU memory. Any reuse of a staging
        // buffer waits for its last H2D transfer, independently of GPU compute.
        if(lookahead && !following.empty() && !cached.count(following) && !resident.count(following)){
            if(next.stride!=stride)throw std::invalid_argument("lookahead stride changed");
            bool to_cache=plan.empty()?(resident.size()+size_t(keep)>=capacity
                       && cached.size()+size_t(fill)<host_capacity):plan.at(following)==Place::Host;
            bool pin=to_cache && cached.size()+size_t(fill)<pin_capacity;
            auto next_slot=&slots[sequence&1];
            queued=std::async(std::launch::async,[this,following,next,to_cache,pin,next_slot](){
                Prefetch read;
                read.key=following;
                if(to_cache){
                    if(pin)check(cudaSetDevice(ordinal));
                    read.mem=std::make_unique<CachedHead>(stride,pin);
                    read.target=read.mem->ptr;
                }else{
                    check(cudaSetDevice(ordinal));
                    check(cudaEventSynchronize(next_slot->ready));
                    read.target=next_slot->host;
                }
                read.bytes=next.pack(read.target);
                return read;
            });
        }
        if(reading.valid()){
            auto item=reading.get();
            if(item.key!=key || fill!=bool(item.mem) || (!fill && item.target!=slot.host))
                throw std::logic_error("prefetch order mismatch");
            direct_bytes+=item.bytes;
            if(fill){
                if(item.mem->pinned){source=item.mem->ptr;++pinned_heads;}
                else copy_to_pinned(slot.host,item.mem->ptr,stride);
                cached.emplace(key,std::move(item.mem));
            }
        }else if(found!=cached.end()){
            if(found->second->pinned)source=found->second->ptr;
            else copy_to_pinned(slot.host,found->second->ptr,stride);
        }else if(fill){
            auto mem=std::make_unique<CachedHead>(stride,cached.size()<pin_capacity);
            direct_bytes+=input.pack(mem->ptr);
            if(mem->pinned){source=mem->ptr;++pinned_heads;}
            else copy_to_pinned(slot.host,mem->ptr,stride);
            cached.emplace(key,std::move(mem));
        }else direct_bytes+=input.pack(slot.host);
        Ptr dst=keep?arena+resident.size()*stride:slot.dev;
        check(cudaStreamWaitEvent(copies,slot.consumed,0));
        check(cudaMemcpyAsync(dst,source,stride,cudaMemcpyHostToDevice,copies));
        check(cudaEventRecord(slot.ready,copies));
        auto view=input.at(dst);
        if(keep)resident.emplace(key,view);
        return {view,&slot,stride};
    }
};
}
