// CPU-only comparison against the original source. To compare, compile this file
// with the original include/src directories and -DCONDUIT_ORIGINAL_STREAM.
#include "common/handle_pool.hpp"
#include "common/retire_queue.hpp"
#ifndef CONDUIT_ORIGINAL_STREAM
#include "common/command_bytes.hpp"
#endif
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
using namespace conduit;
using clock_type=std::chrono::steady_clock;
namespace {
    struct header {uint16_t op,pad;uint32_t extra;};
    struct draw {uint32_t count,instances,first,base;};
    struct group {uint32_t set,handle,count;};
#ifdef CONDUIT_ORIGINAL_STREAM
    struct byte_stream {
        std::vector<uint8_t> bytes;
        void clear(){bytes.clear();}
        size_t size() const{return bytes.size();}
        const uint8_t* data() const{return bytes.data();}
        template<class H,class P>void append(const H& h,const P& p,const void* extra=nullptr,size_t n=0){
            const auto* a=reinterpret_cast<const uint8_t*>(&h);const auto* b=reinterpret_cast<const uint8_t*>(&p);
            bytes.insert(bytes.end(),a,a+sizeof(H));bytes.insert(bytes.end(),b,b+sizeof(P));
            if(n){const auto* c=static_cast<const uint8_t*>(extra);bytes.insert(bytes.end(),c,c+n);}
        }
    };
#else
    using byte_stream=detail::command_bytes;
#endif
    double ms(clock_type::time_point start){return std::chrono::duration<double,std::milli>(clock_type::now()-start).count();}
    double median(std::vector<double> values){std::sort(values.begin(),values.end());return values[values.size()/2];}
    void command_recording(){
        byte_stream stream; std::vector<double> samples;uint64_t checksum=0;
        constexpr uint32_t draws=20000,frames=50;
        for(int trial=0;trial<7;++trial){
            const auto start=clock_type::now();
            for(uint32_t frame=0;frame<frames;++frame){
                stream.clear();
                for(uint32_t i=0;i<draws;++i){
                    uint32_t offset=(i+frame)*256;
                    stream.append(header{10,0,4},group{0,123,1},&offset,4);
                    if(i%8==0)stream.append(header{10,0,0},group{1,(i/8)%16+1,0});
                    stream.append(header{17,0,0},draw{36,1,i*36,0});
                }
                // Observe the whole stream once per frame. A compiler barrier keeps
                // the writes live without timing a full extra scan of the stream.
                std::atomic_signal_fence(std::memory_order_seq_cst);
                checksum+=stream.size()+stream.data()[frame%stream.size()];
            }
            if(trial>0)samples.push_back(ms(start));
        }
        std::printf("command_recording: %.3f ms / %u frames, %zu bytes/frame, checksum=%llu\n",median(samples),frames,stream.size(),static_cast<unsigned long long>(checksum));
    }
    void retirement(){
        constexpr uint32_t count=12000;std::vector<double> samples;
        for(int trial=0;trial<5;++trial){
            retire_queue queue;uint32_t released=0;
            for(uint32_t i=1;i<=count;++i){queue_serials s{};s[0]=i;s[1]=i/3;queue.push(s,[&]{++released;});}
            const auto start=clock_type::now();
            for(uint32_t i=1;i<=count;++i){queue_serials s{};s[0]=i;s[1]=i/3;queue.collect(s);}
            samples.push_back(ms(start));
            if(released!=count || queue.pending()!=0)std::abort();
        }
        std::printf("retirement: %.3f ms / %u advancing polls, all released exactly once\n",median(samples),count);
    }
    void handle_lookup(){
        constexpr uint32_t count=50000,rounds=100;
        handle_pool<buffer_tag,uint64_t> pool;std::vector<buffer_handle> handles;handles.reserve(count);
        for(uint32_t i=0;i<count;++i)handles.push_back(pool.alloc(i+1));
        std::mt19937 rng(37);std::shuffle(handles.begin(),handles.end(),rng);
        std::vector<double> samples;uint64_t checksum=0;
        for(int trial=0;trial<7;++trial){
            const auto start=clock_type::now();
            for(uint32_t r=0;r<rounds;++r){
                std::atomic_signal_fence(std::memory_order_seq_cst);
                for(auto h:handles){const auto* value=pool.get(h);if(!value)std::abort();checksum+=*value;}
            }
            if(trial>0)samples.push_back(ms(start));
        }
        std::printf("handle_lookup: %.3f ms / %u lookups, checksum=%llu\n",median(samples),count*rounds,static_cast<unsigned long long>(checksum));
    }
}
int main(){command_recording();retirement();handle_lookup();}
