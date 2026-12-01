#include "common/command_bytes.hpp"
#include "common/command_state.hpp"
#include "common/handle_pool.hpp"
#include "common/retire_queue.hpp"
#include "common/state_validator.hpp"
#include "gles/gl_thread.hpp"

#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

using namespace conduit;
using namespace conduit::detail;
#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr,"FAIL %s:%d: %s\n",__FILE__,__LINE__,#expr); std::abort(); } } while (0)

namespace {
    struct header { uint16_t op, pad; uint32_t extra; };
    struct payload { uint32_t id, offset; uint64_t value; };
    void stream_test() {
        std::mt19937 rng(37);
        command_bytes stream;
        std::vector<uint8_t> reference;
        std::array<uint8_t, 1024> extra{};
        const auto add = [&](const void* data, size_t n) {
            const auto* p = static_cast<const uint8_t*>(data);
            reference.insert(reference.end(), p, p + n);
        };
        for (uint32_t i=0; i<30000; ++i) {
            uint32_t count = rng() % extra.size();
            header h{static_cast<uint16_t>(i % 30), 0, count};
            payload p{i, static_cast<uint32_t>(rng()), rng()};
            for (uint32_t n=0; n<count; ++n) extra[n] = static_cast<uint8_t>(rng());
            stream.append(h, p, extra.data(), count);
            add(&h,sizeof(h)); add(&p,sizeof(p)); add(extra.data(),count);
        }
        CHECK(stream.size()==reference.size());
        CHECK(std::memcmp(stream.data(),reference.data(),reference.size())==0);
        command_bytes copy=stream;
        CHECK(copy.data()!=stream.data() && copy.size()==stream.size());
        CHECK(std::memcmp(copy.data(),stream.data(),stream.size())==0);
        command_bytes moved=std::move(stream);
        CHECK(stream.size()==0 && stream.capacity()==0);
        auto* old=moved.data(); auto cap=moved.capacity(); moved.clear();
        moved.append(header{1,0,0},payload{2,3,4});
        CHECK(moved.data()==old && moved.capacity()==cap && moved.size()==sizeof(header)+sizeof(payload));
        stream=std::move(moved);
        CHECK(moved.size()==0 && stream.data()==old);
        moved=copy;
        CHECK(moved.size()==copy.size() && std::memcmp(moved.data(),copy.data(),copy.size())==0);
        std::function<size_t()> read=[stream=std::move(stream)] { return stream.size(); };
        auto read_copy=read;
        CHECK(read()==read_copy() && read()==sizeof(header)+sizeof(payload));
        bool caught=false;
        try { copy.append(header{},payload{},nullptr,SIZE_MAX); } catch(const std::length_error&) { caught=true; }
        CHECK(caught);
        std::puts("30,000 variable records: byte equality, reuse, copy and move passed");
    }
    void handle_test() {
        handle_pool<buffer_tag, uint64_t> pool;
        std::vector<buffer_handle> handles;
        for(uint32_t i=0;i<10000;++i) handles.push_back(pool.alloc(i+1));
        for(uint32_t i=0;i<handles.size();++i) CHECK(pool.get(handles[i]) && *pool.get(handles[i])==i+1);
        CHECK(!pool.get({}) && !pool.get(buffer_handle{0xFF000000u}));
        for(uint32_t i=0;i<handles.size();i+=2) {
            uint64_t value=0; CHECK(pool.free(handles[i],&value) && value==i+1);
            CHECK(!pool.get(handles[i]) && !pool.free(handles[i]));
        }
        uint32_t last=0; size_t count=0;
        pool.for_each([&](buffer_handle h,uint64_t& v) {CHECK(h.index()>last && v==h.index());last=h.index();++count;});
        CHECK(count==5000 && pool.live()==5000);
        for(uint32_t i=0;i<5000;++i) {
            auto h=pool.alloc(12345); CHECK(pool.get(h) && *pool.get(h)==12345);
            CHECK(h.generation()==2 && h.index()%2==1);
        }
        for(uint32_t i=0;i<handles.size();i+=2) CHECK(!pool.get(handles[i]));
        // Readers may resolve stable live objects while other pages are allocated.
        std::atomic<bool> done{false};
        std::thread reader([&] {while(!done.load(std::memory_order_acquire)) for(uint32_t i=1;i<handles.size();i+=200) CHECK(*pool.get(handles[i])==i+1);});
        for(uint32_t i=0;i<20000;++i) pool.alloc(i);
        done.store(true,std::memory_order_release);reader.join();
        CHECK(pool.live()==30000);
        std::puts("30,000 resource handles: page growth, stale generations, concurrent stable reads passed");
    }
    void state_test() {
        std::array<uint8_t,128> data{};
        uint32_t used=0;bool dirty=false;std::array<uint8_t,32> input{};
        CHECK(update_push_bytes(data.data(),data.size(),used,dirty,input.data(),32,0) && used==32 && dirty);
        dirty=false; CHECK(update_push_bytes(data.data(),data.size(),used,dirty,input.data(),32,0) && !dirty);
        input[5]=42; CHECK(update_push_bytes(data.data(),data.size(),used,dirty,input.data(),32,0) && dirty && data[5]==42);
        dirty=true;CHECK(update_push_bytes(data.data(),data.size(),used,dirty,input.data(),32,0) && dirty);
        dirty=false;CHECK(update_push_bytes(data.data(),data.size(),used,dirty,input.data(),32,96) && dirty && used==128 && data[101]==42);
        dirty=false;CHECK(!update_push_bytes(data.data(),data.size(),used,dirty,input.data(),32,UINT32_MAX) && !dirty);
        CHECK(!update_push_bytes(data.data(),data.size(),used,dirty,nullptr,8,0));
        state_validator validator;buffer_desc bd;bd.size=256;bd.usage=buffer_usage::uniform;
        const buffer_handle b{1};validator.on_create(b,bd);
        buffer_barrier barrier{};barrier.buffer=b;barrier.before=state::undefined;barrier.after=state::uniform_buffer;validator.barrier(barrier);
        state_validator::bound_resource r{};r.buffer=b;r.want=state::uniform_buffer;
        std::vector<state_validator::bound_resource> resources{r};
        validation_stamp<bind_group_handle> stamp;uint32_t checks=0;
        auto check=[&] {++checks;return validator.expect_all(resources,"test");};
        for(int i=0;i<10000;++i)stamp.validate({1},validator,check);
        CHECK(checks==1 && validator.error_count()==0);
        barrier.before=state::uniform_buffer;barrier.after=state::copy_dst;validator.barrier(barrier);
        stamp.validate({1},validator,check);stamp.validate({1},validator,check);
        CHECK(checks==3 && validator.error_count()==2);
        barrier.before=state::copy_dst;barrier.after=state::uniform_buffer;validator.barrier(barrier);
        stamp.validate({1},validator,check);stamp.validate({1},validator,check);stamp.validate({2},validator,check);
        CHECK(checks==5);
        validator.on_destroy(b);stamp.validate({2},validator,check);CHECK(checks==6 && validator.error_count()==3);
        std::puts("Push-constant change detection and versioned validation passed");
    }
    void worker_test() {
        gles::gl_thread worker;worker.start();
        std::array<uint32_t,4> next{};std::array<std::thread,4> producers;
        for(uint32_t t=0;t<4;++t) producers[t]=std::thread([&,t]{for(uint32_t i=0;i<10000;++i)worker.post([&,t,i]{CHECK(next[t]==i);++next[t];});});
        for(auto& t:producers)t.join();
        CHECK(worker.call([&]{for(auto n:next)CHECK(n==10000);return worker.call([]{return 17;});})==17);
        std::atomic<uint32_t> final{0};for(uint32_t i=0;i<1000;++i)worker.post([&]{++final;});
        worker.stop();CHECK(final==1000);
        std::puts("41,000 GL worker jobs: FIFO per producer, recursive call and shutdown drain passed");
    }
    void retire_test() {
        retire_queue queue;std::vector<uint32_t> released;
        for(uint32_t i=1;i<=20000;++i){queue_serials s{};s[0]=i;s[1]=i/2;queue.push(s,[&,i]{released.push_back(i);});}
        for(uint32_t i=0;i<=20000;++i){queue_serials s{};s[0]=i;s[1]=i/2;queue.collect(s);CHECK(released.size()==i);}
        for(uint32_t i=0;i<released.size();++i)CHECK(released[i]==i+1);
        CHECK(queue.pending()==0);
        std::puts("20,000 advancing multi-queue fence completions passed");
    }
}
int main(){stream_test();handle_test();state_test();worker_test();retire_test();}
