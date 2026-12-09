#ifdef NDEBUG
#undef NDEBUG
#endif
#include "common/descriptor_copy_batch.hpp"
#include "common/descriptor_write_batch.hpp"
#include <cassert>
#include <cstdio>
#include <random>
#include <vector>
#include <array>
using namespace conduit::detail;
struct Write {
    unsigned dstSet=1, dstBinding=0, dstArrayElement=0, descriptorCount=1, descriptorType=0;
    const int* pBufferInfo=nullptr;
    const int* pImageInfo=nullptr;
};
int main() {
    std::mt19937 rng(8967);
    uint64_t items=0, copies=0, writes=0;
    for (unsigned trial=0;trial<2000;++trial) {
        descriptor_copy_batch<unsigned> batch;
        std::array<unsigned,128> actual{},expected{};
        auto flush = [&](uint32_t at,std::span<const unsigned> src) {
            ++copies; assert(at+src.size()<=actual.size());
            for (unsigned j=0;j<src.size();++j) actual[at+j]=src[j];
        };
        std::array<int,128> bi{},ii{};
        std::array<Write,128> batched{},original{};
        unsigned n=0,b=0,i=0,at=0,idx=0;
        for (unsigned k=0;k<128;++k) {
            at = k%4==0 ? rng()%100 : (at+1)%128;
            unsigned value=rng(); expected[at]=value;
            if (k%13==0) {batch.flush(flush);actual[at]=value;++copies;}
            else batch.push(at,value,flush);
            Write w;
            if (k%8==0) idx=rng()%24; else ++idx;
            w.dstBinding=k/32;w.dstArrayElement=idx;w.descriptorType=(k/16)%2;
            if (w.descriptorType) {ii[i]=static_cast<int>(k);w.pImageInfo=&ii[i++];}
            else {bi[b]=static_cast<int>(k);w.pBufferInfo=&bi[b++];}
            original[k]=w; append_descriptor_write(batched.data(),n,w);
            ++items;
        }
        batch.flush(flush); assert(actual==expected);
        unsigned k=0;
        for (unsigned j=0;j<n;++j) {
            auto& w=batched[j];
            for (unsigned z=0;z<w.descriptorCount;++z) {
                auto& r=original[k++];
                assert(w.dstSet==r.dstSet && w.dstBinding==r.dstBinding && w.descriptorType==r.descriptorType && w.dstArrayElement+z==r.dstArrayElement);
                assert(w.pBufferInfo ? w.pBufferInfo+z==r.pBufferInfo : w.pImageInfo+z==r.pImageInfo);
            }
        }
        assert(k==128);writes+=n;
    }
    std::printf("%llu descriptor operations: %llu copy calls, %llu write records\n",(unsigned long long)items,(unsigned long long)copies,(unsigned long long)writes);
}
