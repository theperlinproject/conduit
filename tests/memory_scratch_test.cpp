#ifdef NDEBUG
#undef NDEBUG
#endif
#include "common/reusable_scratch.hpp"
#include "common/snapshot_pool.hpp"
#include <array>
#include <thread>
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstdint>
int main() {
    conduit::detail::reusable_scratch<uint32_t, 4096> pool;
    auto first=pool.acquire(512);
    auto* address=first.data();
    for(unsigned i=0;i<100000;++i) {
        auto lease=pool.acquire(512);
        assert(lease.data()==address && lease.size()==512);
        std::fill_n(lease.data(),lease.size(),i);
        assert(lease.data()[511]==i);
    }
    auto large=pool.acquire(4096);
    assert(large.temporary && large.size()==4096 && pool.retained_bytes()<=4096);
    assert(pool.acquire(512).data()==address);
    std::printf("100,000 reusable scratch leases; oversized requests do not inflate cache\n");
    conduit::detail::snapshot_pool snapshots(1u << 20, 8);
    std::array<uint8_t,4096> source{};
    source.fill(11);
    auto first_snapshot = snapshots.copy(source.data(), source.size());
    const auto* old = first_snapshot->data();
    source.fill(22);
    auto second_snapshot = snapshots.copy(source.data(), source.size());
    assert(second_snapshot->data()!=old && first_snapshot->data()[0]==11 && second_snapshot->data()[0]==22);
    first_snapshot.reset();
    auto third = snapshots.copy(source.data(), source.size());
    assert(third->data()==old && third->data()[0]==22);
    std::array<std::thread,4> workers;
    for(auto& thread:workers) thread=std::thread([&] { for(int i=0;i<10000;++i) {
        auto p=snapshots.copy(source.data(),source.size());
        assert(p->size()==source.size() && p->data()[4095]==22);
    }});
    for(auto& thread:workers) thread.join();
    std::shared_ptr<const conduit::detail::snapshot_pool::snapshot> late;
    { conduit::detail::snapshot_pool dying; late=dying.copy(source.data(),source.size()); }
    assert(late->data()[0]==22);
    late.reset();
    std::printf("40,000 concurrent immutable upload snapshots; late release and non-aliasing passed\n");
}
