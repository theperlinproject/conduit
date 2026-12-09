#pragma once
#include <cstdint>
#include <limits>

namespace conduit::detail {
    // The info arrays are contiguous, and writes remain in caller order.
    // Merge only within one binding and only when both backing infos are
    // adjacent. Duplicate/overlapping writes must remain distinct.
    template<class Write>
    void append_descriptor_write(Write* writes, uint32_t& count, const Write& next) {
        if (count) {
            auto& prev = writes[count - 1];
            if (prev.dstSet == next.dstSet && prev.dstBinding == next.dstBinding &&
                prev.descriptorType == next.descriptorType &&
                uint64_t{prev.dstArrayElement} + prev.descriptorCount == next.dstArrayElement &&
                next.descriptorCount <= (std::numeric_limits<uint32_t>::max)() - prev.descriptorCount &&
                ((prev.pBufferInfo && next.pBufferInfo && !prev.pImageInfo && !next.pImageInfo &&
                  prev.pBufferInfo + prev.descriptorCount == next.pBufferInfo) ||
                 (prev.pImageInfo && next.pImageInfo && !prev.pBufferInfo && !next.pBufferInfo &&
                  prev.pImageInfo + prev.descriptorCount == next.pImageInfo))) {
                prev.descriptorCount += next.descriptorCount;
                return;
            }
        }
        writes[count++] = next;
    }
}
