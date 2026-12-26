#pragma once
#include <cstddef>
#include <cstring>
#include <span>
#include <type_traits>

namespace conduit {
    // Stream a field from CPU records directly into a mapped ring. The tail
    // metadata stays on the host. Source and destination must be disjoint.
    template <class Record, class Field>
    bool stream_instances(std::span<std::byte> dst, std::span<const Record> records, Field Record::* field) {
        static_assert(std::is_trivially_copyable_v<Field>);
        if (!field || records.size() > dst.size() / sizeof(Field))
            return false;
        if (records.empty())
            return true;
        if constexpr (sizeof(Record) == sizeof(Field) && std::is_trivially_copyable_v<Record>) {
            std::memcpy(dst.data(), records.data(), records.size_bytes());
            return true;
        }
        auto* out = dst.data();
        for (const Record& record : records) {
            std::memcpy(out, &(record.*field), sizeof(Field));
            out += sizeof(Field);
        }
        return true;
    }
}
