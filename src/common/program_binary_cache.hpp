#pragma once
#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>
#include <vector>

namespace conduit::detail {
    // GL-thread owned; full translated source is the key, not a potentially colliding hash.
    class program_binary_cache {
    public:
        struct binary {
            uint32_t format = 0;
            std::vector<uint8_t> bytes;
        };
        static constexpr size_t budget = 64u * 1024u * 1024u;
        static constexpr size_t max_entry = 8u * 1024u * 1024u;
        const binary* find(const std::string& key) const {
            const auto it = entries_.find(key);
            return it == entries_.end() ? nullptr : &it->second;
        }
        void erase(const std::string& key) {
            const auto it = entries_.find(key);
            if (it != entries_.end()) {
                used_ -= it->first.size() + it->second.bytes.size() + overhead;
                entries_.erase(it);
            }
        }
        bool insert(std::string key, binary value) {
            if (key.empty() || key.size() > max_entry || value.bytes.empty() || value.bytes.size() > max_entry)
                return false;
            const size_t size = key.size() + value.bytes.size() + overhead;
            erase(key);
            if (size > budget - used_ || entries_.size() >= 4096)
                return false;
            entries_.emplace(std::move(key), std::move(value));
            used_ += size;
            return true;
        }
        std::vector<uint8_t> encode() const {
            if (entries_.empty())
                return {};
            std::vector<uint8_t> out{'C', 'G', 'L', '1'};
            out.reserve(used_ + 8);
            append(out, static_cast<uint32_t>(entries_.size()));
            for (const auto& [key, value] : entries_) {
                append(out, static_cast<uint32_t>(key.size()));
                append(out, value.format);
                append(out, static_cast<uint32_t>(value.bytes.size()));
                out.insert(out.end(), key.begin(), key.end());
                out.insert(out.end(), value.bytes.begin(), value.bytes.end());
            }
            return out;
        }
        bool decode(std::span<const uint8_t> data) {
            if (data.size() < 8 || data.size() > budget || data[0] != 'C' || data[1] != 'G' || data[2] != 'L' || data[3] != '1')
                return false;
            const uint32_t count = read(data.data() + 4);
            if (count > 4096)
                return false;
            program_binary_cache candidate;
            size_t pos = 8;
            for (uint32_t i = 0; i < count; ++i) {
                if (data.size() - pos < 12)
                    return false;
                const uint32_t ks = read(data.data() + pos), format = read(data.data() + pos + 4), bs = read(data.data() + pos + 8);
                pos += 12;
                if (!ks || !bs || ks > max_entry || bs > max_entry || ks > data.size() - pos || bs > data.size() - pos - ks)
                    return false;
                std::string key(reinterpret_cast<const char*>(data.data() + pos), ks);
                pos += ks;
                binary value{format, {data.begin() + pos, data.begin() + pos + bs}};
                pos += bs;
                if (candidate.find(key) || !candidate.insert(std::move(key), std::move(value)))
                    return false;
            }
            if (pos != data.size())
                return false;
            *this = std::move(candidate);
            return true;
        }
    private:
        static constexpr size_t overhead = 64;
        static void append(std::vector<uint8_t>& out, uint32_t v) {
            for (unsigned i = 0; i < 4; ++i)
                out.push_back(static_cast<uint8_t>(v >> (i * 8)));
        }
        static uint32_t read(const uint8_t* p) {
            return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
        }
        std::unordered_map<std::string, binary> entries_;
        size_t used_ = 0;
    };
}
