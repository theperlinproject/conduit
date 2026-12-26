#include <conduit/submission.hpp>

#include <algorithm>
#include <array>
#include <fstream>

namespace conduit {
    namespace {
        constexpr size_t max_cache = 128u * 1024u * 1024u;
        constexpr std::string_view cache_magic = "CDPCACHE1";
        uint64_t digest(std::span<const uint8_t> bytes) {
            uint64_t value = 14695981039346656037ull;
            for (uint8_t b : bytes) {
                value ^= b;
                value *= 1099511628211ull;
            }
            return value;
        }
        void append_u64(std::vector<uint8_t>& out, uint64_t value) {
            for (unsigned i = 0; i < 8; ++i)
                out.push_back(static_cast<uint8_t>(value >> (8 * i)));
        }
        uint64_t read_u64(const uint8_t* bytes) {
            uint64_t v = 0;
            for (unsigned i = 0; i < 8; ++i)
                v |= static_cast<uint64_t>(bytes[i]) << (8 * i);
            return v;
        }
        std::vector<uint8_t> cache_identity(const adapter_info& a, std::string_view key) {
            std::vector<uint8_t> out;
            out.reserve(8 * sizeof(uint64_t) + a.name.size() + a.driver_name.size() + key.size());
            for (uint64_t v :
                 {static_cast<uint64_t>(a.api), static_cast<uint64_t>(a.vendor_id), static_cast<uint64_t>(a.device_id),
                  a.driver_version, static_cast<uint64_t>(a.api_version)})
                append_u64(out, v);
            for (std::string_view s : {std::string_view(a.name), std::string_view(a.driver_name), key}) {
                append_u64(out, s.size());
                out.insert(out.end(), s.begin(), s.end());
            }
            return out;
        }
    }

    std::vector<uint8_t> load_pipeline_cache(const std::filesystem::path& path, const adapter_info& adapter,
                                             std::string_view application_key) {
        std::ifstream in(path, std::ios::binary | std::ios::ate);
        if (!in)
            return {};
        const auto end = in.tellg();
        const auto identity = cache_identity(adapter, application_key);
        const size_t header = cache_magic.size() + 24;
        if (end < 0 || static_cast<uint64_t>(end) > max_cache || static_cast<uint64_t>(end) < header)
            return {};
        // Read and validate the small identity before allocating the driver payload.
        // Return the original allocation even for a 128 MiB cache.
        std::array<uint8_t, cache_magic.size() + 24> prefix{};
        in.seekg(0);
        if (!in.read(reinterpret_cast<char*>(prefix.data()), prefix.size()) ||
            !std::equal(cache_magic.begin(), cache_magic.end(), prefix.begin()))
            return {};
        const uint8_t* p = prefix.data() + cache_magic.size();
        const uint64_t id_size = read_u64(p), payload_size = read_u64(p + 8), checksum = read_u64(p + 16);
        const auto remaining = static_cast<size_t>(end) - header;
        if (id_size != identity.size() || id_size > remaining || payload_size != remaining - id_size)
            return {};
        std::vector<uint8_t> stored(identity.size());
        if (!in.read(reinterpret_cast<char*>(stored.data()), stored.size()) || stored != identity)
            return {};
        std::vector<uint8_t> payload(static_cast<size_t>(payload_size));
        if (payload.empty() || !in.read(reinterpret_cast<char*>(payload.data()), payload.size()) ||
            digest(payload) != checksum)
            return {};
        return payload;
    }

    bool save_pipeline_cache_blob(const std::filesystem::path& path, const adapter_info& adapter,
                                  std::string_view application_key, std::span<const uint8_t> data) {
        const auto identity = cache_identity(adapter, application_key);
        const size_t header_size = cache_magic.size() + 24;
        if (data.empty() || identity.size() > max_cache - header_size ||
            data.size() > max_cache - header_size - identity.size())
            return false;
        std::vector<uint8_t> header;
        header.reserve(cache_magic.size() + 3 * sizeof(uint64_t) + identity.size());
        header.insert(header.end(), cache_magic.begin(), cache_magic.end());
        append_u64(header, identity.size());
        append_u64(header, data.size());
        append_u64(header, digest(data));
        header.insert(header.end(), identity.begin(), identity.end());
        // Save from one owner thread/process per cache path. Keep the previous file on an unsuccessful write/rename.
        auto temp = path;
        temp += ".tmp";
        std::ofstream out(temp, std::ios::binary | std::ios::trunc);
        if (!out)
            return false;
        out.write(reinterpret_cast<const char*>(header.data()), static_cast<std::streamsize>(header.size()));
        out.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
        out.close();
        std::error_code error;
        if (out) {
            std::filesystem::rename(temp, path, error);
            if (!error)
                return true;
        }
        std::filesystem::remove(temp, error);
        return false;
    }
    bool save_pipeline_cache(const std::filesystem::path& path, device& dev, std::string_view application_key) {
        if (!dev.caps().features.pipeline_cache_blob)
            return false;
        const auto data = dev.serialize_pipeline_cache();
        return save_pipeline_cache_blob(path, dev.caps().adapter, application_key, data);
    }
}
