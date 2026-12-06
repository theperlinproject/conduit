#pragma once

#include <string_view>

namespace conduit::webgpu {
    // WGSL resource variables must have both binding attributes. Browser WebGPU
    // can return a non-null error object for a bad module, so catch the known
    // unsupported push-constant lowering before passing it to the driver.
    // This is a narrow resource policy, not a complete WGSL validator.
    inline bool wgsl_buffer_bindings_valid(std::string_view source) {
        const auto ident = [](char c) {
            return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                   (c >= '0' && c <= '9') || c == '_';
        };
        size_t i = 0;
        const auto next = [&]() -> std::string_view {
            while (i < source.size()) {
                const char c = source[i];
                if (c == ' ' || c == '\n' || c == '\r' || c == '\t') { ++i; continue; }
                if (source.substr(i, 2) == "//") {
                    i = source.find('\n', i);
                    if (i == std::string_view::npos) i = source.size();
                    continue;
                }
                if (source.substr(i, 2) == "/*") {
                    i += 2;
                    unsigned depth = 1;
                    while (i < source.size() && depth) {
                        if (source.substr(i, 2) == "/*") { ++depth; i += 2; }
                        else if (source.substr(i, 2) == "*/") { --depth; i += 2; }
                        else ++i;
                    }
                    continue;
                }
                const size_t begin = i++;
                if (ident(c)) while (i < source.size() && ident(source[i])) ++i;
                return source.substr(begin, i - begin);
            }
            return {};
        };
        bool group = false, binding = false;
        for (auto token = next(); !token.empty(); token = next()) {
            if (token == "@") {
                const auto attr = next();
                group |= attr == "group";
                binding |= attr == "binding";
            } else if (token == "var") {
                if (next() == "<") {
                    const auto address = next();
                    if (address == "push_constant" ||
                        ((address == "uniform" || address == "storage") && !(group && binding)))
                        return false;
                }
                group = binding = false;
            } else if (token == ";" || token == "{" || token == "}") {
                group = binding = false;
            }
        }
        return true;
    }
}
