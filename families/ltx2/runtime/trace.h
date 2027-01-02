/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Family-local mismatch diagnostic. No Task option or inference path changes
// when TRTMC_LTX2_TRACE_DIR is absent. The caller selects a parent for private per-run directories.

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <vector>

namespace trtmc::ltx2 {

class Trace {
  public:
    Trace() {
        const char* path = std::getenv("TRTMC_LTX2_TRACE_DIR");
        if (!path || !*path)
            return;
        std::filesystem::create_directories(path);
        const auto pattern = (std::filesystem::path(path) / "run-XXXXXX").string();
        std::vector<char> name(pattern.begin(), pattern.end());
        name.push_back('\0');
        const auto* created = ::mkdtemp(name.data());
        if (!created)
            throw std::runtime_error("LTX-2 cannot create a private trace directory");
        directory_ = created;
        const std::uint32_t one = 1;
        metadata_ = {
            {"schema_version", 1},
            {"family", "ltx2"},
            {"process_id", ::getpid()},
            {"status", "running"},
            {"endianness", *reinterpret_cast<const unsigned char*>(&one) == 1 ? "little" : "big"},
            {"tensors", nlohmann::json::object()}};
        flush();
    }

    bool enabled() const noexcept { return !directory_.empty(); }

    void request(nlohmann::json value) {
        if (!enabled())
            return;
        metadata_["request"] = std::move(value);
        flush();
    }

    template <class T>
    void tensor(const std::string& name, const std::vector<T>& values,
                const std::vector<std::int64_t>& shape) {
        static_assert(std::is_same_v<T, float> || std::is_same_v<T, std::int32_t>);
        if (!enabled())
            return;
        std::size_t count = 1;
        for (const auto dimension : shape) {
            if (dimension <= 0)
                throw std::runtime_error("LTX-2 trace received an invalid tensor dimension");
            count *= static_cast<std::size_t>(dimension);
        }
        if (count != values.size())
            throw std::runtime_error("LTX-2 trace tensor shape does not match its buffer");
        const std::string dtype = std::is_same_v<T, float> ? "float32" : "int32";
        const auto filename = name + (std::is_same_v<T, float> ? ".f32" : ".i32");
        std::ofstream stream(directory_ / filename, std::ios::binary | std::ios::trunc);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream.write(reinterpret_cast<const char*>(values.data()),
                     static_cast<std::streamsize>(values.size() * sizeof(T)));
        stream.close();
        metadata_["tensors"][name] = {{"file", filename},
                                      {"dtype", dtype},
                                      {"shape", shape},
                                      {"elements", values.size()},
                                      {"bytes", values.size() * sizeof(T)}};
        flush();
    }

    void complete() {
        if (!enabled())
            return;
        metadata_["status"] = "complete";
        flush();
    }

  private:
    void flush() const {
        const auto temporary = directory_ / ".trace.json.tmp";
        std::ofstream stream(temporary, std::ios::trunc);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        stream << metadata_.dump(2) << '\n';
        stream.close();
        std::filesystem::rename(temporary, directory_ / "trace.json");
    }
    std::filesystem::path directory_;
    nlohmann::json metadata_;
};

} // namespace trtmc::ltx2
