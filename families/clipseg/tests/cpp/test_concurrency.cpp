/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "core/runtime/bundle/bundle_format.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <new>
#include <nlohmann/json.hpp>
#include <thread>

namespace {
constexpr int kSide = 32;
constexpr std::size_t kMaskCount = kSide * kSide;
struct CopyProbe {
    std::atomic<bool> entered{false}, contender_ready{false}, contender_entered{false};
    std::atomic<bool> overlap{false};
};
thread_local CopyProbe* pending_copy = nullptr;
thread_local std::size_t allocation_limit = std::numeric_limits<std::size_t>::max();

void observe_copy_allocation() {
    auto& probe = *pending_copy;
    pending_copy = nullptr;
    probe.entered = true;
    while (!probe.contender_ready.load())
        std::this_thread::yield();
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(250);
    while (!probe.contender_entered.load() && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    probe.overlap = probe.contender_entered.load();
}
} // namespace

// Observe the real result-vector allocation, after the mask backend returns and
// before its bytes are copied. Thread-local output avoids races in broken-lock
// negative controls; the second request entering here is itself the violation.
void* operator new(std::size_t size) {
    if (size > allocation_limit)
        throw std::bad_alloc();
    auto* memory = std::malloc(size ? size : 1);
    if (!memory)
        throw std::bad_alloc();
    if (pending_copy && size == kMaskCount * sizeof(float))
        observe_copy_allocation();
    return memory;
}
void operator delete(void* memory) noexcept {
    std::free(memory);
}
void operator delete(void* memory, std::size_t) noexcept {
    std::free(memory);
}

namespace {
struct Calls {
    std::atomic<int> active{0}, overlaps{0}, forwards{0};
    CopyProbe* copy_probe = nullptr;
};

class Module final : public trtmc::ITrtModule {
  public:
    Module(bool text, Calls& calls) : text_(text), calls_(calls) {}
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls_.forwards;
        // Per-thread storage avoids a data race even in the unfixed pipeline;
        // the overlap counter independently detects broken engine transactions.
        static thread_local float output;
        static thread_local std::array<float, kMaskCount> masks;
        if (text_) {
            if (calls_.active.fetch_add(1) != 0)
                ++calls_.overlaps;
            output = static_cast<const int32_t*>(inputs.at("input_ids").data)[0];
            if (calls_.copy_probe && output == 13.0F)
                calls_.copy_probe->contender_entered = true;
        } else {
            output = *static_cast<const float*>(inputs.at("conditional_embeddings").data) +
                     *static_cast<const float*>(inputs.at("pixel_values").data);
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
        if (!text_)
            --calls_.active;
        if (!text_) {
            masks.fill(output / 32.0F);
            if (calls_.copy_probe &&
                *static_cast<const float*>(inputs.at("conditional_embeddings").data) == 12.0F)
                pending_copy = calls_.copy_probe;
            return {{"masks", trtmc::Tensor{masks.data(), {kSide, kSide}, trtmc::DType::kFloat32}}};
        }
        return {{text_ ? "conditional_embeddings" : "masks",
                 trtmc::Tensor{&output, {1}, trtmc::DType::kFloat32}}};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return true; }
    bool has_output(const std::string&) const override { return true; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {1}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {1};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    bool text_;
    Calls& calls_;
};

class Backend final : public trtmc::IBackend {
  public:
    Calls calls;
    std::unique_ptr<trtmc::ITrtModule> create_module(const void* plan, std::size_t,
                                                     const trtmc::ModuleCreateOptions&) override {
        return std::make_unique<Module>(*static_cast<const char*>(plan) == 't', calls);
    }
    std::unique_ptr<trtmc::ITrtModule>
    create_module_prebound(const void*, std::size_t, const trtmc::ModuleCreateOptions&,
                           const std::vector<trtmc::ModuleExternalBinding>&) override {
        return nullptr;
    }
    trtmc::BackendDualProfileModules
    create_dual_profile_modules(const void*, std::size_t,
                                const trtmc::ModuleCreateOptions&) override {
        return {};
    }
    const char* name() const override { return "trt"; }
};

void write_bundle(const std::filesystem::path& path) {
    const std::string tokenizer =
        R"json({"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":{"type":"Sequence","normalizers":[{"type":"NFC"},{"type":"Replace","pattern":{"Regex":"\\s+"},"content":" "},{"type":"Lowercase"}]},"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"<\\|startoftext\\|>|<\\|endoftext\\|>|'s|'t|'re|'ve|'m|'ll|'d|[\\p{L}]+|[\\p{N}]|[^\\s\\p{L}\\p{N}]+"},"behavior":"Removed","invert":true},{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true}]},"post_processor":null,"decoder":{"type":"ByteLevel","add_prefix_space":true,"trim_offsets":true,"use_regex":true},"model":{"type":"BPE","dropout":null,"unk_token":null,"continuing_subword_prefix":null,"end_of_word_suffix":"</w>","fuse_unk":false,"byte_fallback":false,"vocab":{"a":0,"c":1,"f":2,"i":3,"©":4,"¿":5,"Ã":6,"Ì":7,"Î":8,"Ï":9,"ĥ":10,"ĩ":11,"a</w>":12,"c</w>":13,"f</w>":14,"i</w>":15,"©</w>":16,"¿</w>":17,"Ã</w>":18,"Ì</w>":19,"Î</w>":20,"Ï</w>":21,"ĥ</w>":22,"ĩ</w>":23},"merges":[]}})json";
    const std::string config =
        R"({"image_size":32,"image_mean":[0,0,0],"image_std":[1,1,1],"max_text_len":16,"projection_dim":1})";
    const std::vector<std::pair<std::string, std::string>> sections{{"runtime.json", config},
                                                                    {"tokenizer.json", tokenizer},
                                                                    {"text.plan", "t"},
                                                                    {"mask.plan", "m"}};
    nlohmann::json header{{"format", 1},
                          {"family", "clipseg"},
                          {"task", "image_text_to_foreground_probability_map"},
                          {"backend", "trt"}};
    std::string payload;
    for (const auto& [name, value] : sections) {
        header["sections"][name] = {{"offset", payload.size()}, {"length", value.size()}};
        payload += value;
    }
    const auto json = header.dump();
    std::ofstream file(path, std::ios::binary);
    file.write(reinterpret_cast<const char*>(trtmc::kBundleMagic), 8);
    for (int shift = 0; shift < 64; shift += 8)
        file.put(static_cast<char>((static_cast<std::uint64_t>(json.size()) >> shift) & 255));
    file << json << payload;
    if (!file)
        throw std::runtime_error("cannot write concurrency fixture");
}

using ProbabilityMap = trtmc::internal::IImageTextToForegroundProbabilityMap;
trtmc::internal::ImageTextToForegroundProbabilityMapRequest request(const float (&pixels)[3],
                                                                    std::string_view text) {
    return {{pixels, sizeof(pixels), 1, 1, 3, trtmc::internal::ImageFormat::Float32}, text};
}

bool rejects_invalid(ProbabilityMap& task, Calls& calls) {
    const auto before = calls.forwards.load();
    const float pixels[] = {0, 0, 0};
    auto valid = request(pixels, "a");
    auto rejected = [&](trtmc::internal::ImageTextToForegroundProbabilityMapRequest input) {
        try {
            (void)task.run(input, {});
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    auto bad = valid;
    bad.image.byte_size--;
    if (!rejected(bad))
        return false;
    alignas(float) unsigned char bytes[sizeof(pixels) + 1]{};
    bad = valid;
    bad.image.data = bytes + 1;
    if (!rejected(bad))
        return false;
    bad = valid;
    bad.image.data = nullptr;
    if (!rejected(bad))
        return false;
    bad = valid;
    bad.image.width = UINT32_MAX;
    if (!rejected(bad))
        return false;
    bad = valid;
    bad.text = {};
    if (!rejected(bad))
        return false;
    const float not_finite[] = {0, std::numeric_limits<float>::quiet_NaN(), 0};
    if (!rejected(request(not_finite, "a")))
        return false;
    const trtmc::internal::ConfigEntry field{"unknown", std::int64_t{1}};
    try {
        (void)task.run(valid, {&field, 1});
        return false;
    } catch (const trtmc::internal::ConfigError&) {
    }
    std::string long_prompt;
    for (int i = 0; i < 32; ++i)
        long_prompt += "a ";
    try {
        (void)task.run(request(pixels, long_prompt), {});
        return false;
    } catch (const trtmc::internal::ConfigError&) {
    }
    if (calls.forwards != before)
        return false;
    const auto good = task.run(valid, {});
    const std::uint8_t rgb[] = {0, 0, 0};
    auto raw = valid;
    raw.image = {rgb, sizeof(rgb), 1, 1, 3, trtmc::internal::ImageFormat::UInt8};
    const auto as_bytes = task.run(raw, {});
    return good.probabilities.rows == kSide && good.probabilities.columns == kSide &&
           good.probabilities.values == as_bytes.probabilities.values &&
           good.probabilities.values.front() * 32.0F == 12.0F;
}

bool byte_input_workspace_is_bounded(ProbabilityMap& task) {
    for (const auto shape : {std::array<std::uint32_t, 2>{8192, 8}, {256, 256}}) {
        std::vector<std::uint8_t> image(static_cast<std::size_t>(shape[0]) * shape[1] * 3, 64);
        trtmc::internal::ImageTextToForegroundProbabilityMapRequest input{
            {image.data(), image.size(), shape[0], shape[1], 3,
             trtmc::internal::ImageFormat::UInt8},
            "a"};
        struct Bound {
            Bound() { allocation_limit = 128 * 1024; }
            ~Bound() { allocation_limit = std::numeric_limits<std::size_t>::max(); }
        } bound;
        try {
            const auto result = task.run(input, {});
            if (result.probabilities.values.size() != kMaskCount ||
                std::abs(result.probabilities.values.front() * 32.0F - (12.0F + 64.0F / 255.0F)) >
                    1e-6F)
                return false;
        } catch (const std::bad_alloc&) {
            std::cerr << "CLIPSeg byte-input workspace exceeded the allocation bound\n";
            return false;
        }
    }
    return true;
}

bool copy_is_serialized(ProbabilityMap& pipeline, Calls& calls) {
    CopyProbe probe;
    calls.copy_probe = &probe;
    const float pixels[] = {0, 0, 0};
    std::atomic<bool> first_completed{false};
    std::thread first([&] {
        pipeline.run(request(pixels, "a"), {});
        first_completed = true;
    });
    std::thread contender([&] {
        while (!probe.entered.load() && !first_completed.load())
            std::this_thread::yield();
        if (!probe.entered.load())
            return;
        probe.contender_ready = true;
        pipeline.run(request(pixels, "c"), {});
    });
    first.join();
    contender.join();
    calls.copy_probe = nullptr;
    return probe.entered && probe.contender_entered && !probe.overlap;
}
} // namespace

int main() {
    char directory[] = "/tmp/trtmc-clipseg-concurrency-XXXXXX";
    if (!mkdtemp(directory))
        return 1;
    const auto path = std::filesystem::path(directory) / "fixture.bundle";
    write_bundle(path);
    Backend backend;
    const trtmc::BundleReader reader(path.string());
    std::unique_ptr<trtmc::ITask> family(trtmc_create_family({reader, backend}));
    auto* model = dynamic_cast<trtmc::internal::IModel*>(family.get());
    if (!model)
        return 1;
    auto table = model->task_bindings();
    if (table.size() != 1 || table[0].key.id != ProbabilityMap::kTask || table[0].key.major != 1 ||
        table[0].key.minor != 0)
        return 1;
    auto* pipeline = static_cast<ProbabilityMap*>(table[0].implementation);
    if (!pipeline || !rejects_invalid(*pipeline, backend.calls) ||
        !byte_input_workspace_is_bounded(*pipeline))
        return 1;
    std::atomic<bool> start{false};
    std::atomic<int> failures{0};
    std::vector<std::thread> threads;
    for (int index = 0; index < 8; ++index)
        threads.emplace_back([&, index] {
            while (!start.load())
                std::this_thread::yield();
            for (int call = 0; call < 8; ++call) {
                const auto value = static_cast<float>(index + call) / 255.0F;
                const float pixels[] = {value, value, value};
                const bool first = (index + call) % 2 == 0;
                const auto result = pipeline->run(request(pixels, first ? "a" : "c"), {});
                const float expected = (first ? 12.0F : 13.0F) + value;
                if (result.probabilities.values.size() != kMaskCount ||
                    std::abs(result.probabilities.values[0] * 32.0F - expected) > 1e-6F)
                    ++failures;
            }
        });
    start = true;
    for (auto& thread : threads)
        thread.join();
    if (!copy_is_serialized(*pipeline, backend.calls)) {
        std::cerr << "another request entered before the final mask copy\n";
        ++failures;
    }
    std::filesystem::remove_all(directory);
    if (failures || backend.calls.active || backend.calls.overlaps) {
        std::cerr << "concurrent engine transactions overlapped or mixed request results\n";
        return 1;
    }
}
