/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/molmo2/runtime/preprocess.h"
#include "families/molmo2/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <nlohmann/json.hpp>
#include <sys/mman.h>

namespace {
using namespace trtmc;
using namespace trtmc::internal;
void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
class Module final : public ITrtModule {
  public:
    unsigned calls = 0;
    bool short_cache = false;
    bool static_past = false;
    bool bad_logits = false;
    bool bad_features = false;
    std::vector<int> last_prefix;
    std::vector<float> logits = std::vector<float>(128, 0.F);
    std::vector<std::uint16_t> cache = std::vector<std::uint16_t>(2048 * 2);
    std::vector<float> features;
    TensorMap forward(const TensorMap& in) override {
        ++calls;
        const auto& p = in.at("pixels");
        const auto& pool = in.at("pooling");
        check(p.shape.size() == 3 && p.shape[0] >= 2 && p.shape[0] <= 9 && p.shape[1] == 729 &&
                  p.shape[2] == 588 && pool.shape.size() == 2 && pool.shape[1] == 4,
              "invalid visual tiling or pooling");
        features.assign(static_cast<std::size_t>(pool.shape[0]) * 2, .25F);
        return {{"features",
                 {features.data(), {pool.shape[0], bad_features ? 1 : 2}, DType::kFloat32}}};
    }
    void forward_async(const TensorMap& in) override {
        ++calls;
        const auto& embed = in.at("embeddings");
        const auto& pos = in.at("positions");
        check(embed.shape.size() == 2 && embed.shape[1] == 2 && pos.shape[0] == embed.shape[0],
              "decoder embeddings or positions differ");
        const auto* values = static_cast<const float*>(embed.data);
        last_prefix.clear();
        for (int i = 0; i < pos.shape[0]; ++i) {
            const auto v = values[i * 2];
            last_prefix.push_back(static_cast<int>(v));
            if (last_prefix.back() == 151938)
                check(v - 151938.F == .25F, "missing visual feature injection");
        }
        std::fill(logits.begin(), logits.end(), 0.F);
        logits[static_cast<const int32_t*>(pos.data)[0] == 0 ? 65 : 2] = 1.F;
    }
    bool has_input(const std::string& n) const override {
        return n == "past_k_0" || n == "past_v_0";
    }
    bool has_output(const std::string& n) const override {
        return n == "logits" || n == "new_k_0" || n == "new_v_0";
    }
    DType tensor_dtype(const std::string& n) const override {
        return n == "logits" ? DType::kFloat32 : DType::kBFloat16;
    }
    std::vector<int64_t> tensor_shape(const std::string& n) const override {
        if (n == "logits")
            return {1, bad_logits ? 127 : 128};
        if (has_input(n) || has_output(n))
            return {short_cache ? 1 : 2048, 2};
        return {};
    }
    void* device_ptr(const std::string& n) const override {
        return n == "logits" ? static_cast<void*>(const_cast<float*>(logits.data()))
                             : static_cast<void*>(const_cast<std::uint16_t*>(cache.data()));
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return {}; }
    std::vector<TensorInfo> output_info() const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector which) const override {
        return {which == ProfileShapeSelector::kMin ? 1 : 2048, 2};
    }
    int32_t optimization_profile_count() const override { return 1; }

    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 0; }
    bool input_is_dynamic(const std::string& name) const override {
        return has_input(name) && !static_past;
    }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}
};
class Backend final : public IBackend {
  public:
    Module *vision{}, *prefill{}, *decode{};
    std::unique_ptr<ITrtModule> create_module(const void*, std::size_t,
                                              const ModuleCreateOptions&) override {
        auto p = std::make_unique<Module>();
        vision = p.get();
        return p;
    }
    BackendDualProfileModules create_dual_profile_modules(const void*, std::size_t,
                                                          const ModuleCreateOptions&) override {
        auto a = std::make_unique<Module>(), b = std::make_unique<Module>();
        prefill = a.get();
        decode = b.get();
        return {std::move(a), std::move(b)};
    }
    std::unique_ptr<ITrtModule>
    create_module_prebound(const void*, std::size_t, const ModuleCreateOptions&,
                           const std::vector<ModuleExternalBinding>&) override {
        return {};
    }
    const char* name() const override { return "test"; }
};
} // namespace

namespace {
std::size_t allocation_limit = SIZE_MAX;
}
void* operator new(std::size_t size) {
    if (size >= allocation_limit)
        throw std::bad_alloc();
    if (void* data = std::malloc(size ? size : 1))
        return data;
    throw std::bad_alloc();
}
void operator delete(void* data) noexcept {
    std::free(data);
}
void operator delete(void* data, std::size_t) noexcept {
    std::free(data);
}
// The real family calls CUDA only for cache allocation, copying and synchronization.
// These test symbols make those operations available on ordinary CPU CI hosts.
extern "C" cudaError_t CUDARTAPI cudaMalloc(void** out, size_t size) {
    *out = std::malloc(size);
    return *out ? cudaSuccess : cudaErrorMemoryAllocation;
}
extern "C" cudaError_t CUDARTAPI cudaFree(void* p) {
    std::free(p);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemsetAsync(void* p, int v, size_t n, cudaStream_t) {
    std::memset(p, v, n);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, size_t n,
                                                 cudaMemcpyKind, cudaStream_t) {
    std::memcpy(dst, src, n);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) {
    return cudaSuccess;
}
int main(int argc, char** argv) {
    try {
        if (argc != 2)
            return 2;
        Backend backend;
        BundleReader reader(argv[1]);
        const auto bytes = reader.read_section("tokenizer.json");
        const auto source = nlohmann::json::parse(bytes.begin(), bytes.end());
        {
            auto metadata = source;
            auto alias = metadata.at("added_tokens").front();
            const std::string long_spelling(4096, 'x');
            alias["id"] = 151946;
            alias["content"] = long_spelling;
            metadata["added_tokens"].push_back(alias);
            alias["content"] = "<q>";
            metadata["added_tokens"].push_back(alias);
            const auto wire = metadata.dump();
            const auto encoder = trtmc::molmo2::CreateBpeTokenizer(wire.data(), wire.size(), false);
            check(encoder->token_for_id(151946) == "<q>", "display spelling did not change");
            encoder->validate_prompt_size(long_spelling.size(), 1);
            check(encoder->encode(long_spelling) == std::vector<int32_t>{151946},
                  "the longer still-matchable spelling must remain valid for one token");
        }
        for (const auto suffix : {false, true}) {
            auto description = source;
            if (suffix)
                description["model"]["end_of_word_suffix"] = "!";
            else
                description["model"]["merges"] =
                    nlohmann::json::array({nlohmann::json::array({"a", "b"})});
            const auto json = description.dump();
            auto alternate = trtmc::molmo2::CreateBpeTokenizer(json.data(), json.size(), false);
            alternate->validate_prompt_size(32U << 20, 2048);
        }
        std::unique_ptr<ITask> family(trtmc_create_family({reader, backend}));
        auto bindings = dynamic_cast<IModel&>(*family).task_bindings();
        check(bindings.size() == 2 && bindings[0].key.id == IImagesTextToText::kTask &&
                  bindings[1].key.id == ITextContinuation::kTask,
              "wrong capabilities");
        auto& image = *static_cast<IImagesTextToText*>(bindings[0].implementation);
        auto& text = *static_cast<ITextContinuation*>(bindings[1].implementation);
        const std::uint8_t rgb[12] = {255, 0, 0, 255, 0, 0, 255, 0, 0, 255, 0, 0};
        ImagesTextPart parts[] = {ImageView{rgb, sizeof(rgb), 2, 2, 3, ImageFormat::UInt8},
                                  TextPartView{"hello"}};
        ImagesTextMessage msg{MessageRole::User, parts};
        ImagesTextToTextRequest req{{&msg, 1}};
        const std::array<int32_t, 2> ids{8, 11};
        auto raw = TextContinuationRequest{std::string_view("hello")};
        auto pref = TextContinuationRequest{Span<const int32_t>{ids.data(), ids.size()}};
        check(text.run(raw, {}).token_ids == std::vector<int32_t>({65, 2}) &&
                  backend.prefill->last_prefix.front() == 1 && !backend.vision->calls,
              "raw text must honor BOS and EOS without vision");
        auto raw_ids = backend.prefill->last_prefix;
        for (const auto mode : {"auto", "raw", "chat"}) {
            const ConfigEntry compatibility{"generation_mode", std::string_view{mode}};
            check(text.run(raw, {&compatibility, 1}).text == "A" &&
                      backend.prefill->last_prefix == raw_ids,
                  "generation_mode alone must preserve the original raw prefix");
        }
        const ConfigEntry chat{"use_chat_template", true};
        const auto rendered = text.run(raw, {&chat, 1});
        check(rendered.text == "A" && raw_ids != backend.prefill->last_prefix,
              "user template must change a raw prefix");
        check(text.run(pref, {}).text == "A" &&
                  backend.prefill->last_prefix == std::vector<int>({8, 11}),
              "pretokenized IDs must bypass template and BOS insertion");
        const ConfigEntry invalid_seed{"seed", int64_t(INT32_MAX) + 1};
        const auto pre = backend.prefill->calls;
        try {
            (void)text.run(raw, {&invalid_seed, 1});
            throw std::runtime_error("invalid seed accepted");
        } catch (const ConfigError&) {
        }
        const std::int32_t bad_id = -1;
        try {
            (void)text.run({Span<const int32_t>{&bad_id, 1}}, {});
            throw std::runtime_error("invalid input ID accepted");
        } catch (const std::invalid_argument&) {
        }
        msg.role = MessageRole::System;
        try {
            (void)image.run(req, {});
            throw std::runtime_error("invalid role accepted");
        } catch (const std::invalid_argument&) {
        }
        msg.role = MessageRole::User;
        parts[1] = TextPartView{"<frame_start>"};
        try {
            (void)image.run(req, {});
            throw std::runtime_error("unbound frame accepted");
        } catch (const std::invalid_argument&) {
        }
        parts[1] = TextPartView{"<shadow-patch-alias>"};
        try {
            (void)image.run(req, {});
            throw std::runtime_error("image accepted an aliased media ID");
        } catch (const std::invalid_argument&) {
        }
        try {
            (void)text.run({std::string_view("<shadow-patch-alias>")}, {});
            throw std::runtime_error("text accepted an aliased media ID");
        } catch (const std::invalid_argument&) {
        }
        parts[1] = TextPartView{"hello"};
        check(backend.prefill->calls == pre && !backend.vision->calls,
              "invalid requests reached engines");
        const std::size_t huge = 32U << 20;
        void* unavailable = mmap(nullptr, huge, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        check(unavailable != MAP_FAILED, "cannot reserve guard mapping");
        bool rejected = false;
        try {
            (void)text.run({std::string_view(static_cast<const char*>(unavailable), huge)}, {});
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        const auto too_long =
            std::string_view(static_cast<const char*>(unavailable), 256 * 1024 + 1);
        parts[1] = TextPartView{too_long};
        bool rejected_image = false;
        try {
            (void)image.run(req, {});
        } catch (const std::invalid_argument&) {
            rejected_image = true;
        }
        parts[1] = TextPartView{"hello"};
        check(rejected_image && !backend.vision->calls,
              "oversized image instruction reached vision");
        munmap(unavailable, huge);
        check(rejected, "oversized raw string touched borrowed data");
        backend.vision->bad_features = true;
        rejected = false;
        try {
            (void)image.run(req, {});
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected && backend.prefill->calls == pre, "malformed vision output reached decoder");
        backend.vision->bad_features = false;
        backend.prefill->static_past = true;
        const auto calls = backend.prefill->calls;
        rejected = false;
        try {
            (void)text.run(pref, {});
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected && backend.prefill->calls == calls,
              "static past with wrong row count reached the decoder");
        backend.prefill->static_past = false;
        backend.prefill->bad_logits = true;
        rejected = false;
        try {
            (void)text.run(pref, {});
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected, "short logits reached the host transfer");
        backend.prefill->bad_logits = false;
        backend.prefill->short_cache = true;
        rejected = false;
        try {
            (void)text.run(pref, {});
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected, "undersized cache copied");
        backend.prefill->short_cache = false;
        const ConfigEntry eos{"eos_token_id", std::int64_t{65}};
        const auto visual = image.run(req, {&eos, 1});
        check(visual.token_ids == std::vector<int32_t>{65} && visual.text.empty() &&
                  backend.vision->calls == 2 &&
                  std::count(backend.prefill->last_prefix.begin(),
                             backend.prefill->last_prefix.end(), 151938) > 196,
              "vision rows, EOS override or recovery incorrect");
        std::array<float, 12> normalized{};
        std::transform(rgb, rgb + 12, normalized.begin(),
                       [](std::uint8_t n) { return static_cast<float>(n) / 255.F; });
        const auto bytes_result = trtmc::molmo2::preprocess(rgb, 2, 2),
                   float_result = trtmc::molmo2::preprocess(normalized.data(), 2, 2);
        check(bytes_result.pixels == float_result.pixels &&
                  bytes_result.pooling == float_result.pooling,
              "byte resize differs from normalized float resize");
        const std::vector<std::uint8_t> large(2048 * 1024 * 3, 127);
        parts[0] = ImageView{large.data(), large.size(), 1024, 2048, 3, ImageFormat::UInt8};
        allocation_limit = large.size() * sizeof(float);
        const auto bounded = image.run(req, {&eos, 1});
        allocation_limit = SIZE_MAX;
        check(bounded.token_ids == std::vector<int32_t>{65},
              "large input should keep only resized tiles");
        const auto direct_text =
            dynamic_cast<ITextGeneration&>(*family).generate("<frame_start>", {});
        const auto direct_image = dynamic_cast<IVisionLanguageGeneration&>(*family).generate(
            "literal <frame_start>", normalized.data(), 2, 2, {});
        check(direct_text.text == "A" && direct_image.text == "A",
              "legacy generation must retain checkpoint media spellings");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
