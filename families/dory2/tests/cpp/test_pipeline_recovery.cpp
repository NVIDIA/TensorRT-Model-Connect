/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// CPU-backed runtime recovery contract for Dory2 Pipeline: exercises the real
// plugin.cpp orchestration (multi-chunk prefill, per-loop recurrent execution,
// CudaEvent RAII, StreamDrainGuard, and Lease ordering) against fake dual-profile
// ITrtModule engines with distinct CUDA streams and in-flight fault injection.

#include "families/dory2/runtime/gdp_kernels.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/config.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iostream>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc {

struct BundleReader::File {};

namespace {

std::unordered_map<std::string, std::string>& bundle_sections() {
    static std::unordered_map<std::string, std::string> sections;
    return sections;
}

} // namespace

BundleReader::BundleReader(std::string bundle_path) : path_(std::move(bundle_path)) {
    for (const auto& [name, body] : bundle_sections())
        info_.sections.emplace_back(name, 0U, body.size());
}

const BundleSectionInfo* BundleReader::find_section(std::string_view name) const noexcept {
    for (const auto& entry : info_.sections) {
        if (entry.name == name)
            return &entry;
    }
    return nullptr;
}

std::vector<char> BundleReader::read_section(std::string_view name) const {
    const auto& sections = bundle_sections();
    const auto it = sections.find(std::string(name));
    if (it == sections.end())
        throw std::runtime_error("missing test bundle section: " + std::string(name));
    return {it->second.begin(), it->second.end()};
}

namespace dory2 {
void initialize_gdp_kernels(const char*) {}
} // namespace dory2

} // namespace trtmc

namespace {

using Json = nlohmann::json;
using Shape = std::vector<std::int64_t>;
using trtmc::DType;
using trtmc::ProfileShapeSelector;
using trtmc::Tensor;
using trtmc::TensorInfo;
using trtmc::TensorMap;
using trtmc::internal::ConfigEntry;
using trtmc::internal::ConfigError;
using trtmc::internal::ConfigView;
using trtmc::internal::ITextContinuation;
using trtmc::internal::TextContinuationRequest;

struct CudaShimState {
    std::set<void*> live_allocs;
    std::set<cudaEvent_t> live_events;
    std::vector<cudaStream_t> synced_streams;
    std::function<void(cudaStream_t)> on_stream_sync;

    void clear_sync_log() { synced_streams.clear(); }
};

CudaShimState& cuda_shim() {
    static CudaShimState state;
    return state;
}

void check(bool cond, const char* msg) {
    if (!cond)
        throw std::runtime_error(msg);
}

std::string utf8_cp(std::uint32_t cp) {
    if (cp < 0x80U)
        return {static_cast<char>(cp)};
    if (cp < 0x800U)
        return {static_cast<char>(0xC0U | (cp >> 6U)), static_cast<char>(0x80U | (cp & 0x3FU))};
    return {static_cast<char>(0xE0U | (cp >> 12U)), static_cast<char>(0x80U | ((cp >> 6U) & 0x3FU)),
            static_cast<char>(0x80U | (cp & 0x3FU))};
}

constexpr std::string_view kTekkenPattern =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|)"
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|)"
    R"(\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

Json make_tokenizer_json() {
    std::vector<std::uint8_t> direct;
    auto push = [&](std::uint8_t lo, std::uint8_t hi) {
        for (int b = lo; b <= hi; ++b)
            direct.push_back(static_cast<std::uint8_t>(b));
    };
    push(33, 126);
    push(161, 172);
    push(174, 255);
    std::array<bool, 256> is_direct{};
    for (std::uint8_t b : direct)
        is_direct[b] = true;

    Json vocab = Json::object();
    int next_id = 0;
    vocab["<unk>"] = next_id++;
    vocab["<s>"] = next_id++;
    vocab["</s>"] = next_id++;
    std::uint32_t extra = 0;
    for (int b = 0; b < 256; ++b) {
        const std::uint32_t cp = is_direct[static_cast<std::size_t>(b)]
                                     ? static_cast<std::uint32_t>(b)
                                     : (256U + extra++);
        vocab[utf8_cp(cp)] = next_id++;
    }
    auto make_added = [](int id, const char* content) {
        return Json{{"id", id},        {"content", content}, {"single_word", false},
                    {"lstrip", false}, {"rstrip", false},    {"normalized", false},
                    {"special", true}};
    };
    return {
        {"version", "1.0"},
        {"truncation", nullptr},
        {"padding", nullptr},
        {"normalizer", nullptr},
        {"post_processor", nullptr},
        {"pre_tokenizer",
         {{"type", "Sequence"},
          {"pretokenizers", Json::array({{{"type", "Split"},
                                          {"pattern", {{"Regex", std::string(kTekkenPattern)}}},
                                          {"behavior", "Isolated"},
                                          {"invert", false}},
                                         {{"type", "ByteLevel"},
                                          {"add_prefix_space", false},
                                          {"trim_offsets", true},
                                          {"use_regex", false}}})}}},
        {"decoder",
         {{"type", "ByteLevel"},
          {"add_prefix_space", true},
          {"trim_offsets", true},
          {"use_regex", true}}},
        {"added_tokens",
         Json::array({make_added(0, "<unk>"), make_added(1, "<s>"), make_added(2, "</s>")})},
        {"model",
         {{"type", "BPE"},
          {"dropout", nullptr},
          {"unk_token", nullptr},
          {"continuing_subword_prefix", nullptr},
          {"end_of_word_suffix", nullptr},
          {"fuse_unk", false},
          {"byte_fallback", false},
          {"ignore_merges", true},
          {"vocab", vocab},
          {"merges", Json::array()}}},
    };
}

constexpr std::int32_t kVocab = 259;
constexpr std::int32_t kHidden = 8;
constexpr std::int32_t kMaxLen = 24;
constexpr std::int32_t kMaxChunk = 4;
constexpr std::int32_t kLoops = 4;
constexpr std::int32_t kKvHeads = 2;
constexpr std::int32_t kHeadDim = 4;

void populate_test_bundle() {
    auto& sec = trtmc::bundle_sections();
    sec.clear();
    Json runtime = {
        {"vocab_size", kVocab},
        {"hidden_size", kHidden},
        {"eos_token_ids", Json::array({2})},
        {"max_cache_length", kMaxLen},
        {"max_prefill_chunk", kMaxChunk},
        {"layer_types", Json::array({"linear_attention", "full_attention", "linear_attention"})},
        {"n_input_layers", 1},
        {"n_recurrent_layers", 1},
        {"n_output_layers", 1},
        {"n_recurrent_loops", kLoops},
        {"num_key_value_heads", kKvHeads},
        {"head_dim", kHeadDim},
        {"conv_shape", Json::array({3, kHidden})},
        {"state_shape", Json::array({2, 4, 4})},
        {"decoder_mode", "modular_three_stage_dual_profile"},
    };
    sec["runtime.json"] = runtime.dump();
    sec["tokenizer.json"] = make_tokenizer_json().dump();
    sec["input.plan"] = "in";
    sec["recurrent.plan"] = "rec";
    sec["output.plan"] = "out";
}

struct TensorSpec {
    std::string name;
    DType dtype;
    Shape shape;
    Shape min_shape;
    Shape max_shape;
    bool is_input{true};
};

struct FaultControl {
    int fail_recurrent_after_calls{-1};
    int recurrent_calls{0};
    bool fail_output_forward{false};
    bool fail_backend_create_output{false};
};

class FakeStageModule final : public trtmc::ITrtModule {
  public:
    FakeStageModule(std::string stage, std::int32_t profile, cudaStream_t stream,
                    std::vector<TensorSpec> specs, FaultControl* faults)
        : stage_(std::move(stage)), profile_(profile), stream_(stream), specs_(std::move(specs)),
          faults_(faults), logits_(static_cast<std::size_t>(kVocab), 0.0F) {
        for (const auto& s : specs_) {
            by_name_[s.name] = s;
            TensorInfo info{s.name, s.shape, s.dtype, s.is_input};
            if (s.is_input)
                inputs_.push_back(info);
            else
                outputs_.push_back(info);
        }
    }

    TensorMap forward(const TensorMap& inputs) override {
        if (stage_ == "out" && faults_ != nullptr && faults_->fail_output_forward) {
            faults_->fail_output_forward = false;
            throw std::runtime_error("injected in-flight output stage failure");
        }
        forward_async(inputs);
        sync();
        TensorMap out;
        if (stage_ == "out")
            out["logits"] = Tensor{logits_.data(), {1, kVocab}, DType::kFloat32};
        return out;
    }

    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}

    void forward_async(const TensorMap& inputs) override {
        if (stage_ == "in") {
            const auto& tok = inputs.at("token_id");
            const auto* ids = static_cast<const std::int32_t*>(tok.data);
            const std::int64_t count = tok.shape.at(0);
            auto* state_in = static_cast<float*>(bound_.at("cache_state_0"));
            auto* state_out = static_cast<float*>(bound_.at("present_state_0"));
            auto* h_out = static_cast<std::uint16_t*>(bound_.at("input_h"));
            std::int32_t acc = static_cast<std::int32_t>(state_in[0]);
            for (std::int64_t i = 0; i < count; ++i)
                acc = (acc * 31 + ids[i]) & 0x7FFF;
            state_out[0] = static_cast<float>(acc);
            h_out[0] = static_cast<std::uint16_t>(acc & 0xFFFF);
            return;
        }
        if (stage_ == "rec") {
            const int call_idx = faults_ != nullptr ? faults_->recurrent_calls++ : 0;
            if (faults_ != nullptr && faults_->fail_recurrent_after_calls >= 0 &&
                call_idx == faults_->fail_recurrent_after_calls) {
                faults_->fail_recurrent_after_calls = -1;
                throw std::runtime_error("injected in-flight recurrent stage failure");
            }
            const auto cond_row = *static_cast<const std::int32_t*>(inputs.at("cond_row").data);
            const auto reentry = *static_cast<const std::int32_t*>(inputs.at("is_reentry").data);
            const auto kv_len = *static_cast<const std::int32_t*>(inputs.at("kv_len").data);
            const auto* cur = static_cast<const std::uint16_t*>(bound_.at("state"));
            const auto* in_h = static_cast<const std::uint16_t*>(bound_.at("input_h"));
            auto* nxt = static_cast<std::uint16_t*>(bound_.at("new_state"));
            auto* kv = static_cast<std::uint16_t*>(bound_.at("cache_k_1"));
            const std::uint32_t mixed =
                (static_cast<std::uint32_t>(cur[0]) + static_cast<std::uint32_t>(in_h[0]) +
                 static_cast<std::uint32_t>(cond_row * 7 + reentry * 13 + kv_len * 3) +
                 static_cast<std::uint32_t>(kv[0])) &
                0xFFFFU;
            kv[0] = static_cast<std::uint16_t>(mixed);
            nxt[0] = static_cast<std::uint16_t>(mixed);
            return;
        }
        if (stage_ == "out") {
            const auto cond_row = *static_cast<const std::int32_t*>(inputs.at("cond_row").data);
            const auto* cur = static_cast<const std::uint16_t*>(bound_.at("state"));
            const auto* s_in = static_cast<const float*>(bound_.at("cache_state_2"));
            auto* s_out = static_cast<float*>(bound_.at("present_state_2"));
            const std::int32_t mixed = (static_cast<std::int32_t>(cur[0]) +
                                        static_cast<std::int32_t>(s_in[0]) + cond_row * 17) &
                                       0x7FFF;
            s_out[0] = static_cast<float>(mixed);
            std::fill(logits_.begin(), logits_.end(), -1.0F);
            // Pick a deterministic printable non-EOS token in [36, 90].
            const std::int32_t winner = 36 + (mixed % 54);
            logits_[static_cast<std::size_t>(winner)] = 5.0F;
        }
    }

    void sync() override { (void)cudaStreamSynchronize(stream_); }
    cudaStream_t stream() const override { return stream_; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return profile_; }
    std::vector<TensorInfo> input_info() const override { return inputs_; }
    std::vector<TensorInfo> output_info() const override { return outputs_; }
    bool has_input(const std::string& name) const override {
        const auto it = by_name_.find(name);
        return it != by_name_.end() && it->second.is_input;
    }
    bool has_output(const std::string& name) const override {
        const auto it = by_name_.find(name);
        return it != by_name_.end() && !it->second.is_input;
    }
    DType tensor_dtype(const std::string& name) const override { return by_name_.at(name).dtype; }
    Shape tensor_shape(const std::string& name) const override { return by_name_.at(name).shape; }
    Shape input_profile_shape(const std::string& name, std::int32_t,
                              ProfileShapeSelector sel) const override {
        const auto& s = by_name_.at(name);
        return sel == ProfileShapeSelector::kMin ? s.min_shape : s.max_shape;
    }
    std::int32_t optimization_profile_count() const override { return 2; }
    void* device_ptr(const std::string& name) const override { return bound_.at(name); }
    void bind_external(const std::string& name, void* ptr) override { bound_[name] = ptr; }
    void bind_external(const std::string& name, void* ptr, const Shape&) override {
        bound_[name] = ptr;
    }
    std::int32_t input_rank(const std::string& name) const override {
        return static_cast<std::int32_t>(by_name_.at(name).shape.size());
    }
    bool input_is_dynamic(const std::string& name) const override {
        const auto& s = by_name_.at(name);
        return !s.min_shape.empty() && s.min_shape != s.max_shape;
    }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    std::string stage_;
    std::int32_t profile_{0};
    cudaStream_t stream_{nullptr};
    std::vector<TensorSpec> specs_;
    std::map<std::string, TensorSpec> by_name_;
    std::vector<TensorInfo> inputs_;
    std::vector<TensorInfo> outputs_;
    std::map<std::string, void*> bound_;
    FaultControl* faults_{nullptr};
    std::vector<float> logits_;
};

std::vector<TensorSpec> make_stage_specs(const std::string& stage, std::int64_t rows) {
    const Shape conv_shape{3, kHidden};
    const Shape state_shape{2, 4, 4};
    const Shape kv_shape{1, kKvHeads, kMaxLen, kHeadDim};
    if (stage == "in") {
        return {
            {"token_id", DType::kInt32, {rows}, {1}, {rows}, true},
            {"cache_conv_0", DType::kBFloat16, conv_shape, conv_shape, conv_shape, true},
            {"cache_state_0", DType::kFloat32, state_shape, state_shape, state_shape, true},
            {"input_h", DType::kBFloat16, {rows, kHidden}, {}, {}, false},
            {"present_conv_0", DType::kBFloat16, conv_shape, {}, {}, false},
            {"present_state_0", DType::kFloat32, state_shape, {}, {}, false},
        };
    }
    if (stage == "rec") {
        return {
            {"state", DType::kBFloat16, {rows, kHidden}, {1, kHidden}, {rows, kHidden}, true},
            {"input_h", DType::kBFloat16, {rows, kHidden}, {1, kHidden}, {rows, kHidden}, true},
            {"cond_row", DType::kInt32, {1}, {1}, {1}, true},
            {"is_reentry", DType::kInt32, {1}, {1}, {1}, true},
            {"cache_write_idx", DType::kInt32, {1}, {1}, {1}, true},
            {"kv_len", DType::kInt32, {1}, {1}, {1}, true},
            {"cache_k_1", DType::kBFloat16, kv_shape, kv_shape, kv_shape, true},
            {"cache_v_1", DType::kBFloat16, kv_shape, kv_shape, kv_shape, true},
            {"new_state", DType::kBFloat16, {rows, kHidden}, {}, {}, false},
            {"cache_k_out_1", DType::kBFloat16, kv_shape, {}, {}, false},
            {"cache_v_out_1", DType::kBFloat16, kv_shape, {}, {}, false},
        };
    }
    return {
        {"state", DType::kBFloat16, {rows, kHidden}, {1, kHidden}, {rows, kHidden}, true},
        {"cond_row", DType::kInt32, {1}, {1}, {1}, true},
        {"cache_conv_2", DType::kBFloat16, conv_shape, conv_shape, conv_shape, true},
        {"cache_state_2", DType::kFloat32, state_shape, state_shape, state_shape, true},
        {"logits", DType::kFloat32, {1, kVocab}, {}, {}, false},
        {"present_conv_2", DType::kBFloat16, conv_shape, {}, {}, false},
        {"present_state_2", DType::kFloat32, state_shape, {}, {}, false},
    };
}

class FaultInjectingBackend final : public trtmc::IBackend {
  public:
    explicit FaultInjectingBackend(FaultControl* faults) : faults_(faults) {}

    std::unique_ptr<trtmc::ITrtModule> create_module(const void*, size_t,
                                                     const trtmc::ModuleCreateOptions&) override {
        throw std::runtime_error("unexpected single-profile module call");
    }

    std::unique_ptr<trtmc::ITrtModule>
    create_module_prebound(const void*, size_t, const trtmc::ModuleCreateOptions&,
                           const std::vector<trtmc::ModuleExternalBinding>&) override {
        throw std::runtime_error("unexpected prebound module call");
    }

    trtmc::BackendDualProfileModules
    create_dual_profile_modules(const void* plan_data, size_t plan_size,
                                const trtmc::ModuleCreateOptions&) override {
        const std::string stage(static_cast<const char*>(plan_data), plan_size);
        if (stage == "out" && faults_ != nullptr && faults_->fail_backend_create_output)
            throw std::runtime_error("injected output backend creation failure");

        const auto stream_for = [](std::uintptr_t tag) {
            return reinterpret_cast<cudaStream_t>(tag);
        };
        cudaStream_t prefill_stream = nullptr;
        cudaStream_t decode_stream = nullptr;
        if (stage == "in") {
            prefill_stream = stream_for(0x101);
            decode_stream = stream_for(0x102);
        } else if (stage == "rec") {
            prefill_stream = stream_for(0x201);
            decode_stream = stream_for(0x202);
        } else {
            prefill_stream = stream_for(0x301);
            decode_stream = stream_for(0x302);
        }
        return {
            std::make_unique<FakeStageModule>(stage, 0, prefill_stream,
                                              make_stage_specs(stage, kMaxChunk), faults_),
            std::make_unique<FakeStageModule>(stage, 1, decode_stream, make_stage_specs(stage, 1),
                                              faults_),
        };
    }

    const char* name() const override { return "fake"; }

  private:
    FaultControl* faults_{nullptr};
};

ITextContinuation* as_text_task(trtmc::ITask* task) {
    auto* typed = dynamic_cast<ITextContinuation*>(task);
    check(typed != nullptr, "dory2 family must implement ITextContinuation");
    return typed;
}

trtmc::internal::TextResult run_tokens(ITextContinuation* task,
                                       const std::vector<std::int32_t>& prompt,
                                       std::int64_t num_loops, std::int64_t max_new,
                                       std::int64_t seed = -1) {
    TextContinuationRequest req;
    req.prefix = trtmc::Span<const std::int32_t>{prompt.data(), prompt.size()};
    const std::array<ConfigEntry, 4> entries{{
        {"max_new_tokens", max_new},
        {"num_loops", num_loops},
        {"temperature", 0.0},
        {"seed", seed},
    }};
    return task->run(req, ConfigView{entries.data(), entries.size()});
}

void verify_all_six_streams_drained(const std::vector<cudaStream_t>& log) {
    const std::array<std::uintptr_t, 6> expected{0x101, 0x102, 0x201, 0x202, 0x301, 0x302};
    for (const auto tag : expected) {
        const auto s = reinterpret_cast<cudaStream_t>(tag);
        check(std::find(log.begin(), log.end(), s) != log.end(),
              "StreamDrainGuard must synchronize every stage stream on in-flight exception");
    }
}

void test_in_flight_recurrent_failure_drains_before_lease_release_and_recovers() {
    populate_test_bundle();
    FaultControl faults;
    FaultInjectingBackend backend(&faults);
    trtmc::BundleReader reader("memory");
    std::unique_ptr<trtmc::ITask> pipeline(
        trtmc_create_family(trtmc::FamilyContext{reader, backend, 0}));
    auto* task = as_text_task(pipeline.get());

    // 9-token prompt exercises 4 + 4 + 1 multi-chunk prefill (trailing 1-token decode profile).
    const std::vector<std::int32_t> prompt{10, 11, 12, 13, 14, 15, 16, 17, 18};

    // Fail inside rec_prefill on loop 1 (after input_prefill and rec_prefill loop 0 already
    // submitted async GPU work onto their stage streams).
    faults.recurrent_calls = 0;
    faults.fail_recurrent_after_calls = 1;
    cuda_shim().clear_sync_log();

    bool lease_held_during_drain = false;
    bool probed_concurrent = false;
    const auto rec_prefill_stream = reinterpret_cast<cudaStream_t>(std::uintptr_t{0x201});
    cuda_shim().on_stream_sync = [&](cudaStream_t s) {
        if (s != rec_prefill_stream || probed_concurrent)
            return;
        probed_concurrent = true;
        try {
            (void)run_tokens(task, {10, 11}, 1, 2);
        } catch (const std::invalid_argument& err) {
            if (std::string(err.what()).find("active generation") != std::string::npos)
                lease_held_during_drain = true;
        }
    };

    bool caught = false;
    try {
        (void)run_tokens(task, prompt, 2, 3);
    } catch (const std::runtime_error& err) {
        caught = std::string(err.what()).find("injected in-flight recurrent") != std::string::npos;
    }
    cuda_shim().on_stream_sync = nullptr;

    check(caught, "injected in-flight recurrent failure must propagate");
    check(probed_concurrent, "recurrent prefill stream sync must execute during unwind");
    check(lease_held_during_drain,
          "Lease must remain held while StreamDrainGuard drains stage streams");
    verify_all_six_streams_drained(cuda_shim().synced_streams);

    // Subsequent multi-chunk requests on the SAME reused pipeline must match a fresh pipeline
    // across different loop depths.
    FaultControl fresh_faults;
    FaultInjectingBackend fresh_backend(&fresh_faults);
    std::unique_ptr<trtmc::ITask> fresh_pipeline(
        trtmc_create_family(trtmc::FamilyContext{reader, fresh_backend, 0}));
    auto* fresh_task = as_text_task(fresh_pipeline.get());

    for (const std::int64_t loops : {2, 4, 1}) {
        const auto reused = run_tokens(task, prompt, loops, 4);
        const auto fresh = run_tokens(fresh_task, prompt, loops, 4);
        check(reused.token_ids == fresh.token_ids && reused.text == fresh.text,
              "reused pipeline after in-flight recurrent failure must match fresh pipeline");
    }
}

void test_in_flight_output_failure_drains_before_lease_release_and_recovers() {
    populate_test_bundle();
    FaultControl faults;
    FaultInjectingBackend backend(&faults);
    trtmc::BundleReader reader("memory");
    std::unique_ptr<trtmc::ITask> pipeline(
        trtmc_create_family(trtmc::FamilyContext{reader, backend, 0}));
    auto* task = as_text_task(pipeline.get());

    const std::vector<std::int32_t> prompt{20, 21, 22, 23, 24};
    faults.fail_output_forward = true;
    cuda_shim().clear_sync_log();

    bool lease_held_during_drain = false;
    bool probed = false;
    const auto in_prefill_stream = reinterpret_cast<cudaStream_t>(std::uintptr_t{0x101});
    cuda_shim().on_stream_sync = [&](cudaStream_t s) {
        if (s != in_prefill_stream || probed)
            return;
        probed = true;
        try {
            (void)run_tokens(task, {20}, 1, 1);
        } catch (const std::invalid_argument& err) {
            if (std::string(err.what()).find("active generation") != std::string::npos)
                lease_held_during_drain = true;
        }
    };

    bool caught = false;
    try {
        (void)run_tokens(task, prompt, 3, 2);
    } catch (const std::runtime_error& err) {
        caught = std::string(err.what()).find("injected in-flight output") != std::string::npos;
    }
    cuda_shim().on_stream_sync = nullptr;

    check(caught, "injected in-flight output failure must propagate");
    check(probed && lease_held_during_drain,
          "StreamDrainGuard must drain all streams before releasing Lease on output failure");
    verify_all_six_streams_drained(cuda_shim().synced_streams);

    FaultControl fresh_faults;
    FaultInjectingBackend fresh_backend(&fresh_faults);
    std::unique_ptr<trtmc::ITask> fresh_pipeline(
        trtmc_create_family(trtmc::FamilyContext{reader, fresh_backend, 0}));
    auto* fresh_task = as_text_task(fresh_pipeline.get());

    const auto reused = run_tokens(task, prompt, 3, 3);
    const auto fresh = run_tokens(fresh_task, prompt, 3, 3);
    check(reused.token_ids == fresh.token_ids && reused.text == fresh.text,
          "reused pipeline after in-flight output failure must match fresh pipeline");
}

void test_constructor_failure_does_not_leak_event_or_device_memory() {
    populate_test_bundle();
    check(cuda_shim().live_events.empty() && cuda_shim().live_allocs.empty(),
          "precondition: no leaked CUDA resources");
    FaultControl faults;
    faults.fail_backend_create_output = true;
    FaultInjectingBackend backend(&faults);
    trtmc::BundleReader reader("memory");

    bool threw = false;
    try {
        std::unique_ptr<trtmc::ITask> pipeline(
            trtmc_create_family(trtmc::FamilyContext{reader, backend, 0}));
        (void)pipeline;
    } catch (const std::runtime_error& err) {
        threw = std::string(err.what()).find("injected output backend") != std::string::npos;
    }
    check(threw, "constructor failure must propagate");
    check(cuda_shim().live_events.empty(), "CudaEvent RAII must destroy event on ctor failure");
    check(cuda_shim().live_allocs.empty(), "DeviceTensor RAII must free buffers on ctor failure");
}

void test_seed_option_range_contract() {
    populate_test_bundle();
    FaultControl faults;
    FaultInjectingBackend backend(&faults);
    trtmc::BundleReader reader("memory");
    std::unique_ptr<trtmc::ITask> pipeline(
        trtmc_create_family(trtmc::FamilyContext{reader, backend, 0}));
    auto* task = as_text_task(pipeline.get());

    bool rejected_minus_two = false;
    try {
        (void)run_tokens(task, {10, 11}, 1, 2, -2);
    } catch (const ConfigError&) {
        rejected_minus_two = true;
    }
    check(rejected_minus_two, "seed=-2 must be rejected by ConfigError");
    const auto ok_entropy = run_tokens(task, {10, 11}, 1, 2, -1);
    check(ok_entropy.token_ids.size() == 2, "seed=-1 must be accepted");
}

} // namespace

extern "C" {

cudaError_t CUDARTAPI cudaMalloc(void** pointer, std::size_t size) {
    *pointer = std::malloc(size == 0 ? 1U : size);
    if (!*pointer)
        return cudaErrorMemoryAllocation;
    std::memset(*pointer, 0, size);
    cuda_shim().live_allocs.insert(*pointer);
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaFree(void* pointer) {
    if (pointer != nullptr) {
        cuda_shim().live_allocs.erase(pointer);
        std::free(pointer);
    }
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpy(void* dst, const void* src, std::size_t count, cudaMemcpyKind) {
    if (count > 0)
        std::memcpy(dst, src, count);
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemcpyAsync(void* dst, const void* src, std::size_t count, cudaMemcpyKind,
                                      cudaStream_t) {
    if (count > 0)
        std::memcpy(dst, src, count);
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaMemsetAsync(void* dst, int value, std::size_t count, cudaStream_t) {
    if (count > 0)
        std::memset(dst, value, count);
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventCreateWithFlags(cudaEvent_t* event, unsigned int) {
    auto* token = new int(1);
    *event = reinterpret_cast<cudaEvent_t>(token);
    cuda_shim().live_events.insert(*event);
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventDestroy(cudaEvent_t event) {
    if (event != nullptr) {
        cuda_shim().live_events.erase(event);
        delete reinterpret_cast<int*>(event);
    }
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaEventRecord(cudaEvent_t, cudaStream_t) {
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int) {
    return cudaSuccess;
}

cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t stream) {
    cuda_shim().synced_streams.push_back(stream);
    if (cuda_shim().on_stream_sync)
        cuda_shim().on_stream_sync(stream);
    return cudaSuccess;
}

const char* CUDARTAPI cudaGetErrorString(cudaError_t) {
    return "cuda_shim_error";
}

} // extern "C"

int main() {
    try {
        test_in_flight_recurrent_failure_drains_before_lease_release_and_recovers();
        test_in_flight_output_failure_drains_before_lease_release_and_recovers();
        test_constructor_failure_does_not_leak_event_or_device_memory();
        test_seed_option_range_contract();
        check(cuda_shim().live_events.empty() && cuda_shim().live_allocs.empty(),
              "all CUDA resources must be freed by end of test");
        std::cout << "test_dory2_pipeline_recovery: PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
