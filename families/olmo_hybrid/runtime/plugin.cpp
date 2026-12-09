/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/olmo_hybrid/runtime/sampler.h"
#include "families/olmo_hybrid/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/task.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::olmo_hybrid {
namespace {

using Json = nlohmann::json;
using Shape = std::vector<std::int64_t>;
constexpr auto kBF16 = DType::kBFloat16;
constexpr auto kFP32 = DType::kFloat32;

struct Config {
    std::int32_t vocab;
    std::int32_t eos;
    std::int32_t max_length;
    std::int32_t kv_width;
    std::vector<bool> full_attention;
    Shape conv_shape;
    Shape state_shape;
};

std::vector<char> section(const BundleReader& bundle, std::string_view name) {
    const auto* entry = bundle.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error("Olmo Hybrid bundle is missing section " + std::string(name));
    return bundle.read_section(name);
}

std::int32_t integer(const Json& value, std::int32_t low, std::int32_t high) {
    if (!value.is_number_integer() || value < low || value > high)
        throw std::runtime_error("Olmo Hybrid runtime.json integer is out of range");
    return value.get<std::int32_t>();
}

Config read_config(const BundleReader& reader) {
    const auto bytes = section(reader, "runtime.json");
    std::vector<std::unordered_set<std::string>> keys;
    const auto unique = [&](int, Json::parse_event_t event, Json& parsed) {
        if (event == Json::parse_event_t::object_start)
            keys.emplace_back();
        else if (event == Json::parse_event_t::object_end)
            keys.pop_back();
        else if (event == Json::parse_event_t::key &&
                 !keys.back().insert(parsed.get<std::string>()).second)
            throw std::runtime_error("Olmo Hybrid runtime.json repeats a key");
        return true;
    };
    const auto data = Json::parse(bytes.begin(), bytes.end(), unique);
    if (!data.is_object() || data.size() != 7)
        throw std::runtime_error("Olmo Hybrid runtime.json has an unexpected field set");
    Config cfg{};
    cfg.vocab = integer(data.at("vocab_size"), 256, 262144);
    cfg.eos = integer(data.at("eos_token_id"), 0, cfg.vocab - 1);
    cfg.max_length = integer(data.at("max_cache_length"), 2, 65536);
    cfg.kv_width = integer(data.at("kv_width"), 1, 16384);
    const auto& layers = data.at("layer_types");
    if (!layers.is_array() || layers.size() < 2 || layers.size() > 128)
        throw std::runtime_error("Olmo Hybrid has an invalid layer list");
    for (const auto& layer : layers) {
        if (layer != "full_attention" && layer != "linear_attention")
            throw std::runtime_error("Olmo Hybrid has an unknown layer type");
        cfg.full_attention.push_back(layer == "full_attention");
    }
    const auto full = std::count(cfg.full_attention.begin(), cfg.full_attention.end(), true);
    if (full == 0 || static_cast<std::size_t>(full) == cfg.full_attention.size())
        throw std::runtime_error("Olmo Hybrid requires both full and linear attention");
    const auto& conv = data.at("conv_shape");
    const auto& state = data.at("state_shape");
    if (!conv.is_array() || conv.size() != 2 || !state.is_array() || state.size() != 3)
        throw std::runtime_error("Olmo Hybrid has invalid linear attention shapes");
    const auto heads = integer(state[0], 1, 128);
    const auto key = integer(state[1], 1, 256);
    const auto value = integer(state[2], 1, 512);
    cfg.state_shape = {heads, key, value};
    const auto width = heads * (2 * key + value);
    cfg.conv_shape = {integer(conv[0], 1, 7), integer(conv[1], width, width)};
    return cfg;
}

void cuda_check(cudaError_t status, const char* message) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(message) + ": " + cudaGetErrorString(status));
}

struct CacheTensor {
    std::string input;
    std::string output;
    DeviceTensor history;
    DeviceTensor present;
    bool append;
};

class SequenceState {
  public:
    explicit SequenceState(const Config& cfg)
        : max_length_(cfg.max_length), mask_(max_length_ + 1) {
        mask_.back() = 1.0F; // The engine always appends the current key after the cache.
        for (std::size_t layer = 0; layer < cfg.full_attention.size(); ++layer) {
            if (cfg.full_attention[layer]) {
                add(layer, "k", kBF16, {max_length_, cfg.kv_width}, {1, cfg.kv_width}, true);
                add(layer, "v", kBF16, {max_length_, cfg.kv_width}, {1, cfg.kv_width}, true);
            } else {
                add(layer, "conv", kBF16, cfg.conv_shape, cfg.conv_shape, false);
                add(layer, "state", kFP32, cfg.state_shape, cfg.state_shape, false);
            }
        }
        cuda_check(cudaStreamSynchronize(nullptr), "Olmo Hybrid cache allocation failed");
    }

    std::vector<ModuleExternalBinding> bindings() {
        std::vector<ModuleExternalBinding> result;
        for (auto& t : tensors_) {
            result.push_back({t.input, t.history.data(), t.history.nbytes()});
            result.push_back({t.output, t.present.data(), t.present.nbytes()});
        }
        return result;
    }

    void validate(const ITrtModule& module, const Config& cfg) const {
        if (module.input_info().size() != tensors_.size() + 2 ||
            module.output_info().size() != tensors_.size() + 1)
            throw std::runtime_error("Olmo Hybrid engine tensor count disagrees with runtime.json");
        require_tensor(module, "token_id", DType::kInt32, {1}, true);
        require_tensor(module, "attention_mask", kFP32, {1, 1, 1, max_length_ + 1}, true);
        require_tensor(module, "logits", kFP32, {1, cfg.vocab}, false);
        for (const auto& t : tensors_) {
            require_tensor(module, t.input, t.history.dtype(), t.history.shape(), true);
            require_tensor(module, t.output, t.present.dtype(), t.present.shape(), false);
        }
    }

    void reset(cudaStream_t stream) {
        for (auto& t : tensors_)
            cuda_check(cudaMemsetAsync(t.history.data(), 0, t.history.nbytes(), stream),
                       "Olmo Hybrid cache reset failed");
        std::fill(mask_.begin(), mask_.end() - 1, 0.0F);
        position_ = 0;
    }

    TensorMap inputs(std::int32_t& token_id) {
        if (position_ >= max_length_)
            throw std::runtime_error("Olmo Hybrid capacity exhausted");
        Tensor token;
        token.data = &token_id;
        token.shape = {1};
        token.dtype = DType::kInt32;
        Tensor mask;
        mask.data = mask_.data();
        mask.shape = {1, 1, 1, max_length_ + 1};
        mask.dtype = kFP32;
        return {{"token_id", token}, {"attention_mask", mask}};
    }

    void advance(cudaStream_t stream) {
        for (auto& t : tensors_) {
            auto* target = static_cast<char*>(t.history.data());
            if (t.append)
                target += static_cast<std::size_t>(position_) * t.present.nbytes();
            cuda_check(cudaMemcpyAsync(target, t.present.data(), t.present.nbytes(),
                                       cudaMemcpyDeviceToDevice, stream),
                       "Olmo Hybrid cache update failed");
        }
        mask_[static_cast<std::size_t>(position_++)] = 1.0F;
    }

  private:
    static void require_tensor(const ITrtModule& module, const std::string& name, DType dtype,
                               const Shape& shape, bool input) {
        if (!(input ? module.has_input(name) : module.has_output(name)) ||
            module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
            throw std::runtime_error("Olmo Hybrid engine has invalid tensor " + name);
    }

    void add(std::size_t layer, const char* type, DType dtype, const Shape& history,
             const Shape& present, bool append) {
        const std::string suffix = std::string(type) + "_" + std::to_string(layer);
        tensors_.push_back({"cache_" + suffix, "present_" + suffix,
                            DeviceTensor(history, dtype, nullptr),
                            DeviceTensor(present, dtype, nullptr), append});
        if (!tensors_.back().history.ok() || !tensors_.back().present.ok())
            throw std::runtime_error("Olmo Hybrid could not allocate cache tensor " + suffix);
    }

    std::int32_t max_length_;
    std::int32_t position_{0};
    std::vector<float> mask_;
    std::vector<CacheTensor> tensors_;
};

using internal::ConfigField;
using internal::ConfigKind;
const ConfigField kFields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{32}, "Generation token cap"},
    {"temperature", ConfigKind::F64, 1.0, "Sampling temperature; zero selects greedy"},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Top-k sampling; zero selects the full vocabulary"},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus probability"},
    {"min_p", ConfigKind::F64, 0.0, "Minimum relative probability"},
    {"seed", ConfigKind::I64, std::int64_t{-1}, "Sampling seed"},
};

class Lease {
  public:
    explicit Lease(std::atomic<bool>& active) : active_(active) {
        if (active_.exchange(true))
            throw std::invalid_argument("Olmo Hybrid already has an active generation");
    }
    ~Lease() { active_.store(false); }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;

  private:
    std::atomic<bool>& active_;
};

double milliseconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    explicit Pipeline(const FamilyContext& context)
        : cfg_(read_config(context.reader)), state_(cfg_) {
        const auto tokenizer = section(context.reader, "tokenizer.json");
        tokenizer_ = Tokenizer::create({tokenizer.data(), tokenizer.size()});
        if (tokenizer_->max_id() != cfg_.vocab - 1 || !tokenizer_->is_special(cfg_.eos))
            throw std::runtime_error("Olmo Hybrid tokenizer disagrees with runtime.json");
        const auto plan = section(context.reader, "engine.plan");
        module_ =
            context.backend.create_module_prebound(plan.data(), plan.size(), {}, state_.bindings());
        if (!module_ || !module_->ok())
            throw std::runtime_error("Olmo Hybrid could not load the TensorRT engine");
        state_.validate(*module_, cfg_);
        module_->set_timing_label("olmo_hybrid token step");
    }

    ~Pipeline() override {
        if (module_)
            cudaStreamSynchronize(module_->stream());
    }

    const char* task() const noexcept override { return internal::ITextContinuation::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextContinuation>(*this, kFields)};
    }

    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView supplied) override {
        internal::validate_config(kFields, supplied);
        const auto integer_arg = [&](std::string_view field, std::int32_t low, std::int32_t high) {
            const auto value = *internal::config_get<std::int64_t>(supplied, kFields, field);
            if (value < low || value > high)
                throw internal::ConfigError("Olmo Hybrid option out of range: " +
                                            std::string(field));
            return static_cast<std::int32_t>(value);
        };
        const auto number_arg = [&](std::string_view field, double high) {
            const auto value = *internal::config_get<double>(supplied, kFields, field);
            if (!std::isfinite(value) || value < 0 || value > high)
                throw internal::ConfigError("Olmo Hybrid option out of range: " +
                                            std::string(field));
            return value;
        };
        const auto max_new = integer_arg("max_new_tokens", 1, cfg_.max_length - 1);
        SamplingParams sampling;
        sampling.temperature = number_arg("temperature", std::numeric_limits<double>::max());
        sampling.top_k = integer_arg("top_k", 0, cfg_.vocab);
        sampling.top_p = number_arg("top_p", 1.0F);
        sampling.min_p = number_arg("min_p", 1.0F);
        sampling.seed = integer_arg("seed", -1, std::numeric_limits<std::int32_t>::max());
        sampling.eos_token_ids = {cfg_.eos};
        const auto budget = static_cast<std::size_t>(cfg_.max_length - max_new);
        Lease lease(active_);
        std::vector<std::int32_t> prompt;
        if (const auto* text = std::get_if<std::string_view>(&request.prefix)) {
            prompt = tokenizer_->encode(*text, budget);
        } else {
            const auto tokens = std::get<Span<const std::int32_t>>(request.prefix);
            if (tokens.size() > budget)
                throw std::invalid_argument("Olmo Hybrid prompt exceeds the context budget");
            if (!tokens.empty()) {
                if (tokens.data() == nullptr)
                    throw std::invalid_argument("Olmo Hybrid token prefix has no data");
                prompt.assign(tokens.begin(), tokens.end());
            }
        }
        if (prompt.empty())
            throw std::invalid_argument("Olmo Hybrid requires a non-empty prompt");
        if (std::any_of(prompt.begin(), prompt.end(),
                        [&](std::int32_t id) { return id < 0 || id >= cfg_.vocab; }))
            throw std::invalid_argument("Olmo Hybrid prompt contains an invalid token ID");
        return generate(prompt, max_new, sampling);
    }

  private:
    void step(std::int32_t id, std::vector<float>& logits) {
        const auto outputs = module_->forward(state_.inputs(id));
        const auto found = outputs.find("logits");
        if (found == outputs.end() || found->second.data == nullptr ||
            found->second.dtype != kFP32 || found->second.shape != Shape{1, cfg_.vocab})
            throw std::runtime_error("Olmo Hybrid engine did not return its logits");
        std::memcpy(logits.data(), found->second.data, logits.size() * sizeof(float));
        if (std::any_of(logits.begin(), logits.end(), [](float x) { return !std::isfinite(x); }))
            throw std::runtime_error("Olmo Hybrid engine returned non-finite logits");
        state_.advance(module_->stream());
    }

    TextResult generate(const std::vector<std::int32_t>& prompt, std::int32_t max_new,
                        const SamplingParams& sampling) {
        auto sampler = create_sampler(sampling);
        state_.reset(module_->stream());
        module_->reset_execution_context();
        auto start = std::chrono::steady_clock::now();
        std::vector<float> logits(static_cast<std::size_t>(cfg_.vocab));
        for (auto id : prompt)
            step(id, logits);
        const auto prefill_ms = milliseconds(start);
        start = std::chrono::steady_clock::now();
        std::vector<std::int32_t> generated;
        for (std::int32_t i = 0; i < max_new; ++i) {
            const auto next = sampler->sample(logits.data(), cfg_.vocab, sampling);
            generated.push_back(next.token_id);
            if (next.is_eos || i + 1 == max_new)
                break;
            step(next.token_id, logits);
        }
        module_->sync();
        return TextResult(tokenizer_->decode(generated), generated, prefill_ms,
                          milliseconds(start));
    }

    Config cfg_;
    SequenceState state_;
    std::unique_ptr<ITrtModule> module_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::atomic<bool> active_{false};
};

} // namespace
} // namespace trtmc::olmo_hybrid

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("olmo_hybrid does not support --kv-cache-size");
    return new trtmc::olmo_hybrid::Pipeline(context);
}
