/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/kimi_linear/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::kimi_linear {
namespace {
std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* found = reader.find_section(name);
    if (!found || found->length == 0)
        throw std::runtime_error(std::string("KimiLinear bundle lacks ") + name);
    return reader.read_section(name);
}
void checked(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
DeviceTensor allocate(std::vector<int64_t> shape, DType dtype, cudaStream_t stream,
                      bool zero = false) {
    DeviceTensor result(std::move(shape), dtype, stream);
    if (!result.ok())
        throw std::runtime_error("Kimi device buffer allocation failed");
    if (zero)
        checked(cudaMemsetAsync(result.data(), 0, result.nbytes(), stream));
    return result;
}
void* output(ITrtModule& module, const std::string& name, std::size_t count, DType dtype) {
    auto* pointer = module.device_ptr(name);
    std::size_t actual = 1;
    for (const auto dim : module.tensor_shape(name)) {
        if (dim <= 0)
            throw std::runtime_error("Invalid Kimi device output shape");
        actual *= static_cast<std::size_t>(dim);
    }
    if (!pointer || actual != count || module.tensor_dtype(name) != dtype)
        throw std::runtime_error("Invalid KimiLinear device output " + name);
    return pointer;
}
void retain(ITrtModule& module, const std::string& name, DeviceTensor& destination) {
    checked(cudaMemcpyAsync(destination.data(),
                            output(module, name, destination.numel(), destination.dtype()),
                            destination.nbytes(), cudaMemcpyDeviceToDevice, module.stream()));
}

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    Pipeline(std::unique_ptr<ITrtModule> embedding, std::vector<std::unique_ptr<ITrtModule>> layers,
             std::unique_ptr<ITrtModule> head, std::unique_ptr<ITokenizer> tokenizer,
             nlohmann::json cfg)
        : embedding_(std::move(embedding)), layers_(std::move(layers)), head_(std::move(head)),
          tokenizer_(std::move(tokenizer)), cfg_(std::move(cfg)),
          fields_{{"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
                   "Maximum generated tokens"},
                  {"do_sample", internal::ConfigKind::Bool, internal::ConfigValue{false},
                   "Greedy decoding only"}} {}
    const char* task() const noexcept override { return "text_continuation"; }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {
            internal::bind<internal::ITextContinuation>(*this, {fields_.data(), fields_.size()})};
    }
    internal::TextResult run(const internal::TextContinuationRequest& request,
                             internal::ConfigView config) override {
        using Clock = std::chrono::steady_clock;
        const auto setup_start = Clock::now();
        auto elapsed = [](Clock::time_point start) {
            return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
        };
        const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
        internal::validate_config(fields, config);
        const auto budget = internal::config_get<int64_t>(config, fields, "max_new_tokens");
        if (*internal::config_get<bool>(config, fields, "do_sample"))
            throw std::invalid_argument("KimiLinear currently supports greedy decoding");
        const int32_t length = cfg_.at("sequence_length"), vocab = cfg_.at("vocab_size");
        const int32_t layers = cfg_.at("layers"), heads = cfg_.at("heads"),
                      dim = cfg_.at("head_dim");
        if (budget && (*budget <= 0 || *budget > length))
            throw std::invalid_argument("Invalid KimiLinear generation length");
        std::vector<int32_t> ids;
        if (const auto* text = std::get_if<std::string_view>(&request.prefix))
            ids = tokenizer_->encode(std::string(*text));
        else {
            const auto tokens = std::get<Span<const int32_t>>(request.prefix);
            ids.assign(tokens.begin(), tokens.end());
        }
        if (ids.empty() || ids.size() >= static_cast<std::size_t>(length))
            throw std::invalid_argument("KimiLinear prefix leaves no generation capacity");
        const auto max_new = budget.value_or(std::min<int64_t>(32, length - ids.size()));
        if (ids.size() + max_new > static_cast<std::size_t>(length))
            throw std::invalid_argument(
                "KimiLinear prefix and generation exceed the built KV profile");
        for (const auto id : ids)
            if (id < 0 || id >= vocab)
                throw std::invalid_argument("Invalid KimiLinear token ID");
        const int32_t width = cfg_.at("hidden_size");
        const int32_t key_dim = cfg_.at("key_dim"), value_dim = cfg_.at("value_dim"),
                      kernel = cfg_.at("conv_kernel");
        const auto kinds = cfg_.at("layer_types").get<std::vector<std::string>>();
        struct State {
            DeviceTensor key, value, recurrent;
            std::array<DeviceTensor, 3> convolution;
        };
        std::vector<State> states(layers);
        for (int32_t i = 0; i < layers; ++i) {
            const auto stream = layers_[i]->stream();
            if (kinds[i] == "mla") {
                states[i].key =
                    allocate({1, heads, length, key_dim}, DType::kFloat16, stream, true);
                states[i].value =
                    allocate({1, heads, length, value_dim}, DType::kFloat16, stream, true);
            } else {
                states[i].recurrent = allocate({heads, dim, dim}, DType::kFloat32, stream, true);
                for (auto& history : states[i].convolution)
                    history = allocate({heads * dim, kernel - 1}, DType::kFloat16, stream, true);
            }
            checked(cudaStreamSynchronize(stream));
        }
        auto hidden = allocate({1, width}, DType::kFloat16, embedding_->stream());
        auto token_input = allocate({1}, DType::kInt32, embedding_->stream());
        auto position_input = allocate({1}, DType::kInt32, embedding_->stream());
        std::vector<float> logits(vocab);
        int32_t position = 0;
        auto step = [&](int32_t token, bool need_logits) {
            if (position >= length)
                throw std::runtime_error("KimiLinear exhausted its KV profile");
            if (!token_input.copy_from_host(&token) || !position_input.copy_from_host(&position))
                throw std::runtime_error("Kimi input upload failed");
            embedding_->forward_device_async({{"input_ids", &token_input}});
            retain(*embedding_, "result", hidden);
            checked(cudaStreamSynchronize(embedding_->stream()));
            for (int32_t i = 0; i < layers; ++i) {
                auto& state = states[i];
                DeviceTensorMap inputs{{"hidden", &hidden}};
                if (kinds[i] == "mla") {
                    inputs.emplace("position", &position_input);
                    inputs.emplace("cache_k", &state.key);
                    inputs.emplace("cache_v", &state.value);
                } else {
                    inputs.emplace("state", &state.recurrent);
                    for (int j = 0; j < 3; ++j)
                        inputs.emplace(std::string("conv_") + "qkv"[j], &state.convolution[j]);
                }
                auto& module = *layers_[i];
                module.forward_device_async(inputs);
                retain(module, "result", hidden);
                if (kinds[i] == "mla") {
                    retain(module, "present_k", state.key);
                    retain(module, "present_v", state.value);
                } else {
                    retain(module, "present_state", state.recurrent);
                    for (int j = 0; j < 3; ++j)
                        retain(module, std::string("present_conv_") + "qkv"[j],
                               state.convolution[j]);
                }
                // Outputs and retention copies finish before another module/stream consumes them.
                checked(cudaStreamSynchronize(module.stream()));
            }
            if (need_logits) {
                head_->forward_device_async({{"hidden", &hidden}});
                checked(cudaMemcpyAsync(
                    logits.data(), output(*head_, "logits", vocab, DType::kFloat32),
                    logits.size() * sizeof(float), cudaMemcpyDeviceToHost, head_->stream()));
                checked(cudaStreamSynchronize(head_->stream()));
                for (const auto value : logits)
                    if (!std::isfinite(value))
                        throw std::runtime_error("KimiLinear logit is nonfinite");
            }
            ++position;
        };
        internal::TextResult result;
        result.setup_ms = elapsed(setup_start);
        const auto prefill_start = Clock::now();
        for (std::size_t index = 0; index < ids.size(); ++index)
            step(ids[index], index + 1 == ids.size());
        const auto eos = cfg_.at("eos_ids").get<std::vector<int32_t>>();
        result.prefill_ms = elapsed(prefill_start);
        Clock::time_point decode_start;
        bool decoded = false;
        for (int64_t i = 0; i < max_new; ++i) {
            const auto next = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                   logits.begin());
            result.token_ids.push_back(next);
            if (std::find(eos.begin(), eos.end(), next) != eos.end())
                break;
            if (i + 1 < max_new) {
                if (!decoded) {
                    decode_start = Clock::now();
                    decoded = true;
                }
                step(next, true);
            }
        }
        result.decode_ms = decoded ? elapsed(decode_start) : 0;
        result.text = tokenizer_->decode(result.token_ids);
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> embedding_;
    std::vector<std::unique_ptr<ITrtModule>> layers_;
    std::unique_ptr<ITrtModule> head_;
    std::unique_ptr<ITokenizer> tokenizer_;
    nlohmann::json cfg_;
    std::vector<internal::ConfigField> fields_;
};
} // namespace
} // namespace trtmc::kimi_linear

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("kimi_linear does not support --kv-cache-size");
    using namespace trtmc;
    if (context.reader.info().task != "text_continuation")
        throw std::invalid_argument(
            "KimiLinear uses a family-owned fixed KV profile for text continuation");
    const auto raw = kimi_linear::section(context.reader, "runtime.json");
    const auto cfg = nlohmann::json::parse(raw.begin(), raw.end());
    const int32_t length = cfg.at("sequence_length"), layers = cfg.at("layers");
    const int32_t heads = cfg.at("heads"), dim = cfg.at("head_dim"), vocab = cfg.at("vocab_size");
    const int32_t width = cfg.at("hidden_size");
    const auto eos = cfg.at("eos_ids").get<std::vector<int32_t>>();
    const auto kinds = cfg.at("layer_types").get<std::vector<std::string>>();
    const int32_t kernel = cfg.at("conv_kernel"), key_dim = cfg.at("key_dim"),
                  value_dim = cfg.at("value_dim");
    if (length <= 0 || length > 512 || layers <= 0 || layers > 128 || heads <= 0 || heads > 128 ||
        dim <= 0 || dim > 256 || width <= 0 || width > 65536 || vocab <= 0 || eos.empty() ||
        kernel < 2 || kernel > 16 || key_dim <= 0 || key_dim > 512 || value_dim <= 0 ||
        value_dim > 512 || kinds.size() != static_cast<std::size_t>(layers))
        throw std::runtime_error("Invalid KimiLinear runtime dimensions");
    for (const auto& kind : kinds)
        if (kind != "mla" && kind != "kda")
            throw std::runtime_error("Invalid KimiLinear state kind");
    for (auto id : eos)
        if (id < 0 || id >= vocab)
            throw std::runtime_error("Invalid KimiLinear EOS token");
    auto load = [&](const std::string& name) {
        const auto plan = kimi_linear::section(context.reader, name.c_str());
        auto engine = context.backend.create_module(plan.data(), plan.size(), {});
        if (!engine || !engine->ok())
            throw std::runtime_error("KimiLinear engine failed to load: " + name);
        return engine;
    };
    // Read and deserialize one plan at a time; never retain a full CPU weight copy.
    auto embedding = load("embedding.plan");
    std::vector<std::unique_ptr<ITrtModule>> engines;
    for (int32_t i = 0; i < layers; ++i)
        engines.push_back(load("layer." + std::to_string(i) + ".plan"));
    auto head = load("head.plan");
    const auto raw_tokenizer = kimi_linear::section(context.reader, "tokenizer.json");
    auto tokenizer = CreateBpeTokenizer(raw_tokenizer.data(), raw_tokenizer.size(), false);
    return new kimi_linear::Pipeline(std::move(embedding), std::move(engines), std::move(head),
                                     std::move(tokenizer), cfg);
}
