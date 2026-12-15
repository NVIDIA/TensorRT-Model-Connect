/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::cwm {
namespace {
using Json = nlohmann::json;
constexpr std::array<internal::ConfigField, 1> fields{
    {{"max_new_tokens", internal::ConfigKind::I64, int64_t{8}, "Maximum greedy output tokens"}}};

struct Weight {
    std::string section;
    std::vector<int64_t> shape;
    size_t elements;
};

using Weights = std::vector<Weight>;

Json read_json(const BundleReader& reader) {
    const auto raw = reader.read_section("runtime.json");
    return Json::parse(raw.begin(), raw.end());
}

size_t elements(const std::vector<int64_t>& shape) {
    if (shape.empty())
        throw std::invalid_argument("CWM weight shape is empty");
    size_t count = 1;
    for (const auto dim : shape) {
        if (dim <= 0 || static_cast<uint64_t>(dim) > std::numeric_limits<size_t>::max() / count)
            throw std::invalid_argument("CWM weight shape is invalid");
        count *= static_cast<size_t>(dim);
    }
    return count;
}

Weights read_weights(const BundleReader& reader, const Json& entries, size_t expected_count) {
    if (!entries.is_array() || entries.size() != expected_count)
        throw std::invalid_argument("CWM engine weight count does not match the bundle");
    Weights weights;
    weights.reserve(entries.size());
    for (const auto& entry : entries) {
        const auto section = entry.at("section").get<std::string>();
        auto shape = entry.at("shape").get<std::vector<int64_t>>();
        const auto count = elements(shape);
        const auto* data = reader.find_section(section);
        if (!data || count > std::numeric_limits<size_t>::max() / 2 || data->length != count * 2)
            throw std::invalid_argument("CWM weight section has the wrong size");
        weights.push_back({section, std::move(shape), count});
    }
    return weights;
}

std::vector<float> read_table(const BundleReader& reader, const char* section, size_t size) {
    const auto bytes = reader.read_section(section);
    if (bytes.size() != size * sizeof(float))
        throw std::invalid_argument("CWM rotary table has the wrong size");
    std::vector<float> result(size);
    std::memcpy(result.data(), bytes.data(), bytes.size());
    return result;
}

std::vector<float> causal_mask(int64_t count, int64_t window) {
    std::vector<float> result(count * count);
    for (int64_t row = 0; row < count; ++row) {
        for (int64_t col = 0; col < count; ++col) {
            const auto distance = row - col;
            if (distance < 0 || (window > 0 && distance >= window))
                result[row * count + col] = -1e30F;
        }
    }
    return result;
}

class Pipeline final : public internal::IModel, public internal::ITextContinuation {
  public:
    explicit Pipeline(const FamilyContext& context) : reader_(context.reader) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("cwm does not support --kv-cache-size");
        if (reader_.info().task != "text_continuation")
            throw std::invalid_argument("CWM requires the text_continuation profile");
        const auto config = read_json(reader_);
        hidden_size_ = config.at("hidden_size");
        vocab_size_ = config.at("vocab_size");
        head_dim_ = config.at("head_dim");
        max_length_ = config.at("max_length");
        windows_ = config.at("windows").get<std::vector<int64_t>>();
        eos_ids_ = config.at("eos_ids").get<std::vector<int32_t>>();
        if (hidden_size_ < 1 || hidden_size_ > std::numeric_limits<int32_t>::max() ||
            vocab_size_ < 1 || vocab_size_ > std::numeric_limits<int32_t>::max() || head_dim_ < 1 ||
            head_dim_ > hidden_size_ || max_length_ < 2 || max_length_ > 512 || windows_.empty() ||
            eos_ids_.empty() ||
            std::any_of(windows_.begin(), windows_.end(), [](auto value) { return value < 0; }) ||
            std::any_of(eos_ids_.begin(), eos_ids_.end(),
                        [&](auto value) { return value < 0 || value >= vocab_size_; }))
            throw std::invalid_argument("CWM invalid runtime configuration");
        const auto& weights = config.at("weights");
        embed_weights_ = read_weights(reader_, weights.at("embedding"), 1);
        head_weights_ = read_weights(reader_, weights.at("head"), 2);
        if (!weights.at("decoder").is_array() || weights.at("decoder").size() != windows_.size())
            throw std::invalid_argument("CWM decoder layers do not match the attention schedule");
        for (const auto& layer : weights.at("decoder"))
            decoder_weights_.push_back(read_weights(reader_, layer, 9));
        cos_ = read_table(reader_, "cos.f32", max_length_ * head_dim_);
        sin_ = read_table(reader_, "sin.f32", max_length_ * head_dim_);
        auto load = [&](const char* section) {
            const auto plan = reader_.read_section(section);
            auto module = context.backend.create_module(plan.data(), plan.size(), {});
            if (!module || !module->ok())
                throw std::runtime_error(std::string("CWM could not load ") + section);
            return module;
        };
        embedding_ = load("embedding.plan");
        decoder_ = load("decoder.plan");
        head_ = load("head.plan");
    }

    const char* task() const noexcept override { return "text_continuation"; }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextContinuation>(*this, {fields.data(), fields.size()})};
    }

    internal::TextResult run(const internal::TextContinuationRequest& request,
                             internal::ConfigView config) override {
        internal::validate_config({fields.data(), fields.size()}, config);
        const auto* prefix = std::get_if<Span<const int32_t>>(&request.prefix);
        if (!prefix || prefix->empty())
            throw std::invalid_argument("CWM requires a nonempty token ID prefix");
        if (std::any_of(prefix->begin(), prefix->end(),
                        [&](auto value) { return value < 0 || value >= vocab_size_; }))
            throw std::invalid_argument("CWM prefix contains a token outside the vocabulary");

        int64_t limit = 8;
        for (const auto& option : config)
            if (option.name == "max_new_tokens")
                limit = internal::config_value_as<int64_t>(option.value);
        if (limit <= 0 || prefix->size() >= static_cast<size_t>(max_length_) ||
            limit > max_length_ - static_cast<int64_t>(prefix->size()))
            throw std::invalid_argument("CWM prefix and max_new_tokens exceed the context profile");

        std::vector<int32_t> ids(prefix->begin(), prefix->end());
        internal::TextResult result;
        for (int64_t step = 0; step < limit; ++step) {
            const auto length = static_cast<int64_t>(ids.size());
            auto hidden = forward(*embedding_, embed_weights_,
                                  {{"input_ids", {ids.data(), {1, length}, DType::kInt32}}},
                                  "hidden", length * hidden_size_);
            auto full_mask = causal_mask(length, 0);
            for (size_t layer = 0; layer < decoder_weights_.size(); ++layer) {
                auto local_mask = windows_[layer] > 0 && windows_[layer] < length
                                      ? causal_mask(length, windows_[layer])
                                      : std::vector<float>{};
                auto& mask = local_mask.empty() ? full_mask : local_mask;
                hidden = forward(
                    *decoder_, decoder_weights_[layer],
                    {{"hidden", {hidden.data(), {1, length, hidden_size_}, DType::kFloat32}},
                     {"attention_mask", {mask.data(), {1, 1, length, length}, DType::kFloat32}},
                     {"cos", {cos_.data(), {1, length, head_dim_}, DType::kFloat32}},
                     {"sin", {sin_.data(), {1, length, head_dim_}, DType::kFloat32}}},
                    "next_hidden", length * hidden_size_);
            }
            const auto logits =
                forward(*head_, head_weights_,
                        {{"hidden", {hidden.data(), {1, length, hidden_size_}, DType::kFloat32}}},
                        "logits", vocab_size_);
            const auto token = static_cast<int32_t>(std::max_element(logits.begin(), logits.end()) -
                                                    logits.begin());
            result.token_ids.push_back(token);
            if (std::find(eos_ids_.begin(), eos_ids_.end(), token) != eos_ids_.end())
                break;
            ids.push_back(token);
        }
        return result;
    }

  private:
    std::vector<float> forward(ITrtModule& module, const Weights& weights, TensorMap inputs,
                               const char* name, size_t size) {
        std::vector<std::vector<float>> buffers;
        buffers.reserve(weights.size());
        for (size_t index = 0; index < weights.size(); ++index) {
            const auto& weight = weights[index];
            const auto raw = reader_.read_section(weight.section);
            auto& decoded = buffers.emplace_back(weight.elements);
            for (size_t i = 0; i < weight.elements; ++i) {
                const uint32_t bf16 =
                    static_cast<unsigned char>(raw[2 * i]) |
                    (static_cast<uint32_t>(static_cast<unsigned char>(raw[2 * i + 1])) << 8);
                const uint32_t fp32 = bf16 << 16;
                std::memcpy(&decoded[i], &fp32, sizeof(fp32));
            }
            inputs.emplace("w" + std::to_string(index),
                           Tensor{decoded.data(), weight.shape, DType::kFloat32});
        }
        const auto outputs = module.forward(inputs);
        const auto output = outputs.find(name);
        if (output == outputs.end() || !output->second.data ||
            output->second.dtype != DType::kFloat32 || output->second.numel() != size)
            throw std::runtime_error("CWM TensorRT output does not match the profile");
        const auto* first = static_cast<const float*>(output->second.data);
        if (std::any_of(first, first + size, [](float value) { return !std::isfinite(value); }))
            throw std::runtime_error("CWM TensorRT returned a non-finite value");
        return {first, first + size};
    }

    BundleReader reader_;
    int64_t hidden_size_{}, vocab_size_{}, head_dim_{}, max_length_{};
    std::vector<int64_t> windows_;
    std::vector<int32_t> eos_ids_;
    std::vector<float> cos_, sin_;
    Weights embed_weights_, head_weights_;
    std::vector<Weights> decoder_weights_;
    std::unique_ptr<ITrtModule> embedding_, decoder_, head_;
};
} // namespace
} // namespace trtmc::cwm

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::cwm::Pipeline(context);
}
