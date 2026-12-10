/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/megatron_bert/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::megatron_bert {
namespace {

using namespace trtmc::internal;
constexpr const char* kFamily = "megatron_bert";
constexpr const char* kEncoding = "encoding";
constexpr const char* kFeatures = "last_hidden_state";

struct RuntimeConfig {
    int32_t length;
    int32_t hidden;
    int32_t vocab;
    int32_t pad;
    int32_t cls;
    int32_t sep;
};

std::vector<char> require_section(const BundleReader& reader, const char* name) {
    const auto* section = reader.find_section(name);
    if (!section || section->length == 0)
        throw std::invalid_argument(std::string("Missing Megatron-BERT section: ") + name);
    return reader.read_section(name);
}

int32_t config_int(const nlohmann::json& config, const char* key, int32_t lower, int32_t upper) {
    const auto& value = config.at(key);
    if (!value.is_number_integer() || value < lower || value > upper)
        throw std::invalid_argument(std::string("Invalid Megatron-BERT runtime value: ") + key);
    return value.get<int32_t>();
}

RuntimeConfig read_config(const BundleReader& reader) {
    const auto bytes = require_section(reader, "runtime.json");
    const auto config = nlohmann::json::parse(bytes.begin(), bytes.end());
    constexpr auto max_int = std::numeric_limits<int32_t>::max();
    const auto vocab = config_int(config, "vocab_size", 1, max_int);
    return {config_int(config, "sequence_length", 2, max_int),
            config_int(config, "hidden_size", 1, max_int),
            vocab,
            config_int(config, "pad_id", 0, vocab - 1),
            config_int(config, "cls_id", 0, vocab - 1),
            config_int(config, "sep_id", 0, vocab - 1)};
}

class Encoder final : public IModel, public IEncoding, public ITextToTokenFeatures {
  public:
    Encoder(std::unique_ptr<ITrtModule> module, std::unique_ptr<ITokenizer> tokenizer,
            RuntimeConfig config)
        : module_(std::move(module)), tokenizer_(std::move(tokenizer)), config_(config) {
        require_tensor("input_ids", DType::kInt32, {config_.length});
        require_tensor("attention_mask", DType::kFloat32, {1, 1, config_.length});
        require_tensor(kFeatures, DType::kFloat32, {config_.length, config_.hidden});
    }

    const char* task() const noexcept override { return kEncoding; }

    std::vector<TaskInstance> task_bindings() override {
        return {bind<ITextToTokenFeatures>(*this)};
    }

    EmbeddingResult encode(const std::string& text) override {
        auto result = run(TextToTokenFeaturesRequest{std::string_view{text}}, {});
        result.features.values.resize(static_cast<std::size_t>(config_.hidden));
        EmbeddingResult encoded;
        encoded.data = std::move(result.features.values);
        encoded.dim = config_.hidden;
        return encoded;
    }

    TokenFeaturesResult run(const TextToTokenFeaturesRequest& request, ConfigView config) override {
        if (!config.empty())
            throw ConfigError("Megatron-BERT accepts no runtime config");
        const auto* text = std::get_if<std::string_view>(&request.text);
        const auto ids = text ? tokenize(*text) : provided_ids(request.text);
        TokenFeaturesResult result;
        result.features.values = infer(ids);
        result.features.rows = ids.size();
        result.features.columns = static_cast<uint64_t>(config_.hidden);
        result.tokens.reserve(ids.size());
        for (std::size_t index = 0; index < ids.size(); ++index) {
            const bool inserted = text && (index == 0 || index + 1 == ids.size());
            result.tokens.push_back({ids[index], inserted ? -1 : 0, index});
        }
        return result;
    }

  private:
    void require_tensor(const char* name, DType dtype, const std::vector<int64_t>& shape) const {
        if (module_->tensor_dtype(name) != dtype || module_->tensor_shape(name) != shape)
            throw std::runtime_error(std::string("Megatron-BERT engine tensor mismatch: ") + name);
    }

    std::vector<int32_t> tokenize(std::string_view text) const {
        auto ids = tokenizer_->encode(std::string(text));
        const auto capacity = static_cast<std::size_t>(config_.length - 2);
        if (ids.size() > capacity)
            ids.resize(capacity);
        ids.insert(ids.begin(), config_.cls);
        ids.push_back(config_.sep);
        return ids;
    }

    std::vector<int32_t> provided_ids(const TextSource& source) const {
        const auto& tokens = std::get<Span<const int32_t>>(source);
        if (tokens.empty() || tokens.size() > static_cast<std::size_t>(config_.length))
            throw std::invalid_argument("Megatron-BERT token count is outside the engine window");
        return {tokens.begin(), tokens.end()};
    }

    std::vector<float> infer(const std::vector<int32_t>& ids) {
        for (auto id : ids)
            if (id < 0 || id >= config_.vocab)
                throw std::invalid_argument("Megatron-BERT token ID is outside the vocabulary");

        std::vector<int32_t> padded(config_.length, config_.pad);
        std::copy(ids.begin(), ids.end(), padded.begin());
        std::vector<float> mask(config_.length, std::numeric_limits<float>::lowest());
        std::fill_n(mask.begin(), ids.size(), 0.0F);
        const TensorMap inputs{
            {"input_ids", {padded.data(), {config_.length}, DType::kInt32}},
            {"attention_mask", {mask.data(), {1, 1, config_.length}, DType::kFloat32}},
        };
        // The backend owns reusable output buffers. Copy them within the same lock as forward.
        const std::lock_guard guard(execution_);
        const auto outputs = module_->forward(inputs);
        const auto& features = outputs.at(kFeatures);
        if (!features.data || features.dtype != DType::kFloat32 ||
            features.shape != std::vector<int64_t>{config_.length, config_.hidden})
            throw std::runtime_error("Megatron-BERT returned invalid feature data");

        const auto* values = static_cast<const float*>(features.data);
        const auto count = ids.size() * static_cast<std::size_t>(config_.hidden);
        if (!std::all_of(values, values + count, [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("Megatron-BERT returned non-finite features");
        return {values, values + count};
    }

    std::unique_ptr<ITrtModule> module_;
    std::unique_ptr<ITokenizer> tokenizer_;
    RuntimeConfig config_;
    std::mutex execution_;
};

} // namespace
} // namespace trtmc::megatron_bert

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::megatron_bert;
    const auto& reader = context.reader;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("megatron_bert does not support --kv-cache-size");
    if (reader.info().family != kFamily || reader.info().task != kEncoding)
        throw std::invalid_argument("Megatron-BERT requires a matching encoding bundle");
    const auto config = read_config(reader);
    const auto tokenizer_data = require_section(reader, "tokenizer.json");
    auto tokenizer =
        CreateWordPieceTokenizer(tokenizer_data.data(), tokenizer_data.size(), config.vocab);
    const auto plan = require_section(reader, "engine.plan");
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error("Megatron-BERT engine failed to load");
    return new Encoder(std::move(module), std::move(tokenizer), config);
}
