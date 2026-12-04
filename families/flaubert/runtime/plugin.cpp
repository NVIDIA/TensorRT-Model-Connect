/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/flaubert/runtime/config.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace trtmc::flaubert {
namespace {

using Task = internal::IMaskedTextToTokenScores;

std::vector<char> section(const BundleReader& bundle, const char* name) {
    const auto* entry = bundle.find_section(name);
    if (entry == nullptr || entry->length == 0)
        throw std::invalid_argument(std::string("Missing FlauBERT bundle section: ") + name);
    return bundle.read_section(name);
}

class Pipeline final : public internal::IModel, public internal::IMaskedTextToTokenScores {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, Config config)
        : encoder_(std::move(encoder)), config_(config) {
        if (!encoder_ || !encoder_->ok() || encoder_->input_info().size() != 2 ||
            encoder_->output_info().size() != 1) {
            throw std::runtime_error("Invalid FlauBERT engine");
        }
        const std::vector<std::int64_t> input_shape{config_.length};
        for (const auto* name : {"input_ids", "attention_mask"}) {
            if (!encoder_->has_input(name) || encoder_->tensor_dtype(name) != DType::kInt32 ||
                encoder_->tensor_shape(name) != input_shape) {
                throw std::runtime_error(std::string("Invalid FlauBERT engine input: ") + name);
            }
        }
        if (!encoder_->has_output("logits") ||
            encoder_->tensor_dtype("logits") != DType::kFloat32 ||
            encoder_->tensor_shape("logits") != output_shape()) {
            throw std::runtime_error("Invalid FlauBERT engine output: logits");
        }
    }

    const char* task() const noexcept override { return Task::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<Task>(*this)};
    }

    internal::VocabularyScoresResult run(const internal::MaskedTextToTokenScoresRequest& request,
                                         internal::ConfigView options) override {
        if (!options.empty())
            throw internal::ConfigError("FlauBERT has no runtime configuration");
        const auto* ids = std::get_if<Span<const std::int32_t>>(&request.text);
        if (ids == nullptr)
            throw std::invalid_argument("FlauBERT requires token IDs from FlaubertTokenizer");
        if (ids->size() == 0 || ids->size() > std::size_t(config_.length))
            throw std::invalid_argument("FlauBERT token IDs exceed the profile or are empty");

        std::vector<std::int32_t> input(config_.length, config_.pad);
        std::vector<std::int32_t> attention(config_.length, 0);
        std::vector<std::size_t> selected;
        std::vector<std::size_t> real;
        for (std::size_t index = 0; index < ids->size(); ++index) {
            const auto id = (*ids)[index];
            if (id < 0 || id >= config_.vocabulary)
                throw std::invalid_argument("FlauBERT token ID is outside the vocabulary");
            input[index] = id;
            if (id != config_.pad) {
                attention[index] = 1;
                real.push_back(index);
                if (id == config_.mask)
                    selected.push_back(index);
            }
        }
        if (real.empty())
            throw std::invalid_argument("FlauBERT needs at least one non-padding token");
        if (selected.empty())
            selected = std::move(real);

        const std::lock_guard lock(mutex_);
        if (failed_)
            throw std::runtime_error("FlauBERT engine is unavailable after a failed execution");

        const TensorMap inputs{
            {"input_ids", {input.data(), {config_.length}, DType::kInt32}},
            {"attention_mask", {attention.data(), {config_.length}, DType::kInt32}}};
        TensorMap outputs;
        try {
            outputs = encoder_->forward(inputs);
        } catch (...) {
            failed_ = true;
            try {
                encoder_->sync();
            } catch (...) {
                // Keep the original error and retain the upload buffers until module teardown.
                failed_input_.swap(input);
                failed_attention_.swap(attention);
            }
            throw;
        }
        const auto& logits = outputs.at("logits");
        if (logits.dtype != DType::kFloat32 || logits.shape != output_shape() ||
            logits.data == nullptr) {
            throw std::runtime_error("FlauBERT returned invalid logits");
        }

        internal::VocabularyScoresResult result;
        result.vocabulary_id = "flaubert";
        result.logits.rows = selected.size();
        result.logits.columns = config_.vocabulary;
        result.logits.values.reserve(selected.size() * std::size_t(config_.vocabulary));
        result.positions.reserve(selected.size());
        const auto* scores = static_cast<const float*>(logits.data);
        for (const auto index : selected) {
            const auto* begin = scores + index * std::size_t(config_.vocabulary);
            const auto* end = begin + config_.vocabulary;
            if (!std::all_of(begin, end, [](float value) { return std::isfinite(value); }))
                throw std::runtime_error("FlauBERT returned non-finite logits");
            result.logits.values.insert(result.logits.values.end(), begin, end);
            internal::FeatureToken token{};
            token.token_id = input[index];
            token.token_index = index;
            result.positions.push_back(token);
        }
        return result;
    }

  private:
    std::vector<std::int64_t> output_shape() const { return {config_.length, config_.vocabulary}; }

    // Destroy the module before the buffers from an unconfirmed upload.
    std::vector<std::int32_t> failed_input_;
    std::vector<std::int32_t> failed_attention_;
    std::unique_ptr<ITrtModule> encoder_;
    bool failed_{false};
    Config config_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::flaubert

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::flaubert;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("flaubert does not support --kv-cache-size");
    if (context.reader.info().task != Task::kTask)
        throw std::invalid_argument("Unsupported FlauBERT task");

    const auto data = section(context.reader, "runtime.json");
    const auto config = parse_runtime_config({data.data(), data.size()});

    const auto plan = section(context.reader, "model.plan");
    auto encoder = context.backend.create_module(plan.data(), plan.size(), {});
    return new Pipeline(std::move(encoder), config);
}
