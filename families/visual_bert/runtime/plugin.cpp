/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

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
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::visual_bert {
namespace {

using namespace trtmc::internal;
using PretrainingTask = ITextRegionFeaturesToPretrainingScores;
constexpr auto kTask = PretrainingTask::kTask;
constexpr char kFamily[] = "visual_bert";

struct EngineConfig {
    int32_t text_limit;
    int32_t region_limit;
    int32_t vocab;
    int32_t type_vocab;
    int32_t visual_width;
};

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* info = reader.find_section(name);
    if (!info || info->length == 0)
        throw std::invalid_argument(std::string("Missing VisualBERT bundle section: ") + name);
    return reader.read_section(name);
}

int32_t dimension(const nlohmann::json& config, const char* name, int32_t minimum = 1) {
    const auto& value = config.at(name);
    if (!value.is_number_integer() || value < minimum ||
        value > std::numeric_limits<int32_t>::max())
        throw std::invalid_argument(std::string("Invalid VisualBERT runtime dimension: ") + name);
    return value.get<int32_t>();
}

EngineConfig read_config(const BundleReader& reader) {
    const auto bytes = section(reader, "runtime.json");
    const auto config = nlohmann::json::parse(bytes.begin(), bytes.end());
    return {dimension(config, "text_limit"), dimension(config, "region_limit"),
            dimension(config, "vocab"), dimension(config, "type_vocab", 2),
            dimension(config, "visual_width")};
}

std::vector<int32_t> integer_input(Span<const int64_t> input, std::size_t size, int32_t limit,
                                   int32_t default_value) {
    if (input.empty())
        return std::vector<int32_t>(size, default_value);
    if (input.size() != size)
        throw std::invalid_argument("VisualBERT ID input length differs from its sequence");
    std::vector<int32_t> result;
    result.reserve(size);
    for (const auto id : input) {
        if (id < 0 || id >= limit)
            throw std::invalid_argument("VisualBERT input ID is outside its embedding table");
        result.push_back(static_cast<int32_t>(id));
    }
    return result;
}

std::vector<float> attention_bias(Span<const uint8_t> text, Span<const uint8_t> region,
                                  std::size_t text_length, std::size_t region_count) {
    std::vector<float> output(text_length + region_count, 0.0F);
    const auto write = [&](Span<const uint8_t> mask, std::size_t start, std::size_t size) {
        if (mask.empty())
            return;
        if (mask.size() != size)
            throw std::invalid_argument("VisualBERT attention mask length mismatch");
        for (std::size_t index = 0; index < size; ++index) {
            if (mask[index] > 1)
                throw std::invalid_argument("VisualBERT attention masks must be binary");
            if (mask[index] == 0)
                output[start + index] = std::numeric_limits<float>::lowest();
        }
    };
    write(text, 0, text_length);
    write(region, text_length, region_count);
    return output;
}

std::vector<float> alignment_weights(const TextRegionFeaturesToPretrainingScoresRequest& request,
                                     std::size_t text_length, std::size_t region_count) {
    const auto width = request.alignment_columns;
    if (width > std::numeric_limits<std::size_t>::max() / region_count ||
        request.alignment.size() != region_count * width)
        throw std::invalid_argument("VisualBERT alignment does not match its shape");
    std::vector<float> weights(region_count * text_length, 0.0F);
    for (std::size_t region = 0; region < region_count; ++region) {
        auto* row = weights.data() + region * text_length;
        std::size_t valid = 0;
        for (std::size_t column = 0; column < width; ++column) {
            const auto index = request.alignment[region * width + column];
            if (index == -1)
                continue;
            if (index < 0 || static_cast<uint64_t>(index) >= text_length)
                throw std::invalid_argument("VisualBERT text alignment index is out of range");
            row[index] += 1.0F;
            ++valid;
        }
        if (valid != 0)
            for (std::size_t token = 0; token < text_length; ++token)
                row[token] /= static_cast<float>(valid);
    }
    return weights;
}

std::vector<float> copy_logits(const TensorMap& outputs, const char* name, int64_t rows,
                               int64_t columns) {
    const auto& tensor = outputs.at(name);
    if (!tensor.data || tensor.dtype != DType::kFloat32 ||
        tensor.shape != std::vector<int64_t>{rows, columns} ||
        rows > std::numeric_limits<std::ptrdiff_t>::max() / columns /
                   static_cast<int64_t>(sizeof(float)))
        throw std::runtime_error(std::string("Invalid VisualBERT output tensor: ") + name);
    const auto* values = static_cast<const float*>(tensor.data);
    const auto count = static_cast<std::size_t>(rows * columns);
    if (!std::all_of(values, values + count, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error(std::string("Nonfinite VisualBERT output tensor: ") + name);
    return {values, values + count};
}

class VisualBert final : public IModel, public ITextRegionFeaturesToPretrainingScores {
  public:
    VisualBert(std::unique_ptr<ITrtModule> module, EngineConfig config)
        : module_(std::move(module)), config_(config) {
        if (module_->optimization_profile_count() != 1 || module_->input_info().size() != 7 ||
            module_->output_info().size() != 2)
            throw std::runtime_error("Unexpected VisualBERT engine bindings");
        const int64_t text = config_.text_limit;
        const int64_t regions = config_.region_limit;
        const int64_t width = config_.visual_width;
        require_input("input_ids", DType::kInt32, {1}, {text});
        require_input("text_segment_ids", DType::kInt32, {1}, {text});
        require_input("position_ids", DType::kInt32, {1}, {text});
        require_input("region_features", DType::kFloat32, {1, width}, {regions, width});
        require_input("region_segment_ids", DType::kInt32, {1}, {regions});
        require_input("alignment", DType::kFloat32, {1, 1}, {regions, text});
        require_input("attention_bias", DType::kFloat32, {1, 1, 2}, {1, 1, text + regions});
        require_output("token_logits", {text + regions, config_.vocab});
        require_output("relation_logits", {1, 2});
    }

    const char* task() const noexcept override { return kTask.data(); }
    std::vector<TaskInstance> task_bindings() override { return {bind<PretrainingTask>(*this)}; }

    RegionPretrainingScoresResult run(const TextRegionFeaturesToPretrainingScoresRequest& request,
                                      ConfigView config) override {
        if (!config.empty())
            throw ConfigError("VisualBERT accepts no runtime config");
        const auto text_length = request.token_ids.size();
        const auto& features = request.region_features;
        if (text_length == 0 || text_length > static_cast<uint64_t>(config_.text_limit) ||
            features.rows == 0 || features.rows > static_cast<uint64_t>(config_.region_limit) ||
            features.columns != static_cast<uint64_t>(config_.visual_width) ||
            features.values.size() != features.rows * features.columns)
            throw std::invalid_argument("VisualBERT input shape is outside the engine profile");
        if (!std::all_of(features.values.begin(), features.values.end(),
                         [](float value) { return std::isfinite(value); }))
            throw std::invalid_argument("VisualBERT region features must be finite");

        const auto region_count = static_cast<std::size_t>(features.rows);
        const auto text = static_cast<int64_t>(text_length);
        const auto regions = static_cast<int64_t>(region_count);
        const auto combined = text + regions;
        auto ids = integer_input(request.token_ids, text_length, config_.vocab, 0);
        auto text_segments =
            integer_input(request.text_segment_ids, text_length, config_.type_vocab, 0);
        auto region_segments =
            integer_input(request.region_segment_ids, region_count, config_.type_vocab, 1);
        std::vector<int32_t> positions(text_length);
        std::iota(positions.begin(), positions.end(), 0);
        auto mask = attention_bias(request.text_attention_mask, request.region_attention_mask,
                                   text_length, region_count);
        auto alignment = alignment_weights(request, text_length, region_count);

        std::vector<float> region_data(features.values.begin(), features.values.end());
        const TensorMap inputs{
            {"input_ids", {ids.data(), {text}, DType::kInt32}},
            {"text_segment_ids", {text_segments.data(), {text}, DType::kInt32}},
            {"position_ids", {positions.data(), {text}, DType::kInt32}},
            {"region_features",
             {region_data.data(), {regions, config_.visual_width}, DType::kFloat32}},
            {"region_segment_ids", {region_segments.data(), {regions}, DType::kInt32}},
            {"alignment", {alignment.data(), {regions, text}, DType::kFloat32}},
            {"attention_bias", {mask.data(), {1, 1, combined}, DType::kFloat32}},
        };
        // The backend reuses its output buffers across forwards.
        const std::lock_guard guard(execution_);
        const auto outputs = module_->forward(inputs);
        return {{copy_logits(outputs, "token_logits", combined, config_.vocab),
                 static_cast<uint64_t>(combined), static_cast<uint64_t>(config_.vocab)},
                {copy_logits(outputs, "relation_logits", 1, 2),
                 {"matching", "non_matching"},
                 ScoreKind::Logit,
                 "visual_bert.sentence_image_relation"}};
    }

  private:
    void require_input(const char* name, DType dtype, const std::vector<int64_t>& minimum,
                       const std::vector<int64_t>& maximum) const {
        if (!module_->has_input(name) || module_->tensor_dtype(name) != dtype ||
            module_->input_profile_shape(name, 0, ProfileShapeSelector::kMin) != minimum ||
            module_->input_profile_shape(name, 0, ProfileShapeSelector::kMax) != maximum)
            throw std::runtime_error(std::string("VisualBERT engine input mismatch: ") + name);
    }

    void require_output(const char* name, const std::vector<int64_t>& shape) const {
        // The backend sizes device and host output buffers at maximum profile dimensions.
        if (!module_->has_output(name) || module_->tensor_dtype(name) != DType::kFloat32 ||
            module_->tensor_shape(name) != shape)
            throw std::runtime_error(std::string("VisualBERT engine output mismatch: ") + name);
    }

    std::unique_ptr<ITrtModule> module_;
    EngineConfig config_;
    std::mutex execution_;
};

} // namespace
} // namespace trtmc::visual_bert

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::visual_bert;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("visual_bert does not support --kv-cache-size");
    const auto& reader = context.reader;
    if (reader.info().family != kFamily || reader.info().task != kTask)
        throw std::invalid_argument("VisualBERT requires a matching pretraining bundle");
    const auto config = read_config(reader);
    const auto plan = section(reader, "engine.plan");
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error("VisualBERT engine failed to load");
    return new VisualBert(std::move(module), config);
}
