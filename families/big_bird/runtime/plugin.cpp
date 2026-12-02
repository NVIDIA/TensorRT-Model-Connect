/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/big_bird/runtime/attention.h"
#include "families/big_bird/runtime/config.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::big_bird {
namespace {

constexpr std::int32_t kVocabulary = 50358;
constexpr std::int32_t kSegments = 2;
using Task = internal::ITextPredictionPositionsToTokenScores;
using Shape = std::vector<std::int64_t>;

std::vector<char> read_section(const BundleReader& reader, const char* name) {
    const auto* section = reader.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("Missing BigBird bundle section: " + std::string(name));
    return reader.read_section(name);
}

int sequence_limit(const BundleReader& reader) {
    const auto* section = reader.find_section("runtime.json");
    if (section == nullptr || section->length == 0 || section->length > 1024)
        throw std::runtime_error("Invalid BigBird config section size");
    const auto data = reader.read_section("runtime.json");
    return parse_runtime_limit({data.data(), data.size()});
}

void check_input(const ITrtModule& engine, const char* name, DType type, const Shape& shape,
                 const Shape& min, const Shape& max) {
    if (!engine.has_input(name) || engine.tensor_dtype(name) != type ||
        !engine.input_is_dynamic(name) ||
        engine.input_rank(name) != static_cast<int>(shape.size()) ||
        engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin) != min ||
        engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax) != max)
        throw std::runtime_error("Unexpected BigBird input: " + std::string(name));
}

void check_engine(const ITrtModule& engine, int limit) {
    if (!engine.ok() || engine.optimization_profile_count() != 1 ||
        engine.input_info().size() != 5 || engine.output_info().size() != 1)
        throw std::runtime_error("Invalid BigBird engine");
    for (const auto* name : {"input_ids", "position_ids", "segment_ids", "prediction_positions"})
        check_input(engine, name, DType::kInt32, {-1}, {1}, {limit});
    check_input(engine, "attention_bias", DType::kFloat32, {1, -1, -1}, {1, 1, 1},
                {1, limit, limit});
    if (!engine.has_output("logits") || engine.tensor_dtype("logits") != DType::kFloat32 ||
        engine.tensor_shape("logits") != Shape{limit, kVocabulary})
        throw std::runtime_error("Unexpected BigBird output");
}

template <typename T>
Tensor host_tensor(std::vector<T>& data, Shape shape, DType type) {
    Tensor result;
    result.data = data.data();
    result.shape = std::move(shape);
    result.dtype = type;
    return result;
}

class Model final : public internal::IModel,
                    public internal::ITextPredictionPositionsToTokenScores {
  public:
    Model(std::unique_ptr<ITrtModule> engine, int limit)
        : engine_(std::move(engine)), limit_(limit) {
        check_engine(*engine_, limit_);
    }

    const char* task() const noexcept override { return Task::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<Task>(*this)};
    }

    internal::VocabularyScoresResult
    run(const internal::TextPredictionPositionsToTokenScoresRequest& request,
        internal::ConfigView options) override {
        if (!options.empty())
            throw internal::ConfigError("BigBird does not take runtime configuration");
        const auto length = request.token_ids.size();
        const auto rows = request.prediction_positions.size();
        const auto limit = static_cast<std::size_t>(limit_);
        if (length == 0 || length > limit || rows == 0 || rows > limit ||
            (request.segment_ids.size() != 0 && request.segment_ids.size() != length) ||
            (request.attention_mask.size() != 0 && request.attention_mask.size() != length))
            throw std::invalid_argument("Invalid BigBird request dimensions");

        std::vector<std::int32_t> ids(length), positions(length), segments(length, 0);
        std::vector<std::uint8_t> keep(length, 1);
        std::iota(positions.begin(), positions.end(), 0);
        for (std::size_t index = 0; index < length; ++index) {
            const auto token = request.token_ids[index];
            const auto segment = request.segment_ids.size() == 0 ? 0 : request.segment_ids[index];
            if (token < 0 || token >= kVocabulary || segment < 0 || segment >= kSegments)
                throw std::invalid_argument("BigBird token or segment ID is out of range");
            ids[index] = static_cast<std::int32_t>(token);
            segments[index] = static_cast<std::int32_t>(segment);
            if (request.attention_mask.size() != 0)
                keep[index] = request.attention_mask[index];
        }

        internal::VocabularyScoresResult result;
        result.vocabulary_id = "google/bigbird-roberta-base";
        std::vector<std::int32_t> selected;
        selected.reserve(rows);
        result.positions.reserve(rows);
        for (const auto index : request.prediction_positions) {
            if (index >= length || keep[index] == 0)
                throw std::invalid_argument("BigBird prediction position is not an active token");
            selected.push_back(static_cast<std::int32_t>(index));
            internal::FeatureToken token;
            token.token_index = index;
            token.token_id = ids[index];
            result.positions.push_back(token);
        }
        auto bias = attention_bias({keep.data(), keep.size()}, request.blocked_attention);
        const auto n = static_cast<std::int64_t>(length);
        const auto m = static_cast<std::int64_t>(rows);
        const std::lock_guard lock(forward_mutex_);
        const auto outputs = engine_->forward({
            {"input_ids", host_tensor(ids, {n}, DType::kInt32)},
            {"position_ids", host_tensor(positions, {n}, DType::kInt32)},
            {"segment_ids", host_tensor(segments, {n}, DType::kInt32)},
            {"prediction_positions", host_tensor(selected, {m}, DType::kInt32)},
            {"attention_bias", host_tensor(bias, {1, n, n}, DType::kFloat32)},
        });
        const auto found = outputs.find("logits");
        if (found == outputs.end() || found->second.shape != Shape{m, kVocabulary} ||
            found->second.dtype != DType::kFloat32 || found->second.data == nullptr)
            throw std::runtime_error("BigBird returned invalid logits");
        const auto* data = static_cast<const float*>(found->second.data);
        const auto count = rows * kVocabulary;
        if (!std::all_of(data, data + count, [](float v) { return std::isfinite(v); }))
            throw std::runtime_error("BigBird returned non-finite logits");
        result.logits.rows = rows;
        result.logits.columns = kVocabulary;
        result.logits.values.assign(data, data + count);
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    int limit_;
    std::mutex forward_mutex_;
};

} // namespace
} // namespace trtmc::big_bird

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::big_bird;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("big_bird does not support --kv-cache-size");
    if (context.reader.info().task != Task::kTask)
        throw std::invalid_argument("Invalid BigBird Task");
    const auto limit = sequence_limit(context.reader);
    const auto plan = read_section(context.reader, "model.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine)
        throw std::runtime_error("Could not load BigBird TensorRT engine");
    return new Model(std::move(engine), limit);
}
