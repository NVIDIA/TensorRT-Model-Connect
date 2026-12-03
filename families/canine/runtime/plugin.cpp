/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/canine/runtime/input.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>

namespace trtmc::canine {
namespace {

constexpr std::array<const char*, 3> kInputNames{"input_ids", "attention_mask", "molecule_indices"};

std::size_t validate_engine(const ITrtModule& engine) {
    if (!engine.ok() || engine.optimization_profile_count() != 1 ||
        engine.input_info().size() != kInputNames.size() || engine.output_info().size() != 2)
        throw std::runtime_error("CANINE bundle has an invalid engine");
    std::vector<std::int64_t> capacity;
    for (const auto* name : kInputNames) {
        if (!engine.has_input(name) || engine.tensor_dtype(name) != DType::kInt32 ||
            !engine.input_is_dynamic(name) || engine.input_rank(name) != 1)
            throw std::runtime_error("CANINE engine has an invalid input: " + std::string(name));
        const auto min = engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin);
        const auto max = engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax);
        if (min != std::vector<std::int64_t>{kDownsamplingRate} || max.size() != 1 ||
            max.front() < static_cast<std::int64_t>(kDownsamplingRate) ||
            max.front() > static_cast<std::int64_t>(kMaxLength) ||
            (!capacity.empty() && max != capacity))
            throw std::runtime_error("CANINE engine has inconsistent input profiles");
        capacity = max;
    }
    for (const auto& [name, rows] : std::array<std::pair<const char*, std::int64_t>, 2>{
             {{"last_hidden_state", capacity.front()}, {"pooler_output", 1}}}) {
        if (!engine.has_output(name) || engine.tensor_dtype(name) != DType::kFloat32 ||
            engine.tensor_shape(name) != std::vector<std::int64_t>{rows, kHiddenWidth})
            throw std::runtime_error("CANINE engine has an invalid output: " + std::string(name));
    }
    return static_cast<std::size_t>(capacity.front());
}

class Model final : public internal::IModel,
                    public internal::ITextToTokenFeatures,
                    public internal::ITextToPooledFeatures {
  public:
    Model(std::unique_ptr<ITrtModule> engine, std::string primary)
        : engine_(std::move(engine)), primary_(std::move(primary)),
          capacity_(validate_engine(*engine_)) {}

    const char* task() const noexcept override { return primary_.c_str(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextToTokenFeatures>(*this),
                internal::bind<internal::ITextToPooledFeatures>(*this)};
    }

    internal::TokenFeaturesResult run(const internal::TextToTokenFeaturesRequest& request,
                                      internal::ConfigView config) override {
        const auto ids = resolve(request.text, config);
        internal::TokenFeaturesResult result;
        result.features = {forward(ids, false), ids.size(), kHiddenWidth};
        result.tokens.reserve(ids.size());
        const bool framed = std::holds_alternative<std::string_view>(request.text);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const bool inserted = framed && (i == 0 || i == ids.size() - 1);
            result.tokens.push_back({ids[i], inserted ? -1 : 0, i});
        }
        return result;
    }

    internal::PooledFeaturesResult run(const internal::TextToPooledFeaturesRequest& request,
                                       internal::ConfigView config) override {
        return {forward(resolve(request.text, config), true), "cls", "none"};
    }

  private:
    std::vector<std::int32_t> resolve(const internal::TextSource& text,
                                      internal::ConfigView config) const {
        if (!config.empty())
            throw internal::ConfigError("CANINE feature tasks have no runtime configuration");
        if (const auto* string = std::get_if<std::string_view>(&text))
            return encode_text(*string, capacity_);
        const auto ids = std::get<Span<const std::int32_t>>(text);
        if (ids.empty() || ids.size() > capacity_)
            throw std::invalid_argument("CANINE codepoint count is outside engine capacity");
        return {ids.begin(), ids.end()};
    }

    std::vector<float> forward(const std::vector<std::int32_t>& ids, bool pooled) {
        auto input = prepare_input(ids, capacity_);
        const auto length = static_cast<std::int64_t>(input.ids.size());
        TensorMap inputs;
        inputs.emplace(kInputNames[0], Tensor{input.ids.data(), {length}, DType::kInt32});
        inputs.emplace(kInputNames[1], Tensor{input.mask.data(), {length}, DType::kInt32});
        inputs.emplace(kInputNames[2], Tensor{input.molecules.data(), {length}, DType::kInt32});

        std::lock_guard lock(mutex_);
        const auto outputs = engine_->forward(inputs);
        const char* name = pooled ? "pooler_output" : "last_hidden_state";
        const auto found = outputs.find(name);
        if (found == outputs.end() || found->second.data == nullptr ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<std::int64_t>{pooled ? 1 : length, kHiddenWidth})
            throw std::runtime_error("CANINE engine returned invalid features");
        const auto count = (pooled ? 1 : ids.size()) * kHiddenWidth;
        std::vector<float> result(count);
        std::memcpy(result.data(), found->second.data, count * sizeof(float));
        if (!std::all_of(result.begin(), result.end(),
                         [](float value) { return std::isfinite(value); }))
            throw std::runtime_error("CANINE engine returned nonfinite features");
        return result;
    }

    std::unique_ptr<ITrtModule> engine_;
    const std::string primary_;
    const std::size_t capacity_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::canine

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    const auto& task = context.reader.info().task;
    if (task != internal::ITextToTokenFeatures::kTask &&
        task != internal::ITextToPooledFeatures::kTask)
        throw std::invalid_argument("CANINE bundle has an unsupported primary task");
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("canine does not support --kv-cache-size");
    auto plan = context.reader.read_section("engine.plan");
    if (plan.empty())
        throw std::runtime_error("CANINE bundle has an empty engine plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine)
        throw std::runtime_error("CANINE engine failed to load");
    return new canine::Model(std::move(engine), task);
}
