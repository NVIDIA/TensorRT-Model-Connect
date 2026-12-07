/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/tapas/runtime/strict_json.h"
#include "families/tapas/runtime/table.h"
#include "families/tapas/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace trtmc::tapas {
namespace {

using Task = internal::IContextQuestionAnswering;

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (!section || section->length == 0)
        throw std::runtime_error("TAPAS bundle is missing " + std::string(name));
    return bundle.read_section(name);
}

std::int64_t extent(const nlohmann::json& config, const char* name, std::uint64_t min,
                    std::uint64_t max) {
    if (!config.contains(name) || !config.at(name).is_number_unsigned())
        throw std::runtime_error("TAPAS invalid runtime configuration field " + std::string(name));
    const auto size = config.at(name).get<std::uint64_t>();
    if (size < min || size > max)
        throw std::runtime_error("TAPAS runtime extent outside the supported range");
    return static_cast<std::int64_t>(size);
}

Limits read_limits(const BundleReader& bundle) {
    const auto bytes = require_section(bundle, "runtime.json");
    const auto config = parse_json({bytes.data(), bytes.size()});
    return {extent(config, "sequence_length", 4, 1024), extent(config, "num_rows", 2, 64),
            extent(config, "num_columns", 2, 32), extent(config, "vocab_size", 1, 30522)};
}

std::string type_name(std::size_t index) {
    return "type_" + std::to_string(index);
}

void validate_binding(const ITrtModule& module, bool input, const std::string& name, DType dtype,
                      const std::vector<std::int64_t>& shape) {
    const bool exists = input ? module.has_input(name) : module.has_output(name);
    if (!exists || module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
        throw std::runtime_error("TAPAS invalid engine binding " + name);
}

Tensor host_tensor(void* data, DType type, std::vector<std::int64_t> shape) {
    Tensor tensor;
    tensor.data = data;
    tensor.dtype = type;
    tensor.shape = std::move(shape);
    return tensor;
}

const float* output_data(const TensorMap& outputs, const char* name, std::int64_t count) {
    const auto iter = outputs.find(name);
    if (iter == outputs.end() || iter->second.dtype != DType::kFloat32 ||
        iter->second.shape != std::vector<std::int64_t>{count} || !iter->second.data)
        throw std::runtime_error("TAPAS invalid engine output " + std::string(name));
    return static_cast<const float*>(iter->second.data);
}

class Pipeline final : public internal::IModel, public internal::IContextQuestionAnswering {
  public:
    Pipeline(std::unique_ptr<ITrtModule> module, std::unique_ptr<ITokenizer> tokenizer,
             Limits limits)
        : module_(std::move(module)), tokenizer_(std::move(tokenizer)), limits_(limits),
          specials_{tokenizer_->id_for_token("[CLS]"), tokenizer_->id_for_token("[SEP]"),
                    tokenizer_->id_for_token("[EMPTY]")} {
        if (!module_ || !module_->ok() || module_->input_info().size() != 10 ||
            module_->output_info().size() != 3)
            throw std::runtime_error("TAPAS engine has an invalid interface");
        for (auto token : {specials_.cls, specials_.sep, specials_.empty})
            if (token <= 0 || token >= limits_.vocab_size)
                throw std::runtime_error("TAPAS tokenizer is missing a required special token");
        if (tokenizer_->id_for_token("[PAD]") != 0)
            throw std::runtime_error("TAPAS tokenizer has an invalid padding ID");
        const std::vector<std::int64_t> seq{limits_.sequence_length};
        validate_binding(*module_, true, "input_ids", DType::kInt32, seq);
        validate_binding(*module_, true, "position_ids", DType::kInt32, seq);
        for (std::size_t i = 0; i < 7; ++i)
            validate_binding(*module_, true, type_name(i), DType::kInt32, seq);
        validate_binding(*module_, true, "attention_bias", DType::kFloat32,
                         {1, 1, limits_.sequence_length});
        validate_binding(*module_, false, "cell_scores", DType::kFloat32, seq);
        validate_binding(*module_, false, "column_scores", DType::kFloat32, seq);
        validate_binding(*module_, false, "aggregation_scores", DType::kFloat32, {4});
    }

    const char* task() const noexcept override { return Task::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<Task>(*this)};
    }

    TextResult run(const internal::ContextQuestionAnsweringRequest& request,
                   internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("TAPAS table QA has no runtime configuration");
        const auto start = std::chrono::steady_clock::now();
        auto features =
            prepare(request.question, request.context, limits_, specials_,
                    [this](const std::string& text) { return tokenizer_->encode(text); });
        const auto size = limits_.sequence_length;
        TensorMap inputs;
        inputs.emplace("input_ids", host_tensor(features.input_ids.data(), DType::kInt32, {size}));
        inputs.emplace("position_ids",
                       host_tensor(features.position_ids.data(), DType::kInt32, {size}));
        for (std::size_t i = 0; i < features.types.size(); ++i)
            inputs.emplace(type_name(i),
                           host_tensor(features.types[i].data(), DType::kInt32, {size}));
        inputs.emplace("attention_bias",
                       host_tensor(features.attention_bias.data(), DType::kFloat32, {1, 1, size}));

        const std::lock_guard<std::mutex> lock(mutex_);
        const auto output = module_->forward(inputs);
        const auto* cell = output_data(output, "cell_scores", size);
        const auto* column = output_data(output, "column_scores", size);
        const auto* operation = output_data(output, "aggregation_scores", 4);
        std::array<float, 4> aggregation{};
        std::copy_n(operation, aggregation.size(), aggregation.begin());
        auto text = answer(features, {cell, cell + size}, {column, column + size}, aggregation);
        const std::chrono::duration<double, std::milli> elapsed =
            std::chrono::steady_clock::now() - start;
        return {std::move(text), {}, elapsed.count()};
    }

  private:
    std::unique_ptr<ITrtModule> module_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Limits limits_;
    SpecialTokens specials_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::tapas

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::tapas;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("tapas does not support --kv-cache-size");
    if (context.reader.info().task != Task::kTask)
        throw std::invalid_argument("TAPAS requires context_question_answering without a KV cache");
    auto limits = read_limits(context.reader);
    const auto bytes = require_section(context.reader, "tokenizer.json");
    const auto unicode = require_section(context.reader, "unicode.json");
    auto tokenizer = CreateWordPieceTokenizer({bytes.data(), bytes.size()}, limits.vocab_size,
                                              {unicode.data(), unicode.size()});
    if (!tokenizer)
        throw std::runtime_error("TAPAS bundle does not contain a usable WordPiece tokenizer");
    const auto plan = require_section(context.reader, "engine.plan");
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    return new Pipeline(std::move(module), std::move(tokenizer), limits);
}
