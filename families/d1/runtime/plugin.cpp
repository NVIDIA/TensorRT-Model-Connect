/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/d1/runtime/decision.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace trtmc::d1 {
namespace {

struct Binding {
    const char* name;
    DType dtype;
    std::vector<std::int64_t> shape; // -1 marks the dynamic row axis
    std::int64_t min_rows{0};        // rows the input profile must accept; 0 for outputs and
    std::int64_t max_rows{0};        // static inputs
};

// The module reports a dynamic axis at its current extent: only the other axes are compared.
bool same_shape(const std::vector<std::int64_t>& actual,
                const std::vector<std::int64_t>& expected) {
    if (actual.size() != expected.size())
        return false;
    for (std::size_t i = 0; i < actual.size(); ++i)
        if (expected[i] != -1 && actual[i] != expected[i])
            return false;
    return true;
}

// The engine must have exactly these inputs and outputs, with these types and shapes, and its
// profile must accept every row count the runtime can pass.
void check_engine(const ITrtModule& module, const char* engine, const std::vector<Binding>& inputs,
                  const std::vector<Binding>& outputs) {
    auto fail = [&](const std::string& what) {
        throw std::invalid_argument(std::string("d1 ") + engine + " engine: " + what);
    };
    if (module.input_info().size() != inputs.size() ||
        module.output_info().size() != outputs.size())
        fail("unexpected number of inputs or outputs");
    if (module.optimization_profile_count() < 1)
        fail("has no optimization profile");
    for (const auto& binding : inputs) {
        if (!module.has_input(binding.name))
            fail(std::string("lacks ") + binding.name);
        if (module.tensor_dtype(binding.name) != binding.dtype ||
            !same_shape(module.tensor_shape(binding.name), binding.shape))
            fail(std::string(binding.name) + " has another type or shape");
        if (binding.max_rows == 0 && !module.input_is_dynamic(binding.name))
            continue;
        const auto low = module.input_profile_shape(binding.name, 0, ProfileShapeSelector::kMin);
        const auto opt = module.input_profile_shape(binding.name, 0, ProfileShapeSelector::kOpt);
        const auto high = module.input_profile_shape(binding.name, 0, ProfileShapeSelector::kMax);
        if (!same_shape(low, binding.shape) || !same_shape(opt, binding.shape) ||
            !same_shape(high, binding.shape))
            fail(std::string(binding.name) + " profile has unexpected dimensions");
        if (binding.max_rows > 0 && (low[0] <= 0 || low[0] > binding.min_rows || opt[0] < low[0] ||
                                     opt[0] > high[0] || high[0] < binding.max_rows))
            fail(std::string(binding.name) + " profile does not cover " +
                 std::to_string(binding.min_rows) + " to " + std::to_string(binding.max_rows) +
                 " rows");
    }
    for (const auto& binding : outputs) {
        if (!module.has_output(binding.name))
            fail(std::string("lacks ") + binding.name);
        if (module.tensor_dtype(binding.name) != binding.dtype ||
            module.tensor_shape(binding.name) != binding.shape)
            fail(std::string(binding.name) + " has another type or shape");
    }
}

std::vector<std::uint16_t> bf16_table(const BundleReader& reader, const char* section,
                                      std::size_t values) {
    const auto expected = static_cast<std::uint64_t>(values) * sizeof(std::uint16_t);
    const auto* info = reader.find_section(section);
    if (info == nullptr || info->length != expected)
        throw std::invalid_argument(std::string("d1 ") + section + " has the wrong size");
    const auto bytes = reader.read_section(section);
    if (bytes.size() != values * sizeof(std::uint16_t))
        throw std::invalid_argument(std::string("d1 ") + section + " has the wrong size");
    std::vector<std::uint16_t> table(values);
    std::memcpy(table.data(), bytes.data(), bytes.size());
    return table;
}

constexpr std::uint64_t kMaxRuntimeJsonBytes = 1U << 20;
constexpr std::uint64_t kMaxTokenizerJsonBytes = 64U << 20;

std::vector<char> bounded_section(const BundleReader& reader, const char* section,
                                  std::uint64_t max_bytes) {
    const auto* info = reader.find_section(section);
    if (info == nullptr || info->length == 0 || info->length > max_bytes)
        throw std::invalid_argument(std::string("d1 ") + section + " has an invalid size");
    return reader.read_section(section);
}

Runtime load_runtime(const BundleReader& reader) {
    const auto config = bounded_section(reader, "runtime.json", kMaxRuntimeJsonBytes);
    const auto tokenizer = bounded_section(reader, "tokenizer.json", kMaxTokenizerJsonBytes);
    auto runtime = parse_runtime(std::string_view(config.data(), config.size()),
                                 std::string_view(tokenizer.data(), tokenizer.size()));
    runtime.embedding = bf16_table(
        reader, "embedding.bin", static_cast<std::size_t>(runtime.vocab_size * runtime.text_width));
    runtime.positions =
        bf16_table(reader, "positions.bin",
                   static_cast<std::size_t>(runtime.position_side) * runtime.position_side *
                       static_cast<std::size_t>(runtime.vision_width));
    return runtime;
}

class Pipeline final : public IStructuredDecision {
  public:
    explicit Pipeline(const FamilyContext& context) : runtime_(load_runtime(context.reader)) {
        auto load = [&](const char* section) {
            const auto plan = context.reader.read_section(section);
            if (plan.empty())
                throw std::invalid_argument(std::string("d1 ") + section + " is empty");
            // Shared trtmc core bundle-loading interface (core/runtime/loader/family_loader.cpp);
            // TensorRT deserialization requires locally built or otherwise trusted bundles.
            ModuleCreateOptions options;
            options.stream = stream_;
            auto module = context.backend.create_module(plan.data(), plan.size(), options);
            if (!module || !module->ok())
                throw std::runtime_error(std::string("cannot load d1 ") + section);
            if (!stream_)
                stream_ = module->stream();
            module->set_timing_label(std::string("d1 ") + section);
            return module;
        };
        vision_ = load("vision.plan");
        backbone_ = load("backbone.plan");
        const auto width = runtime_.text_width, dim = runtime_.head_dim;
        const std::int64_t patches = runtime_.image.max_patches;
        const std::int64_t length = runtime_.max_sequence_length;
        std::int64_t vision_out_rows = -1;
        if (vision_->optimization_profile_count() >= 1 && vision_->has_input("patches") &&
            vision_->has_input("positions") && vision_->has_input("unshuffle")) {
            const auto max_patches =
                vision_->input_profile_shape("patches", 0, ProfileShapeSelector::kMax);
            const auto max_positions =
                vision_->input_profile_shape("positions", 0, ProfileShapeSelector::kMax);
            const auto max_unshuffle =
                vision_->input_profile_shape("unshuffle", 0, ProfileShapeSelector::kMax);
            if (!max_patches.empty() && !max_positions.empty() && !max_unshuffle.empty() &&
                max_patches[0] == max_positions[0] && max_patches[0] == max_unshuffle[0] &&
                max_patches[0] > 0 && max_patches[0] % 4 == 0)
                vision_out_rows = max_patches[0] / 4;
        }
        check_engine(*vision_, "vision",
                     {{"patches", DType::kFloat32, {-1, runtime_.patch_values}, 4, patches},
                      {"positions", DType::kBFloat16, {-1, runtime_.vision_width}, 4, patches},
                      {"unshuffle", DType::kInt32, {-1}, 4, patches}},
                     {{"image_features", DType::kBFloat16, {vision_out_rows, width}}});
        check_engine(*backbone_, "decoder",
                     {{"hidden_states", DType::kBFloat16, {-1, width}, 1, length},
                      {"rope_cos", DType::kFloat32, {-1, 1, dim}, 1, length},
                      {"rope_sin", DType::kFloat32, {-1, 1, dim}, 1, length},
                      {"last_index", DType::kInt32, {1}}},
                     {{"logits", DType::kFloat32, {1, runtime_.vocab_size}}});
    }

    StructuredDecisionResult decide(const StructuredDecisionRequest& request) override {
        std::lock_guard<std::mutex> guard(mutex_);
        if (!vision_->ok() || !backbone_->ok())
            throw std::runtime_error("d1 pipeline is unusable after a CUDA stream failure");
        if (!request.videos.empty())
            throw std::invalid_argument("d1 reads images, not videos");
        if (request.max_state_tokens != -1)
            throw std::invalid_argument("d1 keeps the whole state; max_state_tokens must be -1");
        const auto record = parse_record(request.document);
        const auto images = prepare_request_images(request.images, runtime_);
        const auto plan = plan_passes(runtime_, record, images);
        const auto features = encode_images(images);
        if (features.size() / runtime_.text_width != plan.image_positions.size())
            throw std::invalid_argument("image tokens and image features do not match");

        StructuredDecisionResult result;
        result.input_tokens = plan.input_tokens;
        Json answers = Json::object();
        for (std::size_t q = 0; q < record.questions.size(); ++q) {
            const auto logits = run_decoder(plan.passes[q], plan.image_positions, features);
            auto scores = read_decision(runtime_, record.questions[q], logits);
            answers[record.questions[q].name] = answer(record.questions[q], scores.probabilities);
            result.scores.push_back(to_task_scores(record.questions[q], scores));
        }
        result.document =
            Json({{"answers", answers},
                  {"usage", {{"input_tokens", plan.input_tokens}, {"output_tokens", 0}}}})
                .dump();
        return result;
    }

  private:
    // Image features of every crop of every image, in prompt order, BF16 rows of text_width.
    std::vector<std::uint16_t> encode_images(const std::vector<PreparedImage>& images) {
        std::vector<std::uint16_t> features;
        for (const auto& image : images) {
            for (const auto& crop : image.crops) {
                const auto count = static_cast<std::int64_t>(crop.grid_height) * crop.grid_width;
                auto positions =
                    resample_positions(runtime_.positions, runtime_.position_side,
                                       runtime_.vision_width, crop.grid_height, crop.grid_width);
                auto order = unshuffle_order(crop.grid_height, crop.grid_width);
                const auto outputs = vision_->forward({
                    {"patches",
                     {const_cast<float*>(crop.patches.data()),
                      {count, runtime_.patch_values},
                      DType::kFloat32}},
                    {"positions",
                     {positions.data(), {count, runtime_.vision_width}, DType::kBFloat16}},
                    {"unshuffle", {order.data(), {count}, DType::kInt32}},
                });
                const auto& out = outputs.at("image_features");
                const std::vector<std::int64_t> expected_shape{count / 4, runtime_.text_width};
                if (out.dtype != DType::kBFloat16 || out.shape != expected_shape)
                    throw std::runtime_error("vision engine returned an unexpected feature shape");
                const auto* rows = static_cast<const std::uint16_t*>(out.data);
                features.insert(features.end(), rows, rows + out.numel());
            }
        }
        return features;
    }

    std::vector<float> run_decoder(const Pass& pass,
                                   const std::vector<std::size_t>& image_positions,
                                   const std::vector<std::uint16_t>& features) {
        const auto length = static_cast<std::int64_t>(pass.ids.size());
        auto hidden = embed(runtime_, pass, image_positions, features);
        std::vector<float> cos, sin;
        rotary_tables(runtime_, length, cos, sin);
        std::int32_t last = static_cast<std::int32_t>(length - 1);
        const auto outputs = backbone_->forward({
            {"hidden_states", {hidden.data(), {length, runtime_.text_width}, DType::kBFloat16}},
            {"rope_cos", {cos.data(), {length, 1, runtime_.head_dim}, DType::kFloat32}},
            {"rope_sin", {sin.data(), {length, 1, runtime_.head_dim}, DType::kFloat32}},
            {"last_index", {&last, {1}, DType::kInt32}},
        });
        const auto& out = outputs.at("logits");
        const std::vector<std::int64_t> expected_shape{1, runtime_.vocab_size};
        if (out.dtype != DType::kFloat32 || out.shape != expected_shape)
            throw std::runtime_error("decoder engine returned an unexpected logits shape");
        const auto* values = static_cast<const float*>(out.data);
        return {values, values + out.numel()};
    }

    Runtime runtime_;
    std::unique_ptr<ITrtModule> vision_, backbone_;
    cudaStream_t stream_{nullptr};
    std::mutex mutex_;
};
} // namespace
} // namespace trtmc::d1

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("d1 does not support --kv-cache-size");
    return new trtmc::d1::Pipeline(context);
}
