/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/align/runtime/preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cmath>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace trtmc::align {
namespace {

constexpr std::int64_t kProjection = 640;

std::vector<char> section(const BundleReader& bundle, const char* name) {
    const auto* metadata = bundle.find_section(name);
    if (metadata == nullptr || metadata->length == 0)
        throw std::runtime_error(std::string("Missing ALIGN bundle section ") + name);
    return bundle.read_section(name);
}

std::unique_ptr<ITrtModule> engine(const FamilyContext& context, const char* name) {
    const auto plan = section(context.reader, name);
    auto module = context.backend.create_module(plan.data(), plan.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("Could not load ALIGN engine ") + name);
    return module;
}

void require_tensor(const ITrtModule& module, const char* name, DType dtype,
                    const std::vector<std::int64_t>& shape, bool input) {
    const bool present = input ? module.has_input(name) : module.has_output(name);
    if (!present || module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
        throw std::runtime_error(std::string("Invalid ALIGN engine tensor ") + name);
}

std::span<const float> features(const TensorMap& outputs) {
    const auto found = outputs.find("features");
    if (found == outputs.end())
        throw std::runtime_error("ALIGN engine returned no features");
    const auto& tensor = found->second;
    if (tensor.data == nullptr || tensor.dtype != DType::kFloat32 ||
        tensor.shape != std::vector<std::int64_t>{1, kProjection})
        throw std::runtime_error("ALIGN engine returned invalid features");
    return {static_cast<const float*>(tensor.data), kProjection};
}

std::vector<float> pixels(const internal::ImageView& image) {
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.height > std::numeric_limits<std::int32_t>::max() ||
        image.width > std::numeric_limits<std::int32_t>::max() ||
        image.height > std::numeric_limits<std::size_t>::max() / image.width / 3U / sizeof(float) ||
        image.byte_size !=
            static_cast<std::size_t>(image.height) * image.width * 3U * sizeof(float))
        throw std::invalid_argument("ALIGN requires a contiguous Float32 RGB image");
    return prepare_pixels({static_cast<const float*>(image.data), image.byte_size / sizeof(float)},
                          static_cast<std::int32_t>(image.height),
                          static_cast<std::int32_t>(image.width));
}

class Pipeline final : public internal::IModel, public internal::ITextImageToRelevance {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
             WordPiece tokenizer, float temperature)
        : vision_(std::move(vision)), text_(std::move(text)), tokenizer_(std::move(tokenizer)),
          temperature_(temperature) {}

    const char* task() const noexcept override {
        return internal::ITextImageToRelevance::kTask.data();
    }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextImageToRelevance>(*this)};
    }

    internal::RelevanceResult run(const internal::TextImageToRelevanceRequest& request,
                                  internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("ALIGN has no runtime configuration");
        auto input = pixels(request.document);
        auto prompt = tokenizer_.encode(request.query);
        const Tensor image_tensor{input.data(), {1, 3, kImageSize, kImageSize}, DType::kFloat32};
        const Tensor ids{prompt.ids.data(), {kTextLength}, DType::kInt32};
        const Tensor bias{prompt.attention_bias.data(), {1, 1, kTextLength}, DType::kFloat32};

        // A module owns its output buffers. Keep both feature views valid until
        // the score is computed, even if a second caller shares this instance.
        const std::scoped_lock lock(forward_mutex_);
        const auto image_outputs = vision_->forward({{"pixel_values", image_tensor}});
        const auto text_outputs = text_->forward({{"input_ids", ids}, {"attention_bias", bias}});
        internal::RelevanceResult result;
        result.score = relevance(features(image_outputs), features(text_outputs), temperature_);
        result.kind = internal::ScoreKind::Logit;
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> vision_;
    std::unique_ptr<ITrtModule> text_;
    WordPiece tokenizer_;
    float temperature_;
    std::mutex forward_mutex_;
};

} // namespace
} // namespace trtmc::align

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::align;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("align does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextImageToRelevance::kTask)
        throw std::invalid_argument("Unsupported ALIGN runtime task");

    const auto payload = section(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(payload);
    const float temperature = config.at("temperature").get<float>();
    if (config.at("projection_dim") != kProjection || !std::isfinite(temperature) ||
        temperature <= 0)
        throw std::invalid_argument("Invalid ALIGN runtime configuration");

    const auto vocab = section(context.reader, "vocab.txt");
    WordPiece tokenizer({vocab.data(), vocab.size()});
    auto vision = engine(context, "vision.plan");
    auto text = engine(context, "text.plan");
    if (tokenizer.size() != 30522 || vision->input_info().size() != 1 ||
        text->input_info().size() != 2)
        throw std::invalid_argument("Unexpected ALIGN vocabulary or engine inputs");
    require_tensor(*vision, "pixel_values", trtmc::DType::kFloat32, {1, 3, kImageSize, kImageSize},
                   true);
    require_tensor(*text, "input_ids", trtmc::DType::kInt32, {kTextLength}, true);
    require_tensor(*text, "attention_bias", trtmc::DType::kFloat32, {1, 1, kTextLength}, true);
    require_tensor(*vision, "features", trtmc::DType::kFloat32, {1, kProjection}, false);
    require_tensor(*text, "features", trtmc::DType::kFloat32, {1, kProjection}, false);
    return new Pipeline(std::move(vision), std::move(text), std::move(tokenizer), temperature);
}
