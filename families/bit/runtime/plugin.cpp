/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bit/runtime/bundle_config.h"
#include "families/bit/runtime/image_preprocess.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::bit {
namespace {

const std::vector<std::int64_t> kInputShape{1, 3, kImageSide, kImageSide};
const std::vector<std::int64_t> kOutputShape{1, kClasses};

void require_tensor(const std::vector<TensorInfo>& tensors, const char* name,
                    const std::vector<std::int64_t>& shape) {
    if (tensors.size() != 1 || tensors.front().name != name || tensors.front().shape != shape ||
        tensors.front().dtype != DType::kFloat32) {
        throw std::runtime_error(std::string("Invalid BiT-50 engine binding: ") + name);
    }
}

std::vector<float> preprocess_input(const internal::ImageView& image) {
    if (!image.data || image.channels != 3 || image.height == 0 || image.width == 0 ||
        image.height > std::numeric_limits<std::int32_t>::max() ||
        image.width > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("BiT-50 requires a nonempty RGB image");
    }
    const auto elements = static_cast<std::uint64_t>(image.height) * image.width * 3;
    if (image.format == internal::ImageFormat::UInt8 && image.byte_size == elements) {
        return preprocess({static_cast<const std::uint8_t*>(image.data), image.byte_size},
                          image.height, image.width);
    }
    if (image.format != internal::ImageFormat::Float32 ||
        elements > std::numeric_limits<std::size_t>::max() / sizeof(float) ||
        image.byte_size != elements * sizeof(float)) {
        throw std::invalid_argument("BiT-50 requires packed uint8 or float32 RGB pixels");
    }

    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(elements));
    const auto* source = static_cast<const std::byte*>(image.data);
    for (std::size_t i = 0; i < rgb.size(); ++i) {
        float value;
        std::memcpy(&value, source + i * sizeof(float), sizeof(value));
        if (!std::isfinite(value) || value < 0.F || value > 1.F)
            throw std::invalid_argument("BiT-50 requires finite float32 RGB pixels in [0, 1]");
        rgb[i] = static_cast<std::uint8_t>(std::lround(value * 255.F));
    }
    return preprocess({rgb.data(), rgb.size()}, image.height, image.width);
}

class Pipeline final : public internal::IModel, public internal::IImageToClassScores {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, std::vector<std::string> labels)
        : engine_(std::move(engine)), labels_(std::move(labels)) {
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("BiT-50 engine failed to load");
        require_tensor(engine_->input_info(), "pixel_values", kInputShape);
        require_tensor(engine_->output_info(), "logits", kOutputShape);
    }

    const char* task() const noexcept override {
        return internal::IImageToClassScores::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToClassScores>(*this)};
    }

    internal::LabelScoresResult run(const internal::ImageToClassScoresRequest& request,
                                    internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("BiT-50 has no runtime configuration");
        auto values = preprocess_input(request.image);
        Tensor pixels;
        pixels.data = values.data();
        pixels.shape = kInputShape;
        pixels.dtype = DType::kFloat32;
        const auto outputs = engine_->forward({{"pixel_values", pixels}});
        const auto found = outputs.find("logits");
        if (found == outputs.end() || !found->second.data || found->second.shape != kOutputShape ||
            found->second.dtype != DType::kFloat32) {
            throw std::runtime_error("BiT-50 forward did not produce valid logits");
        }
        internal::LabelScoresResult result;
        result.scores.resize(kClasses);
        std::memcpy(result.scores.data(), found->second.data, kClasses * sizeof(float));
        if (!std::all_of(result.scores.begin(), result.scores.end(),
                         [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("BiT-50 forward produced non-finite logits");
        result.kind = internal::ScoreKind::Logit;
        result.labels = labels_;
        return result;
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    std::vector<std::string> labels_;
};

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (!section || section->length == 0)
        throw std::runtime_error(std::string("BiT-50 bundle is missing ") + name);
    return bundle.read_section(name);
}

} // namespace
} // namespace trtmc::bit

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::bit;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("bit does not support --kv-cache-size");
    if (context.reader.info().task != internal::IImageToClassScores::kTask)
        throw std::invalid_argument("BiT-50 requires image_to_class_scores");
    auto labels = parse_labels(require_section(context.reader, "runtime.json"));
    const auto plan = require_section(context.reader, "model.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), ModuleCreateOptions{});
    return new Pipeline(std::move(engine), std::move(labels));
}
