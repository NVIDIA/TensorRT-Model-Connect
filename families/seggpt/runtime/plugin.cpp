/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/seggpt/runtime/image_ops.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace trtmc::seggpt {
namespace {

constexpr std::uint32_t kSide = 448;
constexpr std::size_t kPlane = kSide * kSide;
constexpr std::uint32_t kMaxAxis = 8192;
constexpr std::int32_t kMaxLabel = 255;
constexpr std::array<float, 3> kMean{0.485F, 0.456F, 0.406F};
constexpr std::array<float, 3> kStd{0.229F, 0.224F, 0.225F};
constexpr auto kImagePair = "image_pair";
constexpr auto kExemplarMask = "exemplar_mask";
constexpr auto kPredictedMask = "predicted_mask";
using Color = std::array<std::uint8_t, 3>;

std::size_t validate_image(const internal::ImageView& image) {
    if (!image.data || image.channels != 3 || image.height == 0 || image.width == 0 ||
        image.height > kMaxAxis || image.width > kMaxAxis)
        throw std::invalid_argument(
            "SegGPT requires contiguous RGB input up to 8192 pixels per axis");
    const auto pixels = static_cast<std::size_t>(image.height) * image.width;
    if (image.format == internal::ImageFormat::UInt8 && image.byte_size == pixels * 3)
        return pixels;
    if (image.format == internal::ImageFormat::Float32 &&
        image.byte_size == pixels * 3 * sizeof(float) &&
        reinterpret_cast<std::uintptr_t>(image.data) % alignof(float) == 0)
        return pixels;
    throw std::invalid_argument(
        "SegGPT RGB inputs must contain exactly H×W×3 uint8 or float32 values");
}

std::vector<std::uint8_t> resize_rgb(const internal::ImageView& image) {
    const auto pixels = validate_image(image);
    if (image.format == internal::ImageFormat::UInt8)
        return resize_bicubic_rgb8(static_cast<const std::uint8_t*>(image.data), image.height,
                                   image.width, kSide, kSide);

    const auto* input = static_cast<const float*>(image.data);
    std::vector<std::uint8_t> bytes(pixels * 3);
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        if (!(input[i] >= 0.0F && input[i] <= 1.0F))
            throw std::invalid_argument("SegGPT float RGB values must lie in [0, 1]");
        bytes[i] = static_cast<std::uint8_t>(std::lround(input[i] * 255.0F));
    }
    return resize_bicubic_rgb8(bytes.data(), image.height, image.width, kSide, kSide);
}

float normalize(std::uint8_t value, std::size_t channel) {
    return (static_cast<float>(static_cast<double>(value) / 255.0) - kMean[channel]) /
           kStd[channel];
}

std::vector<Color> make_palette(std::int32_t max_label) {
    // Match SegGptImageProcessor's integer color cube for the selected class count.
    auto base = static_cast<std::int32_t>(std::pow(max_label, 1.0 / 3.0)) + 1;
    const auto step = 256 / base;
    std::vector<Color> palette(static_cast<std::size_t>(max_label) + 1);
    for (std::int32_t i = 0; i < max_label; ++i) {
        const auto level = [step](auto coordinate) {
            return static_cast<std::uint8_t>(255 - coordinate * step);
        };
        palette[i + 1] = {level(i / (base * base)), level(i / base % base), level(i % base)};
    }
    return palette;
}

std::vector<float> image_pair(const internal::ImageView& image,
                              const internal::ImageView& exemplar) {
    const auto target = resize_rgb(image);
    const auto prompt = resize_rgb(exemplar);
    std::vector<float> out(kPlane * 6);
    for (std::size_t c = 0; c < 3; ++c) {
        for (std::size_t i = 0; i < kPlane; ++i) {
            out[(2 * c) * kPlane + i] = normalize(prompt[i * 3 + c], c);
            out[(2 * c + 1) * kPlane + i] = normalize(target[i * 3 + c], c);
        }
    }
    return out;
}

std::vector<float>
exemplar_mask(const internal::ImageMaskExemplarToSemanticSegmentationRequest& input,
              const std::vector<Color>& palette) {
    const auto& example = input.exemplar_image;
    const auto rows = exemplar_nearest_indices(example.height, kSide);
    const auto columns = exemplar_nearest_indices(example.width, kSide);
    std::vector<float> out(kPlane * 3);
    for (std::uint32_t y = 0; y < kSide; ++y) {
        const auto sy = rows[y];
        for (std::uint32_t x = 0; x < kSide; ++x) {
            const auto sx = columns[x];
            const auto& color = palette[input.exemplar_labels[sy * example.width + sx]];
            for (std::size_t c = 0; c < 3; ++c)
                out[c * kPlane + y * kSide + x] = normalize(color[c], c);
        }
    }
    return out;
}

std::vector<std::int32_t> decode(const float* predicted, std::uint32_t height, std::uint32_t width,
                                 const std::vector<Color>& palette) {
    if (!std::all_of(predicted, predicted + kPlane * 3,
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("SegGPT returned nonfinite mask values");
    std::vector<std::int32_t> labels(kPlane);
    for (std::size_t i = 0; i < kPlane; ++i) {
        std::array<float, 3> rgb{};
        for (std::size_t c = 0; c < rgb.size(); ++c)
            rgb[c] =
                std::clamp((predicted[c * kPlane + i] * kStd[c] + kMean[c]) * 255.0F, 0.0F, 255.0F);
        float best = std::numeric_limits<float>::infinity();
        for (std::size_t id = 0; id < palette.size(); ++id) {
            float distance = 0.0F;
            for (std::size_t c = 0; c < rgb.size(); ++c) {
                const float delta = rgb[c] - palette[id][c];
                distance += delta * delta;
            }
            if (distance < best) {
                best = distance;
                labels[i] = static_cast<std::int32_t>(id);
            }
        }
    }
    const auto rows = segmentation_nearest_indices(kSide, height);
    const auto columns = segmentation_nearest_indices(kSide, width);
    std::vector<std::int32_t> result(static_cast<std::size_t>(height) * width);
    for (std::uint32_t y = 0; y < height; ++y)
        for (std::uint32_t x = 0; x < width; ++x)
            result[y * width + x] = labels[rows[y] * kSide + columns[x]];
    return result;
}

const std::vector<std::int64_t> kPairShape{1, 3, 2 * kSide, kSide};
const std::vector<std::int64_t> kMaskShape{1, 3, kSide, kSide};

class SegGpt final : public internal::IModel,
                     public internal::IImageMaskExemplarToSemanticSegmentation {
  public:
    explicit SegGpt(std::unique_ptr<ITrtModule> engine) : engine_(std::move(engine)) {
        if (!engine_ || !engine_->ok())
            throw std::runtime_error("SegGPT engine failed to load");
        check_tensor(kImagePair, kPairShape, true);
        check_tensor(kExemplarMask, kMaskShape, true);
        check_tensor(kPredictedMask, kMaskShape, false);
    }

    const char* task() const noexcept override {
        return IImageMaskExemplarToSemanticSegmentation::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageMaskExemplarToSemanticSegmentation>(*this)};
    }

    void validate_request(const internal::ImageMaskExemplarToSemanticSegmentationRequest& request,
                          internal::ConfigView config) const override {
        if (!config.empty())
            throw internal::ConfigError("SegGPT has no runtime configuration");
        validate_image(request.image);
        const auto pixels = validate_image(request.exemplar_image);
        if (request.exemplar_labels.size() != pixels)
            throw std::invalid_argument("SegGPT label map must align with the exemplar image");
    }

    internal::SemanticSegmentationResult
    run(const internal::ImageMaskExemplarToSemanticSegmentationRequest& request,
        internal::ConfigView config) override {
        validate_request(request, config);
        const auto [low, high] =
            std::minmax_element(request.exemplar_labels.begin(), request.exemplar_labels.end());
        if (*low < 0 || *high > kMaxLabel)
            throw std::invalid_argument("SegGPT exemplar label IDs must lie in [0, 255]");
        const auto palette = make_palette(*high);
        auto pair = image_pair(request.image, request.exemplar_image);
        auto mask = exemplar_mask(request, palette);

        Tensor pair_input;
        pair_input.data = pair.data();
        pair_input.shape = kPairShape;
        pair_input.dtype = DType::kFloat32;
        Tensor mask_input;
        mask_input.data = mask.data();
        mask_input.shape = kMaskShape;
        mask_input.dtype = DType::kFloat32;
        const auto outputs =
            engine_->forward({{kImagePair, pair_input}, {kExemplarMask, mask_input}});
        const auto found = outputs.find(kPredictedMask);
        if (found == outputs.end() || !found->second.data || found->second.shape != kMaskShape ||
            found->second.dtype != DType::kFloat32)
            throw std::runtime_error("SegGPT returned an invalid predicted mask tensor");

        internal::SemanticSegmentationResult result;
        result.height = request.image.height;
        result.width = request.image.width;
        result.labels = decode(static_cast<const float*>(found->second.data), result.height,
                               result.width, palette);
        result.class_ids.resize(palette.size());
        std::iota(result.class_ids.begin(), result.class_ids.end(), 0);
        result.background_label = 0;
        return result;
    }

  private:
    void check_tensor(const char* name, const std::vector<std::int64_t>& shape, bool input) {
        if (!(input ? engine_->has_input(name) : engine_->has_output(name)) ||
            engine_->tensor_dtype(name) != DType::kFloat32 || engine_->tensor_shape(name) != shape)
            throw std::runtime_error(std::string("invalid SegGPT engine tensor: ") + name);
    }

    std::unique_ptr<ITrtModule> engine_;
};

} // namespace
} // namespace trtmc::seggpt

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("seggpt does not support --kv-cache-size");
    const auto* section = context.reader.find_section("engine.plan");
    if (!section || !section->length)
        throw std::invalid_argument("SegGPT bundle has no engine plan");
    const auto bytes = context.reader.read_section("engine.plan");
    return new trtmc::seggpt::SegGpt(context.backend.create_module(bytes.data(), bytes.size(), {}));
}
