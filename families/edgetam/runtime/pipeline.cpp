/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/edgetam/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <utility>

namespace trtmc::edgetam {
namespace {

constexpr const char* kPixelValues = "pixel_values";
constexpr const char* kEmb0 = "image_embeddings_0";
constexpr const char* kEmb1 = "image_embeddings_1";
constexpr const char* kEmb2 = "image_embeddings_2";
constexpr const char* kPointCoords = "point_coords";
constexpr const char* kPointLabels = "point_labels";
constexpr const char* kPredMasks = "pred_masks";
constexpr const char* kIouScores = "iou_scores";
constexpr const char* kObjLogits = "object_score_logits";

constexpr std::uint32_t kMaxImageDimension = 16384;
constexpr std::uint64_t kMaxImagePixels = 64ULL * 1024 * 1024;
constexpr std::int32_t kExpectedImageSize = 1024;
constexpr std::int32_t kExpectedLowResSize = 256;
constexpr std::int32_t kExpectedNumMasks = 3;
constexpr std::int32_t kExpectedPadValue = -10;

using Json = nlohmann::json;

[[noreturn]] void invalid_metadata(const std::string& message) {
    throw std::runtime_error("EdgeTAM runtime.json " + message);
}

Json parse_unique_keys(const std::vector<char>& data) {
    std::vector<std::set<std::string>> keys;
    try {
        return Json::parse(data.begin(), data.end(),
                           [&keys](int, Json::parse_event_t event, Json& parsed) {
                               if (event == Json::parse_event_t::object_start) {
                                   keys.emplace_back();
                               } else if (event == Json::parse_event_t::object_end) {
                                   keys.pop_back();
                               } else if (event == Json::parse_event_t::key &&
                                          !keys.back().insert(parsed.get<std::string>()).second) {
                                   invalid_metadata("repeats the key " + parsed.get<std::string>());
                               }
                               return true;
                           });
    } catch (const Json::exception& error) {
        invalid_metadata(std::string("is not valid JSON: ") + error.what());
    }
}

const Json& field(const Json& json, const char* name) {
    const auto found = json.find(name);
    if (found == json.end())
        invalid_metadata(std::string("is missing ") + name);
    return *found;
}

std::int32_t positive_int32(const Json& json, const char* name) {
    const auto& value = field(json, name);
    if (value.is_number_unsigned()) {
        const auto number = value.get<std::uint64_t>();
        if (number > 0 &&
            number <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
            return static_cast<std::int32_t>(number);
    }
    invalid_metadata(std::string(name) + " must be a positive integer within int32");
}

std::int32_t signed_int32(const Json& json, const char* name) {
    const auto& value = field(json, name);
    if (value.is_number_unsigned()) {
        const auto number = value.get<std::uint64_t>();
        if (number <= static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
            return static_cast<std::int32_t>(number);
        invalid_metadata(std::string(name) + " must be an integer within int32");
    }
    if (value.is_number_integer()) {
        const auto number = value.get<std::int64_t>();
        if (number >= std::numeric_limits<std::int32_t>::min() &&
            number <= std::numeric_limits<std::int32_t>::max())
            return static_cast<std::int32_t>(number);
    }
    invalid_metadata(std::string(name) + " must be an integer within int32");
}

double finite_number(const Json& value, const char* name) {
    if (!value.is_number())
        invalid_metadata(std::string(name) + " must be a number");
    const auto number = value.get<double>();
    if (!std::isfinite(number))
        invalid_metadata(std::string(name) + " must be finite");
    return number;
}

std::array<float, 3> float_channels(const Json& json, const char* name) {
    const auto& values = field(json, name);
    if (!values.is_array() || values.size() != 3)
        invalid_metadata(std::string(name) + " must hold three numbers");
    std::array<float, 3> result{};
    for (std::size_t index = 0; index < result.size(); ++index) {
        const auto number = finite_number(values[index], name);
        if (std::fabs(number) > static_cast<double>(std::numeric_limits<float>::max()))
            invalid_metadata(std::string(name) + " must fit float");
        result[index] = static_cast<float>(number);
    }
    return result;
}

bool has_static_tensor(const ITrtModule& engine, const char* name, DType dtype,
                       const std::vector<std::int64_t>& shape) {
    return engine.tensor_dtype(name) == dtype && engine.tensor_shape(name) == shape;
}

std::vector<float> prepare_pixel_values(const internal::ImageView& image,
                                        const PreprocessConfig& config) {
    if (image.data == nullptr || image.channels != 3 || image.height == 0 || image.width == 0 ||
        image.height > kMaxImageDimension || image.width > kMaxImageDimension ||
        static_cast<std::uint64_t>(image.height) * static_cast<std::uint64_t>(image.width) >
            kMaxImagePixels) {
        throw std::invalid_argument("EdgeTAM requires a nonempty contiguous RGB image within 16384 "
                                    "per side and 64M pixels");
    }
    const auto count =
        static_cast<std::size_t>(image.height) * static_cast<std::size_t>(image.width) * 3;
    const auto height = static_cast<std::int32_t>(image.height);
    const auto width = static_cast<std::int32_t>(image.width);

    if (image.format == internal::ImageFormat::UInt8) {
        if (image.byte_size != count)
            throw std::invalid_argument("EdgeTAM 8-bit RGB input has the wrong byte size");
        return preprocess_uint8(static_cast<const std::uint8_t*>(image.data), height, width,
                                config);
    }
    if (image.format == internal::ImageFormat::Float32) {
        if (image.byte_size != count * sizeof(float))
            throw std::invalid_argument("EdgeTAM float32 RGB input has the wrong byte size");
        const auto* values = static_cast<const float*>(image.data);
        std::vector<std::uint8_t> bytes(count);
        for (std::size_t i = 0; i < count; ++i) {
            if (!std::isfinite(values[i]) || values[i] < 0.0F || values[i] > 1.0F)
                throw std::invalid_argument("EdgeTAM float32 RGB values must lie in [0, 1]");
            bytes[i] = static_cast<std::uint8_t>(std::lround(values[i] * 255.0F));
        }
        return preprocess_uint8(bytes.data(), height, width, config);
    }
    throw std::invalid_argument("EdgeTAM requires 8-bit or float32 RGB input");
}

void validate_coordinate(float value, float upper, const char* what) {
    if (!std::isfinite(value) || value < 0.0F || value > upper)
        throw std::invalid_argument(std::string("EdgeTAM ") + what +
                                    " must be finite and within image bounds");
}

} // namespace

RuntimeMetadata parse_runtime_json(const std::vector<char>& data) {
    const auto json = parse_unique_keys(data);
    if (!json.is_object())
        invalid_metadata("must be a JSON object");

    RuntimeMetadata metadata;
    metadata.preprocess.image_size = positive_int32(json, "image_size");
    if (metadata.preprocess.image_size != kExpectedImageSize)
        invalid_metadata("image_size must be 1024");
    metadata.low_res_mask_size = positive_int32(json, "low_res_mask_size");
    if (metadata.low_res_mask_size != kExpectedLowResSize)
        invalid_metadata("low_res_mask_size must be 256");
    metadata.num_multimask_outputs = positive_int32(json, "num_multimask_outputs");
    if (metadata.num_multimask_outputs != kExpectedNumMasks)
        invalid_metadata("num_multimask_outputs must be 3");
    metadata.max_prompt_points = positive_int32(json, "max_prompt_points");
    if (metadata.max_prompt_points < 3 || metadata.max_prompt_points > 4096)
        invalid_metadata("max_prompt_points must be in [3, 4096]");
    metadata.point_pad_value = signed_int32(json, "point_pad_value");
    if (metadata.point_pad_value != kExpectedPadValue)
        invalid_metadata("point_pad_value must be -10");
    metadata.preprocess.rescale_factor =
        finite_number(field(json, "rescale_factor"), "rescale_factor");
    metadata.preprocess.mean = float_channels(json, "image_mean");
    metadata.preprocess.std = float_channels(json, "image_std");
    if (!normalization_is_finite(metadata.preprocess))
        invalid_metadata("normalization parameters must produce finite float32 values");
    return metadata;
}

EdgeTamPipeline::EdgeTamPipeline(std::unique_ptr<ITrtModule> vision_encoder,
                                 std::unique_ptr<ITrtModule> mask_decoder, RuntimeMetadata metadata,
                                 std::string primary_task)
    : vision_encoder_(std::move(vision_encoder)), mask_decoder_(std::move(mask_decoder)),
      metadata_(metadata), primary_task_(std::move(primary_task)) {
    if (primary_task_ != internal::IImagePointsToMasks::kTask &&
        primary_task_ != internal::IImageBoxToMasks::kTask)
        throw std::runtime_error("EdgeTAM unsupported bundle primary task: " + primary_task_);
    if (!vision_encoder_ || !vision_encoder_->ok())
        throw std::runtime_error("EdgeTAM vision encoder engine failed to load");
    if (!mask_decoder_ || !mask_decoder_->ok())
        throw std::runtime_error("EdgeTAM mask decoder engine failed to load");

    if (metadata_.preprocess.image_size != kExpectedImageSize ||
        metadata_.low_res_mask_size != kExpectedLowResSize ||
        metadata_.num_multimask_outputs != kExpectedNumMasks || metadata_.max_prompt_points < 3 ||
        metadata_.max_prompt_points > 4096 || metadata_.point_pad_value != kExpectedPadValue ||
        !normalization_is_finite(metadata_.preprocess))
        throw std::runtime_error("EdgeTAM runtime.json does not match its runtime contract");

    // Validate vision encoder I/O contract.
    if (!vision_encoder_->has_input(kPixelValues) || !vision_encoder_->has_output(kEmb0) ||
        !vision_encoder_->has_output(kEmb1) || !vision_encoder_->has_output(kEmb2) ||
        !has_static_tensor(*vision_encoder_, kPixelValues, DType::kFloat32,
                           {1, 3, kExpectedImageSize, kExpectedImageSize}) ||
        !has_static_tensor(*vision_encoder_, kEmb0, DType::kFloat32, {1, 32, 256, 256}) ||
        !has_static_tensor(*vision_encoder_, kEmb1, DType::kFloat32, {1, 64, 128, 128}) ||
        !has_static_tensor(*vision_encoder_, kEmb2, DType::kFloat32, {1, 256, 64, 64})) {
        throw std::runtime_error("EdgeTAM vision encoder I/O contract mismatch");
    }

    // Validate mask decoder I/O contract and dynamic point profile bounds.
    if (!mask_decoder_->has_input(kEmb0) || !mask_decoder_->has_input(kEmb1) ||
        !mask_decoder_->has_input(kEmb2) || !mask_decoder_->has_input(kPointCoords) ||
        !mask_decoder_->has_input(kPointLabels) || !mask_decoder_->has_output(kPredMasks) ||
        !mask_decoder_->has_output(kIouScores) || !mask_decoder_->has_output(kObjLogits) ||
        !has_static_tensor(*mask_decoder_, kEmb0, DType::kFloat32, {1, 32, 256, 256}) ||
        !has_static_tensor(*mask_decoder_, kEmb1, DType::kFloat32, {1, 64, 128, 128}) ||
        !has_static_tensor(*mask_decoder_, kEmb2, DType::kFloat32, {1, 256, 64, 64}) ||
        mask_decoder_->tensor_dtype(kPointCoords) != DType::kFloat32 ||
        mask_decoder_->tensor_dtype(kPointLabels) != DType::kInt32 ||
        !has_static_tensor(*mask_decoder_, kPredMasks, DType::kFloat32,
                           {1, kExpectedNumMasks, kExpectedLowResSize, kExpectedLowResSize}) ||
        !has_static_tensor(*mask_decoder_, kIouScores, DType::kFloat32, {1, kExpectedNumMasks}) ||
        !has_static_tensor(*mask_decoder_, kObjLogits, DType::kFloat32, {1, 1})) {
        throw std::runtime_error("EdgeTAM mask decoder I/O contract mismatch");
    }

    if (mask_decoder_->optimization_profile_count() < 1)
        throw std::runtime_error("EdgeTAM mask decoder requires an optimization profile");
    const auto coords_min =
        mask_decoder_->input_profile_shape(kPointCoords, 0, ProfileShapeSelector::kMin);
    const auto coords_max =
        mask_decoder_->input_profile_shape(kPointCoords, 0, ProfileShapeSelector::kMax);
    const auto labels_min =
        mask_decoder_->input_profile_shape(kPointLabels, 0, ProfileShapeSelector::kMin);
    const auto labels_max =
        mask_decoder_->input_profile_shape(kPointLabels, 0, ProfileShapeSelector::kMax);
    const std::vector<std::int64_t> expected_coords_min{1, 1, 2};
    const std::vector<std::int64_t> expected_coords_max{1, metadata_.max_prompt_points, 2};
    const std::vector<std::int64_t> expected_labels_min{1, 1};
    const std::vector<std::int64_t> expected_labels_max{1, metadata_.max_prompt_points};
    if (coords_min != expected_coords_min || coords_max != expected_coords_max ||
        labels_min != expected_labels_min || labels_max != expected_labels_max) {
        throw std::runtime_error("EdgeTAM mask decoder profile bounds do not match runtime.json");
    }
}

internal::MasksResult EdgeTamPipeline::run(const internal::ImagePointsToMasksRequest& request,
                                           internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("EdgeTAM has no runtime configuration");
    if (request.points.empty())
        throw std::invalid_argument("EdgeTAM image_points_to_masks requires at least one point");
    if (request.points.size() + 1 > static_cast<std::size_t>(metadata_.max_prompt_points)) {
        throw std::invalid_argument("EdgeTAM point count exceeds max_prompt_points - 1 (" +
                                    std::to_string(metadata_.max_prompt_points - 1) + ")");
    }
    if (request.image.width == 0 || request.image.height == 0)
        throw std::invalid_argument("EdgeTAM image dimensions must be positive");

    const float width_f = static_cast<float>(request.image.width);
    const float height_f = static_cast<float>(request.image.height);
    const double scale_x = static_cast<double>(metadata_.preprocess.image_size) /
                           static_cast<double>(request.image.width);
    const double scale_y = static_cast<double>(metadata_.preprocess.image_size) /
                           static_cast<double>(request.image.height);

    // Append one trailing not-a-point token (label -1) to match EdgeTAM's points-only prompt path.
    const std::size_t token_count = request.points.size() + 1;
    std::vector<float> coords(token_count * 2, 0.0F);
    std::vector<std::int32_t> labels(token_count, -1);
    for (std::size_t i = 0; i < request.points.size(); ++i) {
        const auto& pt = request.points[i];
        validate_coordinate(pt.point.x, width_f, "point x");
        validate_coordinate(pt.point.y, height_f, "point y");
        coords[i * 2 + 0] = static_cast<float>(static_cast<double>(pt.point.x) * scale_x);
        coords[i * 2 + 1] = static_cast<float>(static_cast<double>(pt.point.y) * scale_y);
        labels[i] = pt.foreground ? 1 : 0;
    }
    return run_prompts(request.image, coords, labels);
}

internal::MasksResult EdgeTamPipeline::run(const internal::ImageBoxToMasksRequest& request,
                                           internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("EdgeTAM has no runtime configuration");
    if (request.image.width == 0 || request.image.height == 0)
        throw std::invalid_argument("EdgeTAM image dimensions must be positive");

    const float width_f = static_cast<float>(request.image.width);
    const float height_f = static_cast<float>(request.image.height);
    validate_coordinate(request.box.x_min, width_f, "box x_min");
    validate_coordinate(request.box.y_min, height_f, "box y_min");
    validate_coordinate(request.box.x_max, width_f, "box x_max");
    validate_coordinate(request.box.y_max, height_f, "box y_max");
    if (request.box.x_min > request.box.x_max || request.box.y_min > request.box.y_max)
        throw std::invalid_argument("EdgeTAM box must satisfy x_min <= x_max and y_min <= y_max");

    const double scale_x = static_cast<double>(metadata_.preprocess.image_size) /
                           static_cast<double>(request.image.width);
    const double scale_y = static_cast<double>(metadata_.preprocess.image_size) /
                           static_cast<double>(request.image.height);

    // In onnx-community/EdgeTAM-ONNX, /Concat_15 appends one not_a_point_embed token (label -1)
    // after the two box corner embeddings (labels 2 and 3), matching 0-point 1-box ONNX outputs.
    std::vector<float> coords = {
        static_cast<float>(static_cast<double>(request.box.x_min) * scale_x),
        static_cast<float>(static_cast<double>(request.box.y_min) * scale_y),
        static_cast<float>(static_cast<double>(request.box.x_max) * scale_x),
        static_cast<float>(static_cast<double>(request.box.y_max) * scale_y),
        0.0F,
        0.0F,
    };
    std::vector<std::int32_t> labels = {2, 3, -1};
    return run_prompts(request.image, coords, labels);
}

internal::MasksResult EdgeTamPipeline::run_prompts(const internal::ImageView& image,
                                                   const std::vector<float>& point_coords,
                                                   const std::vector<std::int32_t>& point_labels) {
    auto pixels = prepare_pixel_values(image, metadata_.preprocess);

    Tensor pv_tensor;
    pv_tensor.data = pixels.data();
    pv_tensor.shape = {1, 3, metadata_.preprocess.image_size, metadata_.preprocess.image_size};
    pv_tensor.dtype = DType::kFloat32;

    const auto ve_outputs = vision_encoder_->forward({{kPixelValues, pv_tensor}});
    const auto require_output = [](const TensorMap& map, const char* name,
                                   const std::vector<std::int64_t>& shape) -> const Tensor& {
        const auto found = map.find(name);
        if (found == map.end() || found->second.data == nullptr ||
            found->second.dtype != DType::kFloat32 || found->second.shape != shape) {
            throw std::runtime_error(std::string("EdgeTAM engine returned invalid output ") + name);
        }
        return found->second;
    };

    const auto& emb0 = require_output(ve_outputs, kEmb0, {1, 32, 256, 256});
    const auto& emb1 = require_output(ve_outputs, kEmb1, {1, 64, 128, 128});
    const auto& emb2 = require_output(ve_outputs, kEmb2, {1, 256, 64, 64});

    const auto num_tokens = static_cast<std::int64_t>(point_labels.size());
    Tensor coords_tensor;
    coords_tensor.data = const_cast<float*>(point_coords.data());
    coords_tensor.shape = {1, num_tokens, 2};
    coords_tensor.dtype = DType::kFloat32;

    Tensor labels_tensor;
    labels_tensor.data = const_cast<std::int32_t*>(point_labels.data());
    labels_tensor.shape = {1, num_tokens};
    labels_tensor.dtype = DType::kInt32;

    const auto dec_outputs = mask_decoder_->forward({
        {kEmb0, emb0},
        {kEmb1, emb1},
        {kEmb2, emb2},
        {kPointCoords, coords_tensor},
        {kPointLabels, labels_tensor},
    });

    const auto& pred_masks =
        require_output(dec_outputs, kPredMasks,
                       {1, metadata_.num_multimask_outputs, metadata_.low_res_mask_size,
                        metadata_.low_res_mask_size});
    const auto& iou_scores =
        require_output(dec_outputs, kIouScores, {1, metadata_.num_multimask_outputs});
    const auto& obj_logits = require_output(dec_outputs, kObjLogits, {1, 1});

    const auto* iou_ptr = static_cast<const float*>(iou_scores.data);
    const auto* obj_ptr = static_cast<const float*>(obj_logits.data);
    if (!std::isfinite(obj_ptr[0]))
        throw std::runtime_error("EdgeTAM object_score_logits is not finite");
    std::vector<float> predicted_iou(static_cast<std::size_t>(metadata_.num_multimask_outputs));
    for (std::size_t i = 0; i < predicted_iou.size(); ++i) {
        if (!std::isfinite(iou_ptr[i]))
            throw std::runtime_error("EdgeTAM predicted IoU contains non-finite values");
        predicted_iou[i] = iou_ptr[i];
    }

    const auto low_res_count = static_cast<std::size_t>(metadata_.num_multimask_outputs) *
                               static_cast<std::size_t>(metadata_.low_res_mask_size) *
                               static_cast<std::size_t>(metadata_.low_res_mask_size);
    const auto* low_res_ptr = static_cast<const float*>(pred_masks.data);

    internal::MasksResult result;
    result.masks = upsample_masks_bilinear(
        low_res_ptr, metadata_.num_multimask_outputs,
        {metadata_.low_res_mask_size, metadata_.low_res_mask_size},
        {static_cast<std::int32_t>(image.height), static_cast<std::int32_t>(image.width)});
    result.count = static_cast<std::uint64_t>(metadata_.num_multimask_outputs);
    result.height = image.height;
    result.width = image.width;
    result.kind = internal::MaskKind::Logits;
    result.predicted_iou = std::move(predicted_iou);
    result.low_res_logits.assign(low_res_ptr, low_res_ptr + low_res_count);
    result.low_res_height = static_cast<std::uint32_t>(metadata_.low_res_mask_size);
    result.low_res_width = static_cast<std::uint32_t>(metadata_.low_res_mask_size);
    return result;
}

} // namespace trtmc::edgetam
