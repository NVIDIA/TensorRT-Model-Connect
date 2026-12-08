/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "matching.h"
#include "preprocess.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>

namespace trtmc::lightglue {
namespace {
constexpr int kWidthCells = kWidth / 8;
constexpr int kHeightCells = kHeight / 8;
constexpr int kDescriptor = 256;
constexpr int kLayers = 9;
constexpr int kOptPoints = 512;
constexpr int kMaxPoints = 2048;
constexpr std::array<const char*, 2> kSides{"first_", "second_"};
using Shape = std::vector<std::int64_t>;
using Module = std::unique_ptr<ITrtModule>;
using internal::ImageView;
using internal::KeypointMatchesResult;
using internal::PixelPoint;

struct Options {
    float detector_threshold;
    float depth_confidence;
    float width_confidence;
    float filter_threshold;
};

struct Points {
    std::vector<PixelPoint> pixels;
    std::vector<std::size_t> indices;
    std::vector<float> coordinates;
    std::vector<float> descriptors;
};

std::span<const float> output(const TensorMap& outputs, const std::string& name,
                              const Shape& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || found->second.shape != shape ||
        found->second.dtype != DType::kFloat32 || !found->second.data)
        throw std::runtime_error("Invalid LightGlue engine output: " + name);
    return {static_cast<const float*>(found->second.data), found->second.numel()};
}

std::vector<PixelPoint> candidates(std::span<const float> scores, float threshold) {
    std::vector<PixelPoint> points;
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const auto score = scores[y * kWidth + x];
            if (!std::isfinite(score) || score < 0 || score > 1)
                throw std::runtime_error("Invalid SuperPoint score");
            if (x < 4 || x >= kWidth - 4 || y < 4 || y >= kHeight - 4 || score <= threshold)
                continue;
            if (points.size() == kMaxPoints)
                throw std::invalid_argument(
                    "SuperPoint found more than 2048 candidates in one image");
            points.push_back({static_cast<float>(x), static_cast<float>(y)});
        }
    }
    return points;
}

void sample_descriptor(std::span<const float> grid, PixelPoint point, std::span<float> result) {
    // SuperPoint samples a normalized descriptor grid with align_corners and zero padding.
    const float x = (point.x - 3.5F) * (kWidthCells - 1) / (kWidth - 4.5F);
    const float y = (point.y - 3.5F) * (kHeightCells - 1) / (kHeight - 4.5F);
    const auto x0 = static_cast<int>(std::floor(x));
    const auto y0 = static_cast<int>(std::floor(y));
    for (int dy = 0; dy < 2 && y0 + dy < kHeightCells; ++dy) {
        for (int dx = 0; dx < 2 && x0 + dx < kWidthCells; ++dx) {
            const float weight = (1.0F - std::abs(x0 + dx - x)) * (1.0F - std::abs(y0 + dy - y));
            const auto base = ((y0 + dy) * kWidthCells + x0 + dx) * kDescriptor;
            for (int channel = 0; channel < kDescriptor; ++channel)
                result[channel] += weight * grid[base + channel];
        }
    }
    normalize(result);
}

Points detect(ITrtModule& detector, const ImageView& image, float threshold) {
    auto input = grayscale(image);
    const auto data = detector.forward({{"image", {input.data(), {1, 1, kHeight, kWidth}}}});
    Points result;
    result.pixels = candidates(output(data, "scores", {kHeight, kWidth}), threshold);
    if (result.pixels.empty())
        return result;
    const auto raw = output(data, "descriptors", {1, kHeightCells, kWidthCells, kDescriptor});
    std::vector<float> grid(raw.begin(), raw.end());
    for (std::size_t start = 0; start < grid.size(); start += kDescriptor)
        normalize(std::span(grid).subspan(start, kDescriptor));

    result.descriptors.resize(result.pixels.size() * kDescriptor);
    for (std::size_t index = 0; index < result.pixels.size(); ++index) {
        const auto& point = result.pixels[index];
        result.indices.push_back(index);
        const float scale = std::max(kWidth, kHeight) / 2.0F;
        result.coordinates.push_back((point.x - kWidth / 2.0F) / scale);
        result.coordinates.push_back((point.y - kHeight / 2.0F) / scale);
        sample_descriptor(grid, point,
                          std::span(result.descriptors).subspan(index * kDescriptor, kDescriptor));
    }
    return result;
}

TensorMap layer_input(std::array<Points, 2>& points) {
    TensorMap inputs;
    for (std::size_t index = 0; index < points.size(); ++index) {
        auto& side = points[index];
        const auto count = static_cast<std::int64_t>(side.indices.size());
        const std::string prefix = kSides[index];
        inputs.emplace(prefix + "descriptors",
                       Tensor{side.descriptors.data(), {count, kDescriptor}});
        inputs.emplace(prefix + "coordinates", Tensor{side.coordinates.data(), {count, 2}});
    }
    return inputs;
}

struct LayerOutput {
    std::span<const float> updated, projected, matchability, confidence;
};

void check_probabilities(std::span<const float> values) {
    for (const auto value : values) {
        if (!std::isfinite(value) || value < 0 || value > 1)
            throw std::runtime_error("Invalid LightGlue token probability");
    }
}

LayerOutput layer_output(const TensorMap& outputs, std::size_t side, std::size_t count, int layer) {
    const std::string prefix = kSides[side];
    const auto width = static_cast<std::int64_t>(count);
    LayerOutput view{output(outputs, prefix + "updated", {width, kDescriptor}),
                     output(outputs, prefix + "projected", {width, kDescriptor}),
                     output(outputs, prefix + "matchability", {width, 1}),
                     {}};
    check_probabilities(view.matchability);
    if (layer < kLayers - 1) {
        view.confidence = output(outputs, prefix + "confidence", {width, 1});
        check_probabilities(view.confidence);
    }
    return view;
}

void prune(Points& points, const LayerOutput& layer, float confidence, float width_confidence) {
    std::size_t kept = 0;
    for (std::size_t index = 0; index < points.indices.size(); ++index) {
        if (layer.matchability[index] <= 1.0F - width_confidence &&
            layer.confidence[index] > confidence)
            continue;
        points.indices[kept] = points.indices[index];
        points.coordinates[kept * 2] = points.coordinates[index * 2];
        points.coordinates[kept * 2 + 1] = points.coordinates[index * 2 + 1];
        std::copy_n(layer.updated.begin() + index * kDescriptor, kDescriptor,
                    points.descriptors.begin() + kept * kDescriptor);
        ++kept;
    }
    points.indices.resize(kept);
    points.coordinates.resize(kept * 2);
    points.descriptors.resize(kept * kDescriptor);
}

PixelPoint original_pixel(PixelPoint point, const ImageView& source) {
    return {point.x / kWidth * source.width, point.y / kHeight * source.height};
}

std::vector<internal::KeypointMatch>
assign_matches(ITrtModule& assignment, const std::array<LayerOutput, 2>& outputs,
               const std::array<Points, 2>& points,
               const internal::ImagesToKeypointMatchesRequest& image, float threshold) {
    TensorMap inputs;
    for (std::size_t side = 0; side < points.size(); ++side) {
        const auto count = static_cast<std::int64_t>(points[side].indices.size());
        const std::string prefix = kSides[side];
        inputs.emplace(
            prefix + "projected",
            Tensor{const_cast<float*>(outputs[side].projected.data()), {count, kDescriptor}});
        inputs.emplace(prefix + "matchability",
                       Tensor{const_cast<float*>(outputs[side].matchability.data()), {count, 1}});
    }
    const auto rows = points[0].indices.size();
    const auto columns = points[1].indices.size();
    const auto data = assignment.forward(inputs);
    const auto scores =
        output(data, "match_scores",
               {static_cast<std::int64_t>(rows), static_cast<std::int64_t>(columns)});
    std::vector<internal::KeypointMatch> result;
    for (const auto& match : mutual_matches(scores, rows, columns, threshold)) {
        const auto first = points[0].indices[match.row];
        const auto second = points[1].indices[match.column];
        result.push_back({original_pixel(points[0].pixels[first], image.first),
                          original_pixel(points[1].pixels[second], image.second), first, second,
                          match.score});
    }
    return result;
}

class Pipeline final : public internal::IModel, public internal::IImagesToKeypointMatches {
  public:
    Pipeline(Module detector, std::array<Module, kLayers> layers, Module assignment,
             Options options)
        : detector_(std::move(detector)), layers_(std::move(layers)),
          assignment_(std::move(assignment)), options_(options) {}

    const char* task() const noexcept override { return kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImagesToKeypointMatches>(*this)};
    }
    KeypointMatchesResult run(const internal::ImagesToKeypointMatchesRequest& request,
                              internal::ConfigView config) override {
        internal::validate_config({}, config);
        const std::scoped_lock lock(mutex_);
        std::array<Points, 2> points{
            detect(*detector_, request.first, options_.detector_threshold),
            detect(*detector_, request.second, options_.detector_threshold)};
        KeypointMatchesResult result{{}, points[0].indices.size(), points[1].indices.size()};
        const auto total = result.first_keypoint_count + result.second_keypoint_count;
        for (int layer = 0; layer < kLayers; ++layer) {
            if (points[0].indices.empty() || points[1].indices.empty())
                break;
            const auto values = layers_[layer]->forward(layer_input(points));
            const std::array outputs{layer_output(values, 0, points[0].indices.size(), layer),
                                     layer_output(values, 1, points[1].indices.size(), layer)};
            const auto confidence = 0.8F + 0.1F * std::exp(-4.0F * layer / kLayers);
            std::size_t uncertain = 0;
            for (const auto& side : outputs)
                uncertain +=
                    std::count_if(side.confidence.begin(), side.confidence.end(),
                                  [confidence](float value) { return value < confidence; });
            if (layer == kLayers - 1 ||
                1.0F - static_cast<float>(uncertain) / total > options_.depth_confidence) {
                result.matches = assign_matches(*assignment_, outputs, points, request,
                                                options_.filter_threshold);
                break;
            }
            for (std::size_t side = 0; side < points.size(); ++side)
                prune(points[side], outputs[side], confidence, options_.width_confidence);
        }
        return result;
    }

  private:
    Module detector_;
    std::array<Module, kLayers> layers_;
    Module assignment_;
    Options options_;
    std::mutex mutex_;
};

std::vector<char> section(const BundleReader& reader, const std::string& name) {
    const auto* entry = reader.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error("Missing LightGlue bundle section: " + name);
    return reader.read_section(name);
}

using Tensors = std::unordered_map<std::string, Shape>;

void validate_tensors(const std::vector<TensorInfo>& metadata, Tensors expected, int point_count) {
    if (metadata.size() != expected.size())
        throw std::runtime_error("Unexpected number of LightGlue engine tensors");
    for (auto& [name, shape] : expected)
        std::replace(shape.begin(), shape.end(), std::int64_t{-1}, std::int64_t{point_count});
    for (const auto& info : metadata) {
        const auto want = expected.find(info.name);
        if (want == expected.end() || info.dtype != DType::kFloat32 || info.shape != want->second)
            throw std::runtime_error("Unexpected LightGlue engine tensor: " + info.name);
        expected.erase(want);
    }
}

Module load_module(const FamilyContext& context, const std::string& name, const Tensors& inputs,
                   const Tensors& outputs, bool dynamic) {
    const auto plan = section(context.reader, name);
    auto engine = context.backend.create_module(plan.data(), plan.size(), {});
    if (!engine || !engine->ok())
        throw std::runtime_error("Could not load LightGlue engine: " + name);
    // The backend exposes initialized input shapes and allocated output shapes.
    validate_tensors(engine->input_info(), inputs, kOptPoints);
    validate_tensors(engine->output_info(), outputs, kMaxPoints);
    if (dynamic) {
        if (engine->optimization_profile_count() != 1)
            throw std::runtime_error("Unexpected LightGlue profile count");
        for (const auto& [tensor, shape] : inputs) {
            if (engine->input_profile_shape(tensor, 0, ProfileShapeSelector::kMin) !=
                    Shape{1, shape[1]} ||
                engine->input_profile_shape(tensor, 0, ProfileShapeSelector::kOpt) !=
                    Shape{kOptPoints, shape[1]} ||
                engine->input_profile_shape(tensor, 0, ProfileShapeSelector::kMax) !=
                    Shape{kMaxPoints, shape[1]})
                throw std::runtime_error("Invalid LightGlue input profile: " + tensor);
        }
    }
    return engine;
}

float probability(const nlohmann::json& config, const char* key) {
    const auto& value = config.at(key);
    if (!value.is_number())
        throw std::runtime_error("Invalid LightGlue runtime configuration");
    const float number = value.get<float>();
    if (!std::isfinite(number) || number <= 0 || number >= 1)
        throw std::runtime_error("Invalid LightGlue runtime probability");
    return number;
}

ITask* load(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("lightglue does not support --kv-cache-size");
    if (context.reader.info().task != internal::IImagesToKeypointMatches::kTask)
        throw std::invalid_argument("LightGlue requires the keypoint matching Task");
    const auto raw = section(context.reader, "runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    const auto& height = config.at("height");
    const auto& width = config.at("width");
    if (!height.is_number_integer() || !width.is_number_integer() || height != kHeight ||
        width != kWidth)
        throw std::runtime_error("Invalid LightGlue processor profile");
    const Options options{
        probability(config, "keypoint_threshold"), probability(config, "depth_confidence"),
        probability(config, "width_confidence"), probability(config, "filter_threshold")};
    auto detector = load_module(context, "detector.plan", {{"image", {1, 1, kHeight, kWidth}}},
                                {{"scores", {kHeight, kWidth}},
                                 {"descriptors", {1, kHeightCells, kWidthCells, kDescriptor}}},
                                false);
    Tensors layer_inputs, layer_outputs, assignment_inputs;
    for (const std::string prefix : kSides) {
        layer_inputs.emplace(prefix + "descriptors", Shape{-1, kDescriptor});
        layer_inputs.emplace(prefix + "coordinates", Shape{-1, 2});
        layer_outputs.emplace(prefix + "updated", Shape{-1, kDescriptor});
        for (const auto& [suffix, shape] :
             Tensors{{"projected", {-1, kDescriptor}}, {"matchability", {-1, 1}}}) {
            layer_outputs.emplace(prefix + suffix, shape);
            assignment_inputs.emplace(prefix + suffix, shape);
        }
    }
    auto assignment = load_module(context, "assignment.plan", assignment_inputs,
                                  {{"match_scores", {-1, -1}}}, true);
    std::array<Module, kLayers> layers;
    layer_outputs.emplace("first_confidence", Shape{-1, 1});
    layer_outputs.emplace("second_confidence", Shape{-1, 1});
    for (int index = 0; index < kLayers; ++index) {
        if (index == kLayers - 1) {
            layer_outputs.erase("first_confidence");
            layer_outputs.erase("second_confidence");
        }
        layers[index] = load_module(context, "matching_" + std::to_string(index) + ".plan",
                                    layer_inputs, layer_outputs, true);
    }
    return new Pipeline(std::move(detector), std::move(layers), std::move(assignment), options);
}
} // namespace
} // namespace trtmc::lightglue

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::lightglue::load(context);
}
