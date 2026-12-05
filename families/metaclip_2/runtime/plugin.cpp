/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/metaclip_2/runtime/image_preprocess_seam.h"
#include "families/metaclip_2/runtime/relevance.h"
#include "families/metaclip_2/runtime/strict_json.h"
#include "families/metaclip_2/runtime/tokenizer.h"
#include "trtmc/internal/features.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <utility>

namespace trtmc::metaclip_2 {
namespace {

using Json = nlohmann::json;
constexpr auto kTask = internal::ITextImageToRelevance::kTask;
constexpr std::int32_t kVocabulary = 901629;
constexpr std::int32_t kPad = 1;
constexpr std::int32_t kEos = 2;

std::vector<char> section(const BundleReader& bundle, const char* name) {
    const auto* entry = bundle.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error(std::string("MetaCLIP 2 requires bundle section ") + name);
    return bundle.read_section(name);
}

int dimension(const Json& value, const char* name, unsigned low, unsigned high) {
    if (!value.is_number_unsigned())
        throw std::runtime_error(std::string("MetaCLIP 2 requires an integer ") + name);
    const auto number = value.get<std::uint64_t>();
    if (number < low || number > high)
        throw std::runtime_error(std::string("MetaCLIP 2 has an invalid ") + name);
    return static_cast<int>(number);
}

float finite_float(const Json& value, const char* name) {
    if (!value.is_number())
        throw std::runtime_error(std::string("MetaCLIP 2 requires a number for ") + name);
    const auto number = value.get<double>();
    if (!std::isfinite(number) || std::abs(number) > std::numeric_limits<float>::max())
        throw std::runtime_error(std::string("MetaCLIP 2 has an invalid ") + name);
    return static_cast<float>(number);
}

std::vector<float> triple(const Json& array, const char* name) {
    if (!array.is_array() || array.size() != 3)
        throw std::runtime_error(std::string("MetaCLIP 2 requires three channels for ") + name);
    return {finite_float(array[0], name), finite_float(array[1], name),
            finite_float(array[2], name)};
}

struct Settings {
    ImagePreprocessConfig image;
    int length;
    int width;
    float scale;
};

Settings load_config(const BundleReader& bundle) {
    const auto bytes = section(bundle, "runtime.json");
    const auto json = parse_json(bytes.begin(), bytes.end());
    const auto size = dimension(json.at("image_size"), "image_size", 16, 512);
    auto mean = triple(json.at("image_mean"), "image_mean");
    auto std = triple(json.at("image_std"), "image_std");
    for (std::size_t channel = 0; channel < mean.size(); ++channel) {
        if (std[channel] <= 0.0F || !std::isfinite(-mean[channel] / std[channel]) ||
            !std::isfinite((1.0F - mean[channel]) / std[channel]))
            throw std::runtime_error("MetaCLIP 2 normalization must produce finite pixels");
    }
    const auto scale = finite_float(json.at("logit_scale"), "logit_scale");
    if (scale <= 0)
        throw std::runtime_error("MetaCLIP 2 logit_scale must be positive");
    return {{size, size, std::move(mean), std::move(std)},
            dimension(json.at("max_text_len"), "max_text_len", 2, 77),
            dimension(json.at("projection_dim"), "projection_dim", 1, 4096),
            scale};
}

void check_io(const std::vector<TensorInfo>& actual, std::initializer_list<TensorInfo> expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error("MetaCLIP 2 engine has an unexpected tensor count");
    for (const auto& binding : expected) {
        const auto matches = [&](const auto& t) {
            return t.name == binding.name && t.shape == binding.shape && t.dtype == binding.dtype &&
                   t.is_input == binding.is_input;
        };
        if (std::none_of(actual.begin(), actual.end(), matches))
            throw std::runtime_error("MetaCLIP 2 invalid engine binding: " + binding.name);
    }
}

std::unique_ptr<ITrtModule> load_engine(const FamilyContext& context, const char* name,
                                        std::initializer_list<TensorInfo> inputs,
                                        std::initializer_list<TensorInfo> outputs) {
    const auto plan = section(context.reader, name);
    auto engine = context.backend.create_module(plan.data(), plan.size(), ModuleCreateOptions{});
    if (!engine || !engine->ok())
        throw std::runtime_error(std::string("MetaCLIP 2 could not load ") + name);
    check_io(engine->input_info(), inputs);
    check_io(engine->output_info(), outputs);
    return engine;
}

std::vector<float> checked_embedding(const TensorMap& outputs, const char* name, int width) {
    const auto& t = outputs.at(name);
    if (!t.data || t.dtype != DType::kFloat32 || t.shape != std::vector<std::int64_t>{1, width})
        throw std::runtime_error(std::string("MetaCLIP 2 invalid output: ") + name);
    const auto* data = static_cast<const float*>(t.data);
    return {data, data + width};
}

class Pipeline final : public internal::IModel, public internal::ITextImageToRelevance {
  public:
    Pipeline(Settings settings, std::unique_ptr<ITokenizer> tokenizer,
             std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text)
        : settings_(std::move(settings)), tokenizer_(std::move(tokenizer)),
          vision_(std::move(vision)), text_(std::move(text)) {}

    const char* task() const noexcept override { return kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextImageToRelevance>(*this)};
    }

    internal::RelevanceResult run(const internal::TextImageToRelevanceRequest& request,
                                  internal::ConfigView options) override {
        if (!options.empty())
            throw internal::ConfigError("MetaCLIP 2 has no runtime options");
        const auto& image = request.document;
        if (image.format != internal::ImageFormat::Float32 || image.channels != 3 || !image.data ||
            image.height == 0 || image.width == 0 ||
            image.height > std::numeric_limits<int>::max() ||
            image.width > std::numeric_limits<int>::max() ||
            image.height >
                std::numeric_limits<std::size_t>::max() / image.width / 3 / sizeof(float) ||
            image.byte_size !=
                static_cast<std::size_t>(image.height) * image.width * 3 * sizeof(float))
            throw std::invalid_argument("MetaCLIP 2 requires contiguous float32 RGB images");
        const auto capacity = static_cast<std::size_t>(settings_.length);
        auto ids = tokenizer_->encode(request.query, capacity - 2);
        if (ids.size() < 2 || ids.size() > capacity || ids.front() != 0 || ids.back() != kEos ||
            std::any_of(ids.begin(), ids.end(),
                        [](auto id) { return id < 0 || id >= kVocabulary; }))
            throw std::runtime_error("MetaCLIP 2 tokenizer produced invalid token IDs");
        auto eos = static_cast<std::int32_t>(std::find(ids.begin(), ids.end(), kEos) - ids.begin());
        ids.resize(capacity, kPad);
        auto pixels =
            preprocess_image(static_cast<const float*>(image.data), static_cast<int>(image.height),
                             static_cast<int>(image.width), settings_.image);
        Tensor pixel_tensor;
        pixel_tensor.data = pixels.data();
        pixel_tensor.shape = {1, 3, settings_.image.input_image_h, settings_.image.input_image_w};
        pixel_tensor.dtype = DType::kFloat32;
        const auto image_output = vision_->forward({{"pixel_values", pixel_tensor}});

        Tensor ids_tensor;
        ids_tensor.data = ids.data();
        ids_tensor.shape = {settings_.length};
        ids_tensor.dtype = DType::kInt32;
        Tensor eos_tensor;
        eos_tensor.data = &eos;
        eos_tensor.shape = {1};
        eos_tensor.dtype = DType::kInt32;
        const auto text_output =
            text_->forward({{"input_ids", ids_tensor}, {"eos_index", eos_tensor}});

        internal::RelevanceResult result;
        result.score = relevance_logit(
            checked_embedding(image_output, "image_embeds", settings_.width),
            checked_embedding(text_output, "text_embeds", settings_.width), settings_.scale);
        result.kind = internal::ScoreKind::Logit;
        return result;
    }

  private:
    Settings settings_;
    std::unique_ptr<ITokenizer> tokenizer_;
    std::unique_ptr<ITrtModule> vision_;
    std::unique_ptr<ITrtModule> text_;
};

} // namespace

ITask* create_pipeline(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("metaclip_2 does not support --kv-cache-size");
    if (context.reader.info().task != kTask)
        throw std::invalid_argument("MetaCLIP 2 requires the text_image_to_relevance task");
    auto cfg = load_config(context.reader);
    auto tokenizer_data = section(context.reader, "tokenizer.json");
    auto tokenizer = CreateUnigramTokenizer(tokenizer_data.data(), tokenizer_data.size());
    if (!tokenizer || tokenizer->id_for_token("<s>") != 0 ||
        tokenizer->id_for_token("<pad>") != kPad || tokenizer->id_for_token("</s>") != kEos ||
        tokenizer->id_for_token("<mask>") != kVocabulary - 1)
        throw std::runtime_error("MetaCLIP 2 tokenizer has unexpected special token IDs");
    auto vision = load_engine(context, "vision.plan",
                              {{"pixel_values",
                                {1, 3, cfg.image.input_image_h, cfg.image.input_image_w},
                                DType::kFloat32,
                                true}},
                              {{"image_embeds", {1, cfg.width}, DType::kFloat32, false}});
    auto text = load_engine(
        context, "text.plan",
        {{"input_ids", {cfg.length}, DType::kInt32, true}, {"eos_index", {1}, DType::kInt32, true}},
        {{"text_embeds", {1, cfg.width}, DType::kFloat32, false}});
    return new Pipeline(std::move(cfg), std::move(tokenizer), std::move(vision), std::move(text));
}

} // namespace trtmc::metaclip_2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::metaclip_2::create_pipeline(context);
}
