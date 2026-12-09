/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/clipseg/runtime/image_preprocess_seam.h"
#include "families/clipseg/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::clipseg {
namespace {
std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* found = reader.find_section(name);
    if (!found || found->length == 0)
        throw std::runtime_error(std::string("CLIPSeg missing section ") + name);
    return reader.read_section(name);
}
const Tensor& require(const TensorMap& outputs, const char* name, std::size_t count) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.numel() != count)
        throw std::runtime_error(std::string("CLIPSeg invalid output ") + name);
    return found->second;
}
class Pipeline final : public internal::IModel,
                       public internal::IImageTextToForegroundProbabilityMap {
  public:
    Pipeline(std::unique_ptr<ITrtModule> text, std::unique_ptr<ITrtModule> mask,
             std::unique_ptr<ITokenizer> tokenizer, ClipsegPreprocessConfig prep, int32_t length,
             int32_t dim)
        : text_(std::move(text)), mask_(std::move(mask)), tokenizer_(std::move(tokenizer)),
          prep_(std::move(prep)), length_(length), dim_(dim) {}
    const char* task() const noexcept override {
        return internal::IImageTextToForegroundProbabilityMap::kTask.data();
    }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageTextToForegroundProbabilityMap>(*this)};
    }
    internal::ForegroundProbabilityMapResult
    run(const internal::ImageTextToForegroundProbabilityMapRequest& request,
        internal::ConfigView config) override {
        std::lock_guard<std::mutex> lock(execution_mutex_);
        internal::validate_config({}, config);
        const auto prompt = request.text;
        if (prompt.empty() || !prompt.data())
            throw std::invalid_argument("CLIPSeg requires a text prompt");
        const auto& source = request.image;
        if (!source.data || source.channels != 3 || !source.height || !source.width ||
            source.height > INT32_MAX || source.width > INT32_MAX ||
            source.height >
                std::numeric_limits<std::size_t>::max() / source.width / 3 / sizeof(float))
            throw std::invalid_argument("CLIPSeg requires packed RGB image storage");
        const auto count = static_cast<std::size_t>(source.height) * source.width * 3;
        const float* image = nullptr;
        std::vector<float> converted;
        if (source.format == internal::ImageFormat::Float32) {
            if (source.byte_size != count * sizeof(float) ||
                reinterpret_cast<std::uintptr_t>(source.data) % alignof(float))
                throw std::invalid_argument("CLIPSeg requires aligned float32 RGB storage");
            image = static_cast<const float*>(source.data);
            if (!std::all_of(image, image + count,
                             [](float value) { return value >= 0 && value <= 1; }))
                throw std::invalid_argument("CLIPSeg float32 RGB channels must be finite in [0,1]");
        } else if (source.format == internal::ImageFormat::UInt8 && source.byte_size == count) {
            const auto* bytes = static_cast<const std::uint8_t*>(source.data);
            converted.resize(count);
            std::transform(bytes, bytes + count, converted.begin(),
                           [](std::uint8_t value) { return static_cast<float>(value) / 255.0F; });
            image = converted.data();
        } else {
            throw std::invalid_argument("CLIPSeg requires uint8 or float32 RGB storage");
        }
        auto ids = tokenizer_->encode(std::string(prompt));
        if (ids.empty() || ids.size() > static_cast<std::size_t>(length_))
            throw internal::ConfigError("CLIPSeg prompt exceeds its text profile");
        int32_t index =
            static_cast<int32_t>(std::max_element(ids.begin(), ids.end()) - ids.begin());
        ids.resize(length_, ids.back());
        Tensor input{ids.data(), {length_}, DType::kInt32};
        Tensor eos{&index, {1}, DType::kInt32};
        auto pixels = preprocess_clipseg_image(image, static_cast<int32_t>(source.height),
                                               static_cast<int32_t>(source.width), prep_);
        auto text_outputs = text_->forward({{"input_ids", input}, {"eos_index", eos}});
        const auto& condition = require(text_outputs, "conditional_embeddings", dim_);
        Tensor values{
            pixels.data(), {1, 3, prep_.input_image_h, prep_.input_image_w}, DType::kFloat32};
        auto mask_outputs =
            mask_->forward({{"pixel_values", values}, {"conditional_embeddings", condition}});
        const auto mask_size = static_cast<std::size_t>(prep_.input_image_h) * prep_.input_image_w;
        const auto& tensor = require(mask_outputs, "masks", mask_size);
        const auto* probabilities = static_cast<const float*>(tensor.data);
        if (tensor.shape.size() < 2 ||
            tensor.shape[tensor.shape.size() - 2] != prep_.input_image_h ||
            tensor.shape.back() != prep_.input_image_w)
            throw std::runtime_error("CLIPSeg invalid mask output grid");
        internal::ForegroundProbabilityMapResult result;
        result.probabilities.values.assign(probabilities, probabilities + mask_size);
        result.probabilities.rows = prep_.input_image_h;
        result.probabilities.columns = prep_.input_image_w;
        return result;
    }

  private:
    std::mutex execution_mutex_;
    std::unique_ptr<ITrtModule> text_, mask_;
    std::unique_ptr<ITokenizer> tokenizer_;
    ClipsegPreprocessConfig prep_;
    int32_t length_, dim_;
};
} // namespace
} // namespace trtmc::clipseg
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("clipseg does not support --kv-cache-size");
    using namespace trtmc;
    if (context.reader.info().task != internal::IImageTextToForegroundProbabilityMap::kTask)
        throw std::invalid_argument(
            "CLIPSeg requires text-prompted segmentation without a KV cache");
    auto data = clipseg::section(context.reader, "runtime.json");
    auto cfg = nlohmann::json::parse(data.begin(), data.end());
    ClipsegPreprocessConfig prep;
    prep.input_image_h = prep.input_image_w = cfg.at("image_size");
    prep.image_mean = cfg.at("image_mean").get<std::vector<float>>();
    prep.image_std = cfg.at("image_std").get<std::vector<float>>();
    const int32_t length = cfg.at("max_text_len"), dim = cfg.at("projection_dim");
    if (prep.input_image_h <= 0 || length <= 0 || dim <= 0)
        throw std::runtime_error("Invalid CLIPSeg dimensions");
    auto load = [&](const char* name) {
        const auto plan = clipseg::section(context.reader, name);
        auto module = context.backend.create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error("CLIPSeg engine failed to load");
        return module;
    };
    data = clipseg::section(context.reader, "tokenizer.json");
    auto tokenizer = CreateBpeTokenizer(data.data(), data.size(), true);
    return new clipseg::Pipeline(load("text.plan"), load("mask.plan"), std::move(tokenizer),
                                 std::move(prep), length, dim);
}
