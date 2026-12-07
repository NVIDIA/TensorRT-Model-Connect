/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/sam3_lite_text/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
namespace trtmc::sam3_lite_text {
namespace {
Tensor tensor(void* data, std::vector<std::int64_t> shape, DType dtype = DType::kFloat32) {
    Tensor t;
    t.data = data;
    t.shape = std::move(shape);
    t.dtype = dtype;
    return t;
}
std::vector<float> output(const TensorMap& values, const std::string& name,
                          const std::vector<std::int64_t>& shape) {
    const auto i = values.find(name);
    if (i == values.end() || !i->second.data || i->second.dtype != DType::kFloat32 ||
        i->second.shape != shape)
        throw std::runtime_error("sam3_lite_text invalid output " + name);
    const auto* p = static_cast<const float*>(i->second.data);
    std::vector<float> result(p, p + i->second.numel());
    if (!std::all_of(result.begin(), result.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("sam3_lite_text nonfinite output");
    return result;
}
float sigmoid(float x) {
    return 1.F / (1.F + std::exp(-x));
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> text,
                   std::unique_ptr<ITrtModule> core, Tokenizer tokenizer)
    : vision_(std::move(vision)), text_(std::move(text)), core_(std::move(core)),
      tokenizer_(std::move(tokenizer)) {
    if (!vision_ || !vision_->ok() || !text_ || !text_->ok() || !core_ || !core_->ok())
        throw std::invalid_argument("sam3_lite_text requires three loaded engines");
}
PromptedSegmentationResult Pipeline::segment_prompted_text(const float* image, int height,
                                                           int width, const std::string& prompt) {
    if (!image || height != 1008 || width != 1008)
        throw std::invalid_argument("sam3_lite_text requires a 1008x1008 RGB image");
    const auto tokens = tokenizer_.encode(prompt);
    std::vector<std::int32_t> ids(32, 49407), mask(32);
    std::copy(tokens.begin(), tokens.end(), ids.begin());
    std::fill_n(mask.begin(), tokens.size(), 1);
    std::vector<float> pixels(3 * 1008 * 1008);
    for (int i = 0; i < 1008 * 1008; ++i)
        for (int c = 0; c < 3; ++c) {
            const auto value = image[3 * i + c];
            if (!std::isfinite(value) || value < 0 || value > 1)
                throw std::invalid_argument("sam3_lite_text requires finite RGB in [0,1]");
            pixels[c * 1008 * 1008 + i] = (std::round(value * 255.F) - 127.5F) / 127.5F;
        }
    auto features =
        output(text_->forward({{"input_ids", tensor(ids.data(), {1, 32}, DType::kInt32)},
                               {"attention_mask", tensor(mask.data(), {1, 32}, DType::kInt32)}}),
               "sam3_text_features", {1, 32, 256});
    const auto pyramid =
        vision_->forward({{"pixel_values", tensor(pixels.data(), {1, 3, 1008, 1008})}});
    std::map<std::string, std::vector<float>> storage;
    TensorMap inputs;
    const int sizes[] = {288, 144, 72};
    for (int level = 0; level < 3; ++level)
        for (const auto* kind : {"hidden", "position"}) {
            const auto name = "sam3_fpn_" + std::string(kind) + "_" + std::to_string(level);
            auto& values = storage[name];
            values = output(pyramid, name, {1, 256, sizes[level], sizes[level]});
            inputs[name] = tensor(values.data(), {1, 256, sizes[level], sizes[level]});
        }
    inputs["sam3_text_features"] = tensor(features.data(), {1, 32, 256});
    inputs["sam3_text_attention_mask"] = tensor(mask.data(), {1, 32}, DType::kInt32);
    // Earlier builds included a masked geometry token in the core plan.
    std::int32_t geometry = 0;
    if (core_->has_input("sam3_geometry_prompt_mask"))
        inputs["sam3_geometry_prompt_mask"] = tensor(&geometry, {1, 1}, DType::kInt32);
    const auto raw = core_->forward(inputs);
    const auto logits = output(raw, "pred_logits", {1, 200});
    const auto boxes = output(raw, "pred_boxes", {1, 200, 4});
    const auto masks = output(raw, "pred_masks", {1, 200, 288, 288});
    const auto presence = output(raw, "presence_logits", {1, 1});
    PromptedSegmentationResult result;
    result.height = height;
    result.width = width;
    const float present = sigmoid(presence[0]);
    for (int query = 0; query < 200; ++query) {
        const float score = sigmoid(logits[query]) * present;
        if (score <= .3F)
            continue;
        result.iou_scores.push_back(score);
        for (int c = 0; c < 4; ++c)
            result.boxes.push_back(boxes[4 * query + c] * 1008.F);
        const auto* source = masks.data() + query * 288 * 288;
        for (int y = 0; y < 1008; ++y) {
            const float py = std::max(0.F, (y + .5F) * (288.F / 1008.F) - .5F);
            const int y0 = std::min(287, static_cast<int>(py)), y1 = std::min(287, y0 + 1);
            const float wy = py - y0;
            for (int x = 0; x < 1008; ++x) {
                const float px = std::max(0.F, (x + .5F) * (288.F / 1008.F) - .5F);
                const int x0 = std::min(287, static_cast<int>(px)), x1 = std::min(287, x0 + 1);
                const float wx = px - x0;
                const float a =
                    sigmoid(source[y0 * 288 + x0]) * (1 - wx) + sigmoid(source[y0 * 288 + x1]) * wx;
                const float b =
                    sigmoid(source[y1 * 288 + x0]) * (1 - wx) + sigmoid(source[y1 * 288 + x1]) * wx;
                result.masks.push_back(a * (1 - wy) + b * wy > .5F ? 1.F : 0.F);
            }
        }
        ++result.num_masks;
    }
    return result;
}
} // namespace trtmc::sam3_lite_text
