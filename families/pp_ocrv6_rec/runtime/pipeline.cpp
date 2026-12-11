/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pp_ocrv6_rec/runtime/pipeline.h"

#include "families/pp_ocrv6_rec/runtime/ctc.h"
#include "families/pp_ocrv6_rec/runtime/preprocess.h"

#include <stdexcept>

namespace trtmc::pp_ocrv6_rec {
Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, int32_t rows,
                   std::vector<std::string> characters)
    : engine_(std::move(engine)), rows_(rows), characters_(std::move(characters)) {
    if (!engine_ || !engine_->ok() || rows_ <= 0 || characters_.size() < 2 ||
        !engine_->has_input("pixel_values") ||
        engine_->tensor_dtype("pixel_values") != DType::kFloat32 ||
        engine_->tensor_shape("pixel_values") != std::vector<int64_t>{1, 3, 48, 320})
        throw std::invalid_argument("pp_ocrv6_rec runtime metadata does not match its engine");
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this)};
}
TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView config) {
    internal::validate_config({}, config);
    if (!request.tools.empty() || request.messages.size() != 1 ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("pp_ocrv6_rec requires one user message and no tools");
    const internal::ImageView* image = nullptr;
    for (const auto& part : request.messages[0].parts) {
        if (const auto* value = std::get_if<internal::ImageView>(&part)) {
            if (image)
                throw std::invalid_argument("pp_ocrv6_rec accepts exactly one image");
            image = value;
        } else if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
            if (!text->text.empty())
                throw std::invalid_argument("pp_ocrv6_rec does not accept a text prompt");
        } else {
            throw std::invalid_argument("pp_ocrv6_rec accepts an image and empty text only");
        }
    }
    if (!image)
        throw std::invalid_argument("pp_ocrv6_rec requires one image");
    auto pixels = preprocess(*image);
    const auto output =
        engine_->forward({{"pixel_values", {pixels.data(), {1, 3, 48, 320}, DType::kFloat32}}});
    const auto found = output.find("probabilities");
    if (found == output.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape !=
            std::vector<int64_t>{1, rows_, static_cast<int64_t>(characters_.size())})
        throw std::runtime_error("pp_ocrv6_rec invalid recognition output");
    return decode_ctc(static_cast<const float*>(found->second.data), rows_, characters_);
}
} // namespace trtmc::pp_ocrv6_rec
