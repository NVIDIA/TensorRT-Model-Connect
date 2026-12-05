/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/aria/runtime/image_preprocess.h"
#include "families/aria/runtime/sampler.h"
#include "families/aria/runtime/tokenizer.h"
#include "trtmc/internal/config.h"
#include "trtmc/internal/language.h"

#include <cstdint>
#include <string>
#include <vector>

namespace trtmc::aria {

struct RequestContext {
    ImageProcessorConfig processor;
    const ITokenizer& tokenizer;
    int32_t capacity{0};
    int32_t vocab_size{0};
    int32_t image_token_id{9};
};

struct PreparedRequest {
    Sampler sampler;
    std::vector<PreprocessedImage> images;
    std::vector<int32_t> input_ids;
    int64_t max_new_tokens{0};
};

Span<const internal::ConfigField> request_config_fields();

std::vector<uint8_t> image_to_rgb8(const internal::ImageView& image);

PreparedRequest prepare_request(const internal::ImagesTextToTextRequest& request,
                                internal::ConfigView supplied, const RequestContext& context);

} // namespace trtmc::aria
