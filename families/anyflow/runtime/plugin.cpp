/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/anyflow/runtime/pipeline.h"

#include <stdexcept>

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("anyflow does not support --kv-cache-size");
    const auto& task = context.reader.info().task;
    if (task != "text_to_video" && task != "video_text_to_video_edit")
        throw std::invalid_argument("Invalid AnyFlow bundle task");
    return trtmc::anyflow::make_pipeline(context, task == "video_text_to_video_edit");
}
