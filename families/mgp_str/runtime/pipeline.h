/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/mgp_str/runtime/decoder.h"
#include "families/mgp_str/runtime/image_preprocess.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string_view>
#include <vector>

namespace trtmc::mgp_str {

struct RuntimeConfig {
    PreprocessConfig preprocess;
    std::int32_t max_token_length{27};
    std::int32_t num_character_labels{38};
    std::int32_t num_bpe_labels{50257};
    std::int32_t num_wordpiece_labels{30522};
};

inline constexpr std::size_t kMaxRuntimeJsonBytes = 64 * 1024;
inline constexpr std::size_t kMaxVocabJsonBytes = 8 * 1024 * 1024;

RuntimeConfig parse_runtime_config(std::string_view raw_json);
MultiGranularityDecoder parse_vocabularies(std::string_view raw_json, const RuntimeConfig& config);
void validate_bundle_envelope(const BundleInfo& info);
void verify_engine_io(const ITrtModule& module, const RuntimeConfig& config);

const internal::ImageView& single_image(const internal::ImagesTextToTextRequest& request);
void validate_run_config(internal::ConfigView config);

class MgpstrPipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    MgpstrPipeline(RuntimeConfig config, std::unique_ptr<ITrtModule> engine,
                   MultiGranularityDecoder decoder);

    const char* task() const noexcept override;
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::TextResult run(const internal::ImagesTextToTextRequest& request,
                             internal::ConfigView config) override;

  private:
    RuntimeConfig config_;
    std::unique_ptr<ITrtModule> engine_;
    MultiGranularityDecoder decoder_;
    std::mutex mutex_;
};

} // namespace trtmc::mgp_str
