/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/mirage/runtime/engram.h"
#include "families/mirage/runtime/image_preprocess.h"
#include "families/mirage/runtime/proposals.h"
#include "families/mirage/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/trt_module.h"

#include <cstdint>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace trtmc::mirage {

struct RuntimeConfig {
    std::int32_t canvas{512};
    std::int32_t dim{512};
    std::int32_t dense_dim{128};
    std::int32_t coarse_grid{16};
    std::int32_t max_objects{64};
    std::int32_t max_text_lines{32};
    std::int32_t max_memory_length{352};
    std::int32_t dec_layers{8};
    std::int32_t dec_q_heads{8};
    std::int32_t dec_kv_heads{2};
    std::int32_t dec_qk_dim{48};
    std::int32_t dec_v_dim{64};
    std::int32_t dec_taps{3};
    std::vector<std::int32_t> engram_sites;
    std::vector<std::int32_t> engram_orders;
    std::int32_t engram_slots{18432};
    std::int32_t engram_hashes{2};
    std::int32_t engram_taps{4};
    std::int32_t engram_dilation{3};
    std::int32_t vocab_size{8299};
    std::int32_t ref_base{8203};
    std::int32_t lang_tag_start{8192};
    std::int32_t pad_id{0};
    std::int32_t eos_id{1};
    std::int32_t bos_id{2};
    std::int32_t unk_id{3};
    std::int32_t max_sequence_length{1024};
    float default_conf{0.3F};
    float default_text_conf{0.3F};
    std::unordered_map<std::string, std::vector<std::int32_t>> language_prefixes;
};

struct RuntimeBuffers {
    DeviceTensor cross_key, cross_value;
    DeviceTensor cache_key, cache_value;
    DeviceTensor new_key, new_value;
    DeviceTensor prev_q, prev_k, prev_v, prev_ev;
    DeviceTensor next_prev_q, next_prev_k, next_prev_v, next_prev_ev;
};

struct ParsedRequest {
    const internal::ImageView* image{nullptr};
    std::string language;
};

RuntimeConfig parse_runtime_config(const std::vector<char>& data);
TokenizerData parse_tokenizer_data(const std::vector<char>& data);
void validate_engines(const ITrtModule& encoder, const ITrtModule& cross_kv,
                      const ITrtModule& decoder, const RuntimeConfig& config);
void validate_runtime_and_tokenizer(const RuntimeConfig& config, const TokenizerData& tok_data);
void validate_buffer_geometry(const RuntimeConfig& config);

RuntimeBuffers allocate_buffers(const RuntimeConfig& config);

ParsedRequest
parse_request(const internal::ImagesTextToTextRequest& request,
              const std::unordered_map<std::string, std::vector<std::int32_t>>& language_prefixes);

Span<const internal::ConfigField> config_fields() noexcept;

std::int32_t resolve_max_new_tokens(internal::ConfigView config, std::int32_t max_allowed);

std::int32_t greedy_allowed_token(const float* logits, const std::vector<std::uint8_t>& allowed);

class MiragePipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    MiragePipeline(RuntimeConfig config, std::unique_ptr<RuntimeBuffers> buffers,
                   std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> cross_kv,
                   std::unique_ptr<ITrtModule> decoder, MirageDetokenizer detokenizer,
                   int device_id = -1);

    const char* task() const noexcept override;
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::ImagesTextToTextRequest& request,
                   internal::ConfigView config) override;

  private:
    std::int32_t decode_step(std::int32_t token, std::int32_t position,
                             const std::vector<std::int32_t>& history,
                             const std::vector<std::int32_t>& cross_valid,
                             const std::vector<std::uint8_t>& allowed);

    RuntimeConfig config_;
    std::unique_ptr<RuntimeBuffers> buffers_;
    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> cross_kv_;
    std::unique_ptr<ITrtModule> decoder_;
    MirageDetokenizer detokenizer_;
    int device_id_{-1};
    std::mutex mutex_;
    bool unusable_{false};
};

} // namespace trtmc::mirage
