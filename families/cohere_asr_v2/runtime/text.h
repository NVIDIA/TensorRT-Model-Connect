/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "families/cohere_asr_v2/runtime/runtime_config.h"

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::cohere_asr_v2 {

// Build the 6-token decoder prompt matching chat_template.jinja + CohereAsrV2Processor.
std::vector<std::int32_t> build_prompt_ids(const PromptIds& prompt_ids,
                                           std::optional<std::string_view> source_language,
                                           std::string_view transcript_mode);

// Decode generated token IDs with SentencePiece Replace(U+2581 -> ' '), ByteFallback, Fuse, Strip.
std::string decode_pieces(const std::vector<std::int32_t>& ids, const RuntimeConfig& cfg);

// Join per-chunk transcripts matching CohereAsrV2Processor._reassemble_chunk_texts.
std::string reassemble_chunks(const std::vector<std::string>& chunk_texts,
                              std::optional<std::string_view> source_language);

} // namespace trtmc::cohere_asr_v2
