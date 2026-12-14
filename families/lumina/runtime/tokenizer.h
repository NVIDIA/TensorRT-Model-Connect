/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace trtmc::lumina {

// Lumina-Next uses the SentencePiece BPE model, not SentencePiece's Unigram
// model. The build-time converter flattens protobuf-only data into this runtime
// representation so inference does not link protobuf or SentencePiece.
enum class SentencePieceType : uint8_t {
    kNormal = 1,
    kUnknown = 2,
    kControl = 3,
    kUserDefined = 4,
    kUnused = 5,
    kByte = 6,
};

struct BpePiece {
    std::string text;
    float score{0.0F};
    SentencePieceType type{SentencePieceType::kNormal};
};

struct NormalizationRule {
    std::string source;
    std::string replacement;
};

struct LuminaBpeAsset {
    static constexpr uint32_t kCurrentVersion = 1;

    uint32_t version{kCurrentVersion};
    bool add_dummy_prefix{true};
    bool remove_extra_whitespaces{true};
    bool escape_whitespaces{true};
    bool byte_fallback{true};
    bool treat_whitespace_as_suffix{false};
    int32_t unknown_id{-1};
    int32_t bos_id{-1};
    int32_t eos_id{-1};
    int32_t pad_id{-1};
    std::vector<BpePiece> pieces;
    // Leftmost-longest rules expanded from NormalizerSpec.precompiled_charsmap.
    std::vector<NormalizationRule> normalization_rules;
};

// Binary layout (little endian):
//   8 bytes magic "TRTMCBPE", u32 version, u32 flags,
//   i32 unk/bos/eos/pad, u32 piece_count, u32 normalization_rule_count,
//   piece records: u8 type, f32 score, u32 byte_length, raw UTF-8 bytes,
//   rule records: u32 source_length, u32 replacement_length, raw bytes.
// Flags are, in order, dummy-prefix, remove-extra-space, escape-space,
// byte-fallback, and whitespace-as-suffix. This deliberately is not a
// SentencePiece protobuf parser.
std::string normalize_caption(std::string_view input);
LuminaBpeAsset parse_tokenizer_asset(std::string_view bytes);

class LuminaBpeTokenizer {
  public:
    explicit LuminaBpeTokenizer(LuminaBpeAsset asset);

    std::vector<int32_t> encode_prompt(std::string_view text, std::size_t limit) const;

    const LuminaBpeAsset& asset() const noexcept { return asset_; }

  private:
    struct PieceIndex {
        int32_t id{-1};
        float score{0.0F};
        SentencePieceType type{SentencePieceType::kNormal};
    };

    std::string normalize(std::string_view text) const;
    std::vector<int32_t> encode(std::string_view text, bool add_bos) const;
    std::size_t user_defined_prefix_length(std::string_view text) const;
    std::pair<std::string, std::size_t> normalized_prefix(std::string_view text) const;

    LuminaBpeAsset asset_;
    std::unordered_map<std::string, PieceIndex> merge_pieces_;
    // SentencePiece user-defined symbols are matched leftmost-longest. Bucket
    // them by their first byte so ordinary prompt characters do not scan the
    // full symbol table.
    std::array<std::vector<std::string>, 256> user_defined_pieces_by_first_byte_;
    std::vector<NormalizationRule> normalization_rules_;
    std::array<int32_t, 256> byte_ids_{};
};

} // namespace trtmc::lumina
