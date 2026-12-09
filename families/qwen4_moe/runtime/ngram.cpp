/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "ngram.h"

#include <stdexcept>
#include <utility>

namespace trtmc::qwen4_moe {
namespace {

// Torch hashes in signed int64 with wrapping multiplication and nonnegative remainder.
// Compute mathematically identical unsigned remainder including the INT64_MIN bit pattern.
std::uint64_t torch_remainder(std::uint64_t signed_bits, std::uint64_t size) noexcept {
    if ((signed_bits >> 63U) != 0U) {
        const std::uint64_t mag_rem = (std::uint64_t{0} - signed_bits) % size;
        return mag_rem == 0 ? 0 : size - mag_rem;
    }
    return signed_bits % size;
}

} // namespace

NgramLookup::NgramLookup(NgramLayout layout, std::int64_t table_rows) : layout_(std::move(layout)) {
    if (layout_.vocabulary_size <= 0 || layout_.eos < 0 || layout_.eos >= layout_.vocabulary_size ||
        layout_.heads_per_ngram <= 0 || table_rows <= 0)
        throw std::invalid_argument("Invalid Qwen4-MoE n-gram layout parameters");
    const auto expected_heads = static_cast<std::size_t>(layout_.heads_per_ngram) * 2U;
    if (layout_.sizes.size() != expected_heads || layout_.offsets.size() != expected_heads)
        throw std::invalid_argument("Qwen4-MoE n-gram head counts disagree with layout");
    std::int64_t prev_end = 0;
    for (std::size_t h = 0; h < expected_heads; ++h) {
        const auto size = layout_.sizes[h];
        const auto offset = layout_.offsets[h];
        if (size <= 0 || offset < prev_end || offset > table_rows - size)
            throw std::invalid_argument("Qwen4-MoE n-gram head ranges overlap or exceed table");
        prev_end = offset + size;
    }
}

std::array<std::int32_t, 2> NgramLookup::initial_history() const {
    return {layout_.eos, layout_.eos};
}

NgramChunk NgramLookup::lookup(const std::vector<std::int32_t>& tokens,
                               std::array<std::int32_t, 2> history) const {
    const auto valid_id = [this](std::int32_t id) {
        return id >= 0 && id < layout_.vocabulary_size;
    };
    if (!valid_id(history[0]) || !valid_id(history[1]) || tokens.empty())
        throw std::invalid_argument("Qwen4-MoE n-gram lookup requires valid history and tokens");
    const std::size_t total_heads = layout_.sizes.size();
    const auto hpn = static_cast<std::size_t>(layout_.heads_per_ngram);
    NgramChunk chunk{{}, history};
    if (tokens.size() > chunk.rows.max_size() / total_heads)
        throw std::length_error("Qwen4-MoE n-gram output row count overflows");
    chunk.rows.reserve(tokens.size() * total_heads);

    for (const std::int32_t token : tokens) {
        if (!valid_id(token))
            throw std::invalid_argument("Token id outside Qwen4-MoE vocabulary");
        const std::int32_t prev = chunk.history[1];
        // Tokens before the most recent EOS cannot cross the segment boundary.
        const std::int32_t before_prev = prev == layout_.eos ? layout_.eos : chunk.history[0];
        const std::uint64_t bigram = static_cast<std::uint64_t>(token) * layout_.multipliers[0] ^
                                     static_cast<std::uint64_t>(prev) * layout_.multipliers[1];
        const std::uint64_t trigram =
            bigram ^ static_cast<std::uint64_t>(before_prev) * layout_.multipliers[2];
        for (std::size_t h = 0; h < total_heads; ++h) {
            const std::uint64_t hashed = h < hpn ? bigram : trigram;
            const auto rem = torch_remainder(hashed, static_cast<std::uint64_t>(layout_.sizes[h]));
            chunk.rows.push_back(layout_.offsets[h] + static_cast<std::int64_t>(rem));
        }
        chunk.history = {prev, token};
    }
    return chunk;
}

} // namespace trtmc::qwen4_moe
