/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "native_decoder.h"

#include "experts.h"
#include "json_util.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace trtmc::inkling2_loop {
namespace {

constexpr float kMaskNeg = -1.0e30F;
constexpr std::size_t kExpertCacheMaxBytes = 512ULL * 1024ULL * 1024ULL;

void verify_binding(const ITrtModule& mod, const char* name, bool is_input, DType expected_dtype,
                    const std::vector<std::int64_t>& expected_shape) {
    validate_decoder_binding_shape(mod, name, is_input, expected_dtype, expected_shape);
}

void verify_profile_range(const ITrtModule& mod, std::int32_t profile_idx, const char* name,
                          const std::vector<std::int64_t>& req_min,
                          const std::vector<std::int64_t>& req_max) {
    const auto pmin = mod.input_profile_shape(name, profile_idx, ProfileShapeSelector::kMin);
    const auto pmax = mod.input_profile_shape(name, profile_idx, ProfileShapeSelector::kMax);
    if (pmin.size() != req_min.size() || pmax.size() != req_max.size())
        throw std::invalid_argument(std::string("Incompatible Inkling2-Loop profile rank: ") +
                                    name);
    for (std::size_t i = 0; i < req_min.size(); ++i) {
        if (pmin[i] > req_min[i] || pmax[i] < req_max[i])
            throw std::invalid_argument(std::string("Incompatible Inkling2-Loop profile bounds: ") +
                                        name);
    }
}

struct SavedTensor {
    std::vector<char> bytes;
    std::vector<std::int64_t> shape;
    DType dtype{DType::kFloat32};

    Tensor view() { return Tensor{bytes.data(), shape, dtype}; }
    Tensor view() const { return Tensor{const_cast<char*>(bytes.data()), shape, dtype}; }
};

SavedTensor save_checked(const Tensor& tensor, DType expected_dtype,
                         const std::vector<std::int64_t>& expected_shape) {
    if (!tensor.data || tensor.dtype != expected_dtype || tensor.shape != expected_shape)
        throw std::runtime_error("Unexpected Inkling2-Loop decoder stage output shape or dtype");
    SavedTensor out{std::vector<char>(tensor.nbytes()), tensor.shape, tensor.dtype};
    std::memcpy(out.bytes.data(), tensor.data, out.bytes.size());
    return out;
}

struct SlotCache {
    bool is_sliding{false};
    std::int32_t kv_heads{0};
    std::int32_t head_dim{0};
    std::int32_t max_past{0};
    std::int32_t cur_len{0}; // logical number of cached past tokens
    // Stored as (kv_heads, cur_len, head_dim) BF16; each head occupies cur_len * head_dim u16s.
    std::vector<std::uint16_t> key;
    std::vector<std::uint16_t> value;
    std::vector<float> k_conv;
    std::vector<float> v_conv;
    std::vector<float> post_attn_conv;
    std::vector<float> post_mlp_conv;

    void init(bool sliding, std::int32_t kvh, std::int32_t hd, std::int32_t max_p,
              std::int32_t sconv_k, std::int32_t conv_k, std::int32_t hidden) {
        is_sliding = sliding;
        kv_heads = kvh;
        head_dim = hd;
        max_past = max_p;
        cur_len = 0;
        key.clear();
        value.clear();
        k_conv.assign(static_cast<std::size_t>(sconv_k - 1) * static_cast<std::size_t>(kvh * hd),
                      0.0F);
        v_conv.assign(static_cast<std::size_t>(sconv_k - 1) * static_cast<std::size_t>(kvh * hd),
                      0.0F);
        post_attn_conv.assign(
            static_cast<std::size_t>(conv_k - 1) * static_cast<std::size_t>(hidden), 0.0F);
        post_mlp_conv.assign(
            static_cast<std::size_t>(conv_k - 1) * static_cast<std::size_t>(hidden), 0.0F);
    }

    void append_kv(const std::uint16_t* new_k, const std::uint16_t* new_v, std::int32_t t_len) {
        append_and_trim_kv_cache(key, value, cur_len, is_sliding, kv_heads, head_dim, max_past,
                                 new_k, new_v, t_len);
    }
};

// Append one (T, H) BF16 slice to block_states (T, B, H) -> (T, B+1, H).
std::vector<std::uint16_t> append_block_state(const std::vector<std::uint16_t>& blocks,
                                              std::int32_t b_cur, const std::uint16_t* h_slice,
                                              std::int32_t t_len, std::int32_t hidden) {
    const auto t_u = static_cast<std::size_t>(t_len);
    const auto b_u = static_cast<std::size_t>(b_cur);
    const auto h_u = static_cast<std::size_t>(hidden);
    std::vector<std::uint16_t> next(t_u * (b_u + 1U) * h_u);
    for (std::size_t t = 0; t < t_u; ++t) {
        if (b_u > 0U) {
            std::memcpy(next.data() + t * (b_u + 1U) * h_u, blocks.data() + t * b_u * h_u,
                        b_u * h_u * sizeof(std::uint16_t));
        }
        std::memcpy(next.data() + (t * (b_u + 1U) + b_u) * h_u, h_slice + t * h_u,
                    h_u * sizeof(std::uint16_t));
    }
    return next;
}

// Slice block_states (T, B, H) along axis 1 [start..B) -> (T, B - start, H).
std::vector<std::uint16_t> slice_block_states(const std::vector<std::uint16_t>& blocks,
                                              std::int32_t b_cur, std::int32_t start,
                                              std::int32_t t_len, std::int32_t hidden) {
    const auto t_u = static_cast<std::size_t>(t_len);
    const auto b_u = static_cast<std::size_t>(b_cur);
    const auto keep_u = static_cast<std::size_t>(b_cur - start);
    const auto h_u = static_cast<std::size_t>(hidden);
    std::vector<std::uint16_t> out(t_u * keep_u * h_u);
    for (std::size_t t = 0; t < t_u; ++t) {
        std::memcpy(out.data() + t * keep_u * h_u,
                    blocks.data() + (t * b_u + static_cast<std::size_t>(start)) * h_u,
                    keep_u * h_u * sizeof(std::uint16_t));
    }
    return out;
}

} // namespace

struct NativeDecoder::Impl {
    BundleReader reader;
    std::int32_t chunk{32};
    std::int32_t capacity{4096};
    std::int32_t hidden{0};
    std::int32_t unpadded_vocab{0};
    std::int32_t num_layers{0};
    std::int32_t num_kv_heads{0};
    std::int32_t head_dim{0};
    std::int32_t swa_num_kv_heads{0};
    std::int32_t swa_head_dim{0};
    std::int32_t sliding_window{0};
    std::int32_t conv_k{4};
    std::int32_t sconv_k{4};
    std::int32_t block_size{6};
    std::int32_t num_experts{128};
    std::int32_t top_k{8};
    std::int32_t moe_inter{1152};
    std::int32_t loop_start{6};
    std::int32_t loop_end{18};
    std::int32_t loop_passes{3};
    std::int64_t nvfp4_rec_bytes{0};
    std::int64_t mxfp8_rec_bytes{0};
    std::vector<bool> is_sliding;
    std::vector<ExpertFormat> expert_formats;

    BackendDualProfileModules embed;
    BackendDualProfileModules message_pass;
    std::vector<BackendDualProfileModules> layer_attn;
    std::vector<BackendDualProfileModules> layer_post;
    std::unique_ptr<BackendDualProfileModules> expert_nvfp4;
    std::unique_ptr<BackendDualProfileModules> expert_mxfp8;
    std::unique_ptr<ITrtModule> head;

    // Cache slots: 0..num_layers-1 for physical layers (including loop pass 0),
    // followed by (loop_passes - 1) * (loop_end - loop_start) extra slots for
    // passes 1..loop_passes-1.
    std::vector<SlotCache> caches;
    std::int32_t seq_pos{0};

    // Byte-bounded LRU host cache of loaded quantized expert records keyed by
    // (layer_idx << 16) | expert_id.
    BoundedExpertCache expert_cache{kExpertCacheMaxBytes};

    explicit Impl(IBackend& backend, const BundleReader& r, const nlohmann::json& m) : reader(r) {
        chunk = require_int32(m, "chunk", 1, 4096);
        capacity = require_int32(m, "capacity", 16, 262144);
        if (chunk > capacity)
            throw std::invalid_argument("Inkling2-Loop chunk exceeds capacity");
        hidden = require_int32(m, "hidden_size", 32, 32768);
        unpadded_vocab = require_int32(m, "unpadded_vocab_size", 1, 2'000'000);
        num_layers = require_int32(m, "num_layers", 1, 256);
        num_kv_heads = require_int32(m, "num_kv_heads", 1, 256);
        head_dim = require_int32(m, "head_dim", 16, 1024);
        swa_num_kv_heads = require_int32(m, "swa_num_kv_heads", 1, 256);
        swa_head_dim = require_int32(m, "swa_head_dim", 16, 1024);
        sliding_window = require_int32(m, "sliding_window_size", 1, 65536);
        conv_k = require_int32(m, "conv_kernel_size", 2, 16);
        sconv_k = require_int32(m, "sconv_kernel_size", 2, 16);
        block_size = require_int32(m, "n_layers_per_attn_res_block", 1, num_layers);
        num_experts = require_int32(m, "num_experts", 1, 4096);
        top_k = require_int32(m, "num_experts_per_tok", 1, num_experts);
        moe_inter = require_int32(m, "moe_intermediate_size", 32, 65536);
        loop_start = require_int32(m, "loop_layer_index_start", 1, num_layers - 1);
        loop_end = require_int32(m, "loop_layer_index_end", loop_start + 1, num_layers);
        loop_passes = require_int32(m, "loop_num_passes", 2, 16);
        if (loop_start % block_size != 0 || loop_end % block_size != 0 ||
            (loop_end - loop_start) <= block_size)
            throw std::invalid_argument(
                "Inkling2-Loop loop bounds must align to block size and span at least two blocks");

        const auto& lt = m.at("layer_types");
        const auto& ef = m.at("expert_formats");
        if (!lt.is_array() || lt.size() != static_cast<std::size_t>(num_layers) || !ef.is_array() ||
            ef.size() != static_cast<std::size_t>(num_layers))
            throw std::invalid_argument("Invalid Inkling2-Loop layer_types or expert_formats");

        bool has_nvfp4 = false;
        bool has_mxfp8 = false;
        is_sliding.reserve(static_cast<std::size_t>(num_layers));
        expert_formats.reserve(static_cast<std::size_t>(num_layers));
        for (std::int32_t i = 0; i < num_layers; ++i) {
            if (!lt[static_cast<std::size_t>(i)].is_string() ||
                !ef[static_cast<std::size_t>(i)].is_string())
                throw std::invalid_argument(
                    "Inkling2-Loop layer_types and expert_formats entries must be strings");
            const auto kind = lt[static_cast<std::size_t>(i)].get<std::string>();
            if (kind == "hybrid_sliding")
                is_sliding.push_back(true);
            else if (kind == "hybrid_full")
                is_sliding.push_back(false);
            else
                throw std::invalid_argument("Unsupported Inkling2-Loop layer type: " + kind);

            const auto fmt = ef[static_cast<std::size_t>(i)].get<std::string>();
            if (fmt == "nvfp4") {
                expert_formats.push_back(ExpertFormat::kNvfp4);
                has_nvfp4 = true;
            } else if (fmt == "mxfp8") {
                expert_formats.push_back(ExpertFormat::kMxfp8);
                has_mxfp8 = true;
            } else {
                throw std::invalid_argument("Unsupported Inkling2-Loop expert format: " + fmt);
            }
        }

        // Derive exact expert record byte sizes from validated geometry before reading any record.
        if (has_nvfp4 && (hidden % 16 != 0 || moe_inter % 16 != 0))
            throw std::invalid_argument(
                "Inkling2-Loop NVFP4 experts require hidden and moe_intermediate divisible by 16");
        if (has_mxfp8 && (hidden % 32 != 0 || moe_inter % 32 != 0))
            throw std::invalid_argument(
                "Inkling2-Loop MXFP8 experts require hidden and moe_intermediate divisible by 32");
        const std::int64_t h64 = hidden;
        const std::int64_t inter64 = moe_inter;
        const std::int64_t expected_nvfp4 = 4LL + (2LL * inter64) * (h64 / 2LL) +
                                            (2LL * inter64) * (h64 / 16LL) + 4LL +
                                            h64 * (inter64 / 2LL) + h64 * (inter64 / 16LL) + 4LL;
        const std::int64_t expected_mxfp8 = 4LL + (2LL * inter64) * h64 +
                                            (2LL * inter64) * (h64 / 32LL) + h64 * inter64 +
                                            h64 * (inter64 / 32LL);
        nvfp4_rec_bytes =
            require_int64(m, "nvfp4_record_bytes", 16, std::numeric_limits<std::int64_t>::max());
        mxfp8_rec_bytes =
            require_int64(m, "mxfp8_record_bytes", 16, std::numeric_limits<std::int64_t>::max());
        if (has_nvfp4 && (nvfp4_rec_bytes != expected_nvfp4 ||
                          static_cast<std::size_t>(nvfp4_rec_bytes) > kExpertCacheMaxBytes))
            throw std::invalid_argument(
                "Inkling2-Loop nvfp4_record_bytes disagrees with geometry or exceeds cache cap");
        if (has_mxfp8 && (mxfp8_rec_bytes != expected_mxfp8 ||
                          static_cast<std::size_t>(mxfp8_rec_bytes) > kExpertCacheMaxBytes))
            throw std::invalid_argument(
                "Inkling2-Loop mxfp8_record_bytes disagrees with geometry or exceeds cache cap");

        for (std::int32_t i = 0; i < num_layers; ++i) {
            const std::string sec_name = "experts." + std::to_string(i);
            const auto* sec = reader.find_section(sec_name);
            const auto rec_len = static_cast<std::uint64_t>(
                expert_formats[static_cast<std::size_t>(i)] == ExpertFormat::kNvfp4
                    ? nvfp4_rec_bytes
                    : mxfp8_rec_bytes);
            if (!sec || sec->length != static_cast<std::uint64_t>(num_experts) * rec_len)
                throw std::invalid_argument("Inkling2-Loop expert section missing or wrong size: " +
                                            sec_name);
        }

        auto load_dual = [&](const std::string& section) {
            const auto plan = reader.read_section(section);
            auto pair = backend.create_dual_profile_modules(plan.data(), plan.size(), {});
            if (!pair.prefill || !pair.decode || pair.prefill->optimization_profile_count() < 2)
                throw std::invalid_argument("Inkling2-Loop dual-profile engine invalid: " +
                                            section);
            return pair;
        };
        const std::int32_t n_loop = loop_end - loop_start;
        const std::int32_t n_prev_blocks = n_loop / block_size - 1;
        const std::int64_t tok_dim = (chunk > 1) ? -1 : -2;
        const std::int64_t out_pre = -static_cast<std::int64_t>(chunk);
        const std::int64_t out_dec = -1;
        auto verify_dual_out = [&](const BackendDualProfileModules& pair, const char* name,
                                   DType dt, const std::vector<std::int64_t>& pre_shape,
                                   const std::vector<std::int64_t>& dec_shape) {
            verify_binding(*pair.prefill, name, false, dt, pre_shape);
            verify_binding(*pair.decode, name, false, dt, dec_shape);
        };

        embed = load_dual("embed.plan");
        verify_binding(*embed.prefill, "token_ids", true, DType::kInt32, {tok_dim});
        verify_binding(*embed.prefill, "media_mask", true, DType::kInt32, {tok_dim, 1});
        verify_binding(*embed.prefill, "media_vectors", true, DType::kBFloat16, {tok_dim, hidden});
        verify_dual_out(embed, "hidden_states", DType::kBFloat16, {out_pre, hidden},
                        {out_dec, hidden});
        if (embed.prefill->input_info().size() != 3U || embed.prefill->output_info().size() != 1U ||
            embed.decode->input_info().size() != 3U || embed.decode->output_info().size() != 1U)
            throw std::invalid_argument("Inkling2-Loop embed engine has unexpected binding count");
        verify_profile_range(*embed.prefill, 0, "token_ids", {1}, {chunk});
        verify_profile_range(*embed.prefill, 0, "media_mask", {1, 1}, {chunk, 1});
        verify_profile_range(*embed.prefill, 0, "media_vectors", {1, hidden}, {chunk, hidden});
        verify_profile_range(*embed.prefill, 1, "token_ids", {1}, {1});
        verify_profile_range(*embed.prefill, 1, "media_mask", {1, 1}, {1, 1});
        verify_profile_range(*embed.prefill, 1, "media_vectors", {1, hidden}, {1, hidden});

        message_pass = load_dual("message_pass.plan");
        verify_binding(*message_pass.prefill, "prev_block_states", true, DType::kBFloat16,
                       {tok_dim, n_prev_blocks, hidden});
        verify_binding(*message_pass.prefill, "prev_hidden_states", true, DType::kBFloat16,
                       {tok_dim, hidden});
        verify_dual_out(message_pass, "messages", DType::kFloat32, {out_pre, n_loop, 4, hidden},
                        {out_dec, n_loop, 4, hidden});
        if (message_pass.prefill->input_info().size() != 2U ||
            message_pass.prefill->output_info().size() != 1U ||
            message_pass.decode->input_info().size() != 2U ||
            message_pass.decode->output_info().size() != 1U)
            throw std::invalid_argument(
                "Inkling2-Loop message_pass engine has unexpected binding count");
        verify_profile_range(*message_pass.prefill, 0, "prev_block_states",
                             {1, n_prev_blocks, hidden}, {chunk, n_prev_blocks, hidden});
        verify_profile_range(*message_pass.prefill, 0, "prev_hidden_states", {1, hidden},
                             {chunk, hidden});
        verify_profile_range(*message_pass.prefill, 1, "prev_block_states",
                             {1, n_prev_blocks, hidden}, {1, n_prev_blocks, hidden});
        verify_profile_range(*message_pass.prefill, 1, "prev_hidden_states", {1, hidden},
                             {1, hidden});

        layer_attn.reserve(static_cast<std::size_t>(num_layers));
        layer_post.reserve(static_cast<std::size_t>(num_layers));
        for (std::int32_t i = 0; i < num_layers; ++i) {
            auto attn = load_dual("layer." + std::to_string(i) + ".attn.plan");
            const bool sliding = is_sliding[static_cast<std::size_t>(i)];
            const std::int32_t kvh = sliding ? swa_num_kv_heads : num_kv_heads;
            const std::int32_t hd = sliding ? swa_head_dim : head_dim;
            const std::int32_t kv_dim = kvh * hd;
            const std::int32_t b_in = (i + block_size - 1) / block_size;
            const std::int32_t max_p =
                std::max(1, sliding ? std::min(capacity - 1, sliding_window - 1) : (capacity - 1));
            const std::int64_t past_dim = (max_p > 1) ? -1 : -2;
            const std::int64_t kv_tot_dim = (max_p + chunk > 2) ? -1 : -2;
            verify_binding(*attn.prefill, "hidden_states", true, DType::kBFloat16,
                           {tok_dim, hidden});
            if (b_in > 0)
                verify_binding(*attn.prefill, "block_states", true, DType::kBFloat16,
                               {tok_dim, b_in, hidden});
            verify_binding(*attn.prefill, "position_ids", true, DType::kInt32, {tok_dim});
            verify_binding(*attn.prefill, "past_key", true, DType::kBFloat16, {kvh, past_dim, hd});
            verify_binding(*attn.prefill, "past_value", true, DType::kBFloat16,
                           {kvh, past_dim, hd});
            verify_binding(*attn.prefill, "attention_mask", true, DType::kFloat32,
                           {tok_dim, kv_tot_dim});
            verify_binding(*attn.prefill, "relative_distance", true, DType::kInt32,
                           {tok_dim, kv_tot_dim});
            verify_binding(*attn.prefill, "k_conv_state", true, DType::kFloat32,
                           {sconv_k - 1, kv_dim});
            verify_binding(*attn.prefill, "v_conv_state", true, DType::kFloat32,
                           {sconv_k - 1, kv_dim});
            verify_binding(*attn.prefill, "post_attn_conv_state", true, DType::kFloat32,
                           {conv_k - 1, hidden});
            if (i >= loop_start && i < loop_end) {
                verify_binding(*attn.prefill, "messages", true, DType::kFloat32,
                               {tok_dim, 4, hidden});
                verify_binding(*attn.prefill, "has_message", true, DType::kFloat32, {1});
            }
            verify_dual_out(attn, "mlp_tokens", DType::kBFloat16, {out_pre, hidden},
                            {out_dec, hidden});
            verify_dual_out(attn, "topk_indices", DType::kInt32, {out_pre, top_k},
                            {out_dec, top_k});
            verify_dual_out(attn, "topk_weights", DType::kFloat32, {out_pre, top_k},
                            {out_dec, top_k});
            verify_dual_out(attn, "residual", DType::kFloat32, {out_pre, hidden},
                            {out_dec, hidden});
            verify_dual_out(attn, "new_key", DType::kBFloat16, {kvh, out_pre, hd},
                            {kvh, out_dec, hd});
            verify_dual_out(attn, "new_value", DType::kBFloat16, {kvh, out_pre, hd},
                            {kvh, out_dec, hd});
            verify_dual_out(attn, "new_k_conv_state", DType::kFloat32, {sconv_k - 1, kv_dim},
                            {sconv_k - 1, kv_dim});
            verify_dual_out(attn, "new_v_conv_state", DType::kFloat32, {sconv_k - 1, kv_dim},
                            {sconv_k - 1, kv_dim});
            verify_dual_out(attn, "new_post_attn_conv_state", DType::kFloat32, {conv_k - 1, hidden},
                            {conv_k - 1, hidden});
            const std::size_t expected_attn_inputs =
                9U + (b_in > 0 ? 1U : 0U) + ((i >= loop_start && i < loop_end) ? 2U : 0U);
            if (attn.prefill->input_info().size() != expected_attn_inputs ||
                attn.prefill->output_info().size() != 9U ||
                attn.decode->input_info().size() != expected_attn_inputs ||
                attn.decode->output_info().size() != 9U)
                throw std::invalid_argument(
                    "Inkling2-Loop layer attn engine has unexpected binding count");
            for (int prof = 0; prof < 2; ++prof) {
                const std::int32_t tmax = (prof == 0) ? chunk : 1;
                verify_profile_range(*attn.prefill, prof, "hidden_states", {1, hidden},
                                     {tmax, hidden});
                if (b_in > 0)
                    verify_profile_range(*attn.prefill, prof, "block_states", {1, b_in, hidden},
                                         {tmax, b_in, hidden});
                verify_profile_range(*attn.prefill, prof, "position_ids", {1}, {tmax});
                verify_profile_range(*attn.prefill, prof, "past_key", {kvh, 1, hd},
                                     {kvh, max_p, hd});
                verify_profile_range(*attn.prefill, prof, "past_value", {kvh, 1, hd},
                                     {kvh, max_p, hd});
                verify_profile_range(*attn.prefill, prof, "attention_mask", {1, 2},
                                     {tmax, max_p + tmax});
                verify_profile_range(*attn.prefill, prof, "relative_distance", {1, 2},
                                     {tmax, max_p + tmax});
                if (i >= loop_start && i < loop_end) {
                    verify_profile_range(*attn.prefill, prof, "messages", {1, 4, hidden},
                                         {tmax, 4, hidden});
                }
            }
            layer_attn.push_back(std::move(attn));

            auto post = load_dual("layer." + std::to_string(i) + ".post.plan");
            verify_binding(*post.prefill, "expert_outputs", true, DType::kBFloat16,
                           {tok_dim, top_k, hidden});
            verify_binding(*post.prefill, "topk_weights", true, DType::kFloat32, {tok_dim, top_k});
            verify_binding(*post.prefill, "residual", true, DType::kFloat32, {tok_dim, hidden});
            verify_binding(*post.prefill, "post_mlp_conv_state", true, DType::kFloat32,
                           {conv_k - 1, hidden});
            verify_dual_out(post, "hidden_states", DType::kBFloat16, {out_pre, hidden},
                            {out_dec, hidden});
            verify_dual_out(post, "new_post_mlp_conv_state", DType::kFloat32, {conv_k - 1, hidden},
                            {conv_k - 1, hidden});
            if (post.prefill->input_info().size() != 4U ||
                post.prefill->output_info().size() != 2U ||
                post.decode->input_info().size() != 4U || post.decode->output_info().size() != 2U)
                throw std::invalid_argument(
                    "Inkling2-Loop layer post engine has unexpected binding count");
            for (int prof = 0; prof < 2; ++prof) {
                const std::int32_t tmax = (prof == 0) ? chunk : 1;
                verify_profile_range(*post.prefill, prof, "expert_outputs", {1, top_k, hidden},
                                     {tmax, top_k, hidden});
                verify_profile_range(*post.prefill, prof, "topk_weights", {1, top_k},
                                     {tmax, top_k});
                verify_profile_range(*post.prefill, prof, "residual", {1, hidden}, {tmax, hidden});
            }
            layer_post.push_back(std::move(post));
        }
        if (has_nvfp4) {
            expert_nvfp4 =
                std::make_unique<BackendDualProfileModules>(load_dual("expert_nvfp4.plan"));
            verify_binding(*expert_nvfp4->prefill, "tokens", true, DType::kBFloat16,
                           {tok_dim, hidden});
            verify_binding(*expert_nvfp4->prefill, "w13_packed", true, DType::kInt8,
                           {2 * moe_inter, hidden / 2});
            verify_binding(*expert_nvfp4->prefill, "w13_scale", true, DType::kFloat8E4M3,
                           {2 * moe_inter, hidden / 16});
            verify_binding(*expert_nvfp4->prefill, "w13_factor", true, DType::kFloat32, {1});
            verify_binding(*expert_nvfp4->prefill, "w2_packed", true, DType::kInt8,
                           {hidden, moe_inter / 2});
            verify_binding(*expert_nvfp4->prefill, "w2_scale", true, DType::kFloat8E4M3,
                           {hidden, moe_inter / 16});
            verify_binding(*expert_nvfp4->prefill, "w2_factor", true, DType::kFloat32, {1});
            verify_dual_out(*expert_nvfp4, "result", DType::kBFloat16, {out_pre, hidden},
                            {out_dec, hidden});
            if (expert_nvfp4->prefill->input_info().size() != 7U ||
                expert_nvfp4->prefill->output_info().size() != 1U ||
                expert_nvfp4->decode->input_info().size() != 7U ||
                expert_nvfp4->decode->output_info().size() != 1U)
                throw std::invalid_argument(
                    "Inkling2-Loop NVFP4 expert engine has unexpected binding count");
            for (int prof = 0; prof < 2; ++prof) {
                const std::int32_t tmax = (prof == 0) ? chunk : 1;
                verify_profile_range(*expert_nvfp4->prefill, prof, "tokens", {1, hidden},
                                     {tmax, hidden});
            }
        }
        if (has_mxfp8) {
            expert_mxfp8 =
                std::make_unique<BackendDualProfileModules>(load_dual("expert_mxfp8.plan"));
            verify_binding(*expert_mxfp8->prefill, "tokens", true, DType::kBFloat16,
                           {tok_dim, hidden});
            verify_binding(*expert_mxfp8->prefill, "w13_fp8", true, DType::kFloat8E4M3,
                           {2 * moe_inter, hidden});
            verify_binding(*expert_mxfp8->prefill, "w13_scale", true, DType::kInt8,
                           {2 * moe_inter, hidden / 32});
            verify_binding(*expert_mxfp8->prefill, "w2_fp8", true, DType::kFloat8E4M3,
                           {hidden, moe_inter});
            verify_binding(*expert_mxfp8->prefill, "w2_scale", true, DType::kInt8,
                           {hidden, moe_inter / 32});
            verify_dual_out(*expert_mxfp8, "result", DType::kBFloat16, {out_pre, hidden},
                            {out_dec, hidden});
            if (expert_mxfp8->prefill->input_info().size() != 5U ||
                expert_mxfp8->prefill->output_info().size() != 1U ||
                expert_mxfp8->decode->input_info().size() != 5U ||
                expert_mxfp8->decode->output_info().size() != 1U)
                throw std::invalid_argument(
                    "Inkling2-Loop MXFP8 expert engine has unexpected binding count");
            for (int prof = 0; prof < 2; ++prof) {
                const std::int32_t tmax = (prof == 0) ? chunk : 1;
                verify_profile_range(*expert_mxfp8->prefill, prof, "tokens", {1, hidden},
                                     {tmax, hidden});
            }
        }

        const auto head_plan = reader.read_section("head.plan");
        head = backend.create_module(head_plan.data(), head_plan.size(), {});
        if (!head)
            throw std::invalid_argument("Inkling2-Loop head engine is null");
        const std::int32_t b_final = (num_layers + block_size - 1) / block_size;
        verify_binding(*head, "block_states", true, DType::kBFloat16, {1, b_final, hidden});
        verify_binding(*head, "hidden_states", true, DType::kBFloat16, {1, hidden});
        verify_binding(*head, "logits", false, DType::kFloat32, {1, unpadded_vocab});
        if (head->input_info().size() != 2U || head->output_info().size() != 1U)
            throw std::invalid_argument("Inkling2-Loop head engine has unexpected binding count");

        reset();
    }

    void reset() {
        seq_pos = 0;
        const std::int32_t n_loop = loop_end - loop_start;
        const std::int32_t total_slots = num_layers + (loop_passes - 1) * n_loop;
        caches.resize(static_cast<std::size_t>(total_slots));
        auto init_slot = [&](std::int32_t slot, std::int32_t layer_idx) {
            const bool sliding = is_sliding[static_cast<std::size_t>(layer_idx)];
            const std::int32_t kvh = sliding ? swa_num_kv_heads : num_kv_heads;
            const std::int32_t hd = sliding ? swa_head_dim : head_dim;
            const std::int32_t max_p =
                sliding ? std::min(capacity - 1, sliding_window - 1) : (capacity - 1);
            caches[static_cast<std::size_t>(slot)].init(sliding, kvh, hd, std::max(1, max_p),
                                                        sconv_k, conv_k, hidden);
        };
        for (std::int32_t i = 0; i < num_layers; ++i)
            init_slot(i, i);
        for (std::int32_t pass = 1; pass < loop_passes; ++pass) {
            for (std::int32_t j = 0; j < n_loop; ++j) {
                const std::int32_t slot = num_layers + (pass - 1) * n_loop + j;
                init_slot(slot, loop_start + j);
            }
        }
    }

    const std::vector<char>& get_expert_record(std::int32_t layer_idx, std::int32_t expert_id) {
        const std::uint32_t key =
            (static_cast<std::uint32_t>(layer_idx) << 16U) | static_cast<std::uint32_t>(expert_id);
        return expert_cache.get_or_load(key, [&]() {
            const ExpertFormat fmt = expert_formats[static_cast<std::size_t>(layer_idx)];
            const std::uint64_t rec_len = static_cast<std::uint64_t>(
                fmt == ExpertFormat::kNvfp4 ? nvfp4_rec_bytes : mxfp8_rec_bytes);
            const std::uint64_t offset = static_cast<std::uint64_t>(expert_id) * rec_len;
            auto rec =
                reader.read_section_range("experts." + std::to_string(layer_idx), offset, rec_len);
            const ExpertGeometry geom{hidden, moe_inter, num_experts, top_k, fmt};
            validate_expert_record(rec, geom, expert_id);
            return rec;
        });
    }

    std::vector<std::uint16_t> run_layer(std::int32_t layer_idx, std::int32_t cache_slot,
                                         const std::vector<std::uint16_t>& hidden_in,
                                         const std::vector<std::uint16_t>& block_states,
                                         std::int32_t b_in,
                                         const std::vector<std::int32_t>& pos_ids,
                                         const float* layer_msg_or_null, bool is_decode) {
        const auto t_len = static_cast<std::int32_t>(pos_ids.size());
        auto& slot = caches[static_cast<std::size_t>(cache_slot)];
        const bool sliding = slot.is_sliding;
        const std::int32_t kvh = slot.kv_heads;
        const std::int32_t hd = slot.head_dim;
        const std::int32_t kv_dim = kvh * hd;

        // When cur_len == 0, supply 1 masked dummy past slot so TRT dynamic dim P >= 1 always.
        const bool has_dummy = (slot.cur_len == 0);
        const std::int32_t p_len = has_dummy ? 1 : slot.cur_len;
        const std::int32_t kv_len = p_len + t_len;
        std::vector<std::uint16_t> dummy_kv;
        if (has_dummy)
            dummy_kv.assign(static_cast<std::size_t>(kvh) * static_cast<std::size_t>(hd), 0U);
        void* past_k_ptr =
            has_dummy ? static_cast<void*>(dummy_kv.data()) : static_cast<void*>(slot.key.data());
        void* past_v_ptr =
            has_dummy ? static_cast<void*>(dummy_kv.data()) : static_cast<void*>(slot.value.data());

        // Build causal/sliding attention_mask (T, P+T) and relative_distance (T, P+T).
        auto mask_spec = build_attention_mask_and_distance(seq_pos, slot.cur_len, pos_ids, sliding,
                                                           sliding_window);
        auto& attn_mask = mask_spec.mask;
        auto& rel_dist = mask_spec.rel_dist;

        TensorMap attn_in;
        attn_in.emplace("hidden_states", Tensor{const_cast<std::uint16_t*>(hidden_in.data()),
                                                {t_len, hidden},
                                                DType::kBFloat16});
        if (b_in > 0) {
            attn_in.emplace("block_states", Tensor{const_cast<std::uint16_t*>(block_states.data()),
                                                   {t_len, b_in, hidden},
                                                   DType::kBFloat16});
        }
        attn_in.emplace("position_ids",
                        Tensor{const_cast<std::int32_t*>(pos_ids.data()), {t_len}, DType::kInt32});
        attn_in.emplace("past_key", Tensor{past_k_ptr, {kvh, p_len, hd}, DType::kBFloat16});
        attn_in.emplace("past_value", Tensor{past_v_ptr, {kvh, p_len, hd}, DType::kBFloat16});
        attn_in.emplace("attention_mask",
                        Tensor{attn_mask.data(), {t_len, kv_len}, DType::kFloat32});
        attn_in.emplace("relative_distance",
                        Tensor{rel_dist.data(), {t_len, kv_len}, DType::kInt32});
        attn_in.emplace("k_conv_state",
                        Tensor{slot.k_conv.data(), {sconv_k - 1, kv_dim}, DType::kFloat32});
        attn_in.emplace("v_conv_state",
                        Tensor{slot.v_conv.data(), {sconv_k - 1, kv_dim}, DType::kFloat32});
        attn_in.emplace("post_attn_conv_state",
                        Tensor{slot.post_attn_conv.data(), {conv_k - 1, hidden}, DType::kFloat32});

        std::vector<float> zero_msg;
        float has_msg_val = (layer_msg_or_null != nullptr) ? 1.0F : 0.0F;
        if (layer_idx >= loop_start && layer_idx < loop_end) {
            float* msg_ptr = const_cast<float*>(layer_msg_or_null);
            if (!msg_ptr) {
                zero_msg.assign(
                    static_cast<std::size_t>(t_len) * 4U * static_cast<std::size_t>(hidden), 0.0F);
                msg_ptr = zero_msg.data();
            }
            attn_in.emplace("messages", Tensor{msg_ptr, {t_len, 4, hidden}, DType::kFloat32});
            attn_in.emplace("has_message", Tensor{&has_msg_val, {1}, DType::kFloat32});
        }

        auto& attn_mod = *(is_decode ? layer_attn[static_cast<std::size_t>(layer_idx)].decode
                                     : layer_attn[static_cast<std::size_t>(layer_idx)].prefill);
        const auto attn_out = attn_mod.forward(attn_in);

        const auto mlp_tokens =
            save_checked(attn_out.at("mlp_tokens"), DType::kBFloat16, {t_len, hidden});
        const auto topk_indices =
            save_checked(attn_out.at("topk_indices"), DType::kInt32, {t_len, top_k});
        const auto topk_weights =
            save_checked(attn_out.at("topk_weights"), DType::kFloat32, {t_len, top_k});
        const auto residual =
            save_checked(attn_out.at("residual"), DType::kFloat32, {t_len, hidden});
        const auto new_k = save_checked(attn_out.at("new_key"), DType::kBFloat16, {kvh, t_len, hd});
        const auto new_v =
            save_checked(attn_out.at("new_value"), DType::kBFloat16, {kvh, t_len, hd});
        const auto new_kc =
            save_checked(attn_out.at("new_k_conv_state"), DType::kFloat32, {sconv_k - 1, kv_dim});
        const auto new_vc =
            save_checked(attn_out.at("new_v_conv_state"), DType::kFloat32, {sconv_k - 1, kv_dim});
        const auto new_pac = save_checked(attn_out.at("new_post_attn_conv_state"), DType::kFloat32,
                                          {conv_k - 1, hidden});

        slot.append_kv(reinterpret_cast<const std::uint16_t*>(new_k.bytes.data()),
                       reinterpret_cast<const std::uint16_t*>(new_v.bytes.data()), t_len);
        std::memcpy(slot.k_conv.data(), new_kc.bytes.data(), new_kc.bytes.size());
        std::memcpy(slot.v_conv.data(), new_vc.bytes.data(), new_vc.bytes.size());
        std::memcpy(slot.post_attn_conv.data(), new_pac.bytes.data(), new_pac.bytes.size());

        // Execute routed MoE experts.
        const ExpertFormat fmt = expert_formats[static_cast<std::size_t>(layer_idx)];
        auto& exp_pair = (fmt == ExpertFormat::kNvfp4) ? *expert_nvfp4 : *expert_mxfp8;
        auto& exp_mod = *(is_decode ? exp_pair.decode : exp_pair.prefill);
        const ExpertGeometry geom{hidden, moe_inter, num_experts, top_k, fmt};
        auto expert_out = run_experts(
            exp_mod, geom, mlp_tokens.view(), topk_indices.view(),
            [&](std::int32_t eid) -> const std::vector<char>& {
                return get_expert_record(layer_idx, eid);
            },
            /*prevalidated=*/true);

        // Post-MLP combine + short conv + residual.
        TensorMap post_in;
        post_in.emplace("expert_outputs",
                        Tensor{expert_out.data(), {t_len, top_k, hidden}, DType::kBFloat16});
        post_in.emplace("topk_weights", topk_weights.view());
        post_in.emplace("residual", residual.view());
        post_in.emplace("post_mlp_conv_state",
                        Tensor{slot.post_mlp_conv.data(), {conv_k - 1, hidden}, DType::kFloat32});
        auto& post_mod = *(is_decode ? layer_post[static_cast<std::size_t>(layer_idx)].decode
                                     : layer_post[static_cast<std::size_t>(layer_idx)].prefill);
        const auto post_out = post_mod.forward(post_in);

        const auto h_next =
            save_checked(post_out.at("hidden_states"), DType::kBFloat16, {t_len, hidden});
        const auto new_pmc = save_checked(post_out.at("new_post_mlp_conv_state"), DType::kFloat32,
                                          {conv_k - 1, hidden});
        std::memcpy(slot.post_mlp_conv.data(), new_pmc.bytes.data(), new_pmc.bytes.size());

        std::vector<std::uint16_t> out_vec(static_cast<std::size_t>(t_len) *
                                           static_cast<std::size_t>(hidden));
        std::memcpy(out_vec.data(), h_next.bytes.data(), h_next.bytes.size());
        return out_vec;
    }
};

AttentionMaskSpec build_attention_mask_and_distance(std::int32_t seq_pos, std::int32_t cur_len,
                                                    const std::vector<std::int32_t>& pos_ids,
                                                    bool is_sliding, std::int32_t sliding_window) {
    const auto t_len = static_cast<std::int32_t>(pos_ids.size());
    const bool has_dummy = (cur_len == 0);
    const std::int32_t p_len = has_dummy ? 1 : cur_len;
    const std::int32_t kv_len = p_len + t_len;
    AttentionMaskSpec out;
    out.mask.assign(static_cast<std::size_t>(t_len) * static_cast<std::size_t>(kv_len), kMaskNeg);
    out.rel_dist.assign(static_cast<std::size_t>(t_len) * static_cast<std::size_t>(kv_len), -1);
    const std::int32_t past_start_pos = seq_pos - cur_len;
    for (std::int32_t qi = 0; qi < t_len; ++qi) {
        const std::int32_t q_pos = pos_ids[static_cast<std::size_t>(qi)];
        for (std::int32_t ki = 0; ki < kv_len; ++ki) {
            const auto idx = static_cast<std::size_t>(qi) * static_cast<std::size_t>(kv_len) +
                             static_cast<std::size_t>(ki);
            if (has_dummy && ki == 0) {
                out.mask[idx] = kMaskNeg;
                out.rel_dist[idx] = -1;
                continue;
            }
            const std::int32_t k_pos = (ki < p_len) ? (past_start_pos + ki)
                                                    : pos_ids[static_cast<std::size_t>(ki - p_len)];
            const std::int32_t dist = q_pos - k_pos;
            out.rel_dist[idx] = dist;
            const bool visible = (dist >= 0) && (!is_sliding || dist < sliding_window);
            out.mask[idx] = visible ? 0.0F : kMaskNeg;
        }
    }
    return out;
}

void append_and_trim_kv_cache(std::vector<std::uint16_t>& key, std::vector<std::uint16_t>& value,
                              std::int32_t& cur_len, bool is_sliding, std::int32_t kv_heads,
                              std::int32_t head_dim, std::int32_t max_past,
                              const std::uint16_t* new_k, const std::uint16_t* new_v,
                              std::int32_t t_len) {
    const std::int32_t total = cur_len + t_len;
    const std::int32_t keep = is_sliding ? std::min(total, max_past) : total;
    const std::int32_t drop = total - keep;
    const auto hd = static_cast<std::size_t>(head_dim);
    const auto kvh = static_cast<std::size_t>(kv_heads);

    std::vector<std::uint16_t> next_k(kvh * static_cast<std::size_t>(keep) * hd);
    std::vector<std::uint16_t> next_v(kvh * static_cast<std::size_t>(keep) * hd);
    for (std::size_t h_idx = 0; h_idx < kvh; ++h_idx) {
        std::uint16_t* dk = next_k.data() + h_idx * static_cast<std::size_t>(keep) * hd;
        std::uint16_t* dv = next_v.data() + h_idx * static_cast<std::size_t>(keep) * hd;
        std::int32_t written = 0;
        if (drop < cur_len) {
            const std::int32_t from_old = cur_len - drop;
            const std::size_t old_off =
                (h_idx * static_cast<std::size_t>(cur_len) + static_cast<std::size_t>(drop)) * hd;
            std::memcpy(dk, key.data() + old_off,
                        static_cast<std::size_t>(from_old) * hd * sizeof(std::uint16_t));
            std::memcpy(dv, value.data() + old_off,
                        static_cast<std::size_t>(from_old) * hd * sizeof(std::uint16_t));
            written = from_old;
        }
        const std::int32_t new_start = std::max<std::int32_t>(0, drop - cur_len);
        const std::int32_t from_new = t_len - new_start;
        if (from_new > 0) {
            const std::size_t new_off =
                (h_idx * static_cast<std::size_t>(t_len) + static_cast<std::size_t>(new_start)) *
                hd;
            std::memcpy(dk + static_cast<std::size_t>(written) * hd, new_k + new_off,
                        static_cast<std::size_t>(from_new) * hd * sizeof(std::uint16_t));
            std::memcpy(dv + static_cast<std::size_t>(written) * hd, new_v + new_off,
                        static_cast<std::size_t>(from_new) * hd * sizeof(std::uint16_t));
        }
    }
    key.swap(next_k);
    value.swap(next_v);
    cur_len = keep;
}

void validate_decoder_binding_shape(const ITrtModule& mod, const char* name, bool is_input,
                                    DType expected_dtype,
                                    const std::vector<std::int64_t>& expected_shape) {
    const bool present = is_input ? mod.has_input(name) : mod.has_output(name);
    if (!present || mod.tensor_dtype(name) != expected_dtype)
        throw std::invalid_argument(std::string("Invalid Inkling2-Loop engine binding: ") + name);
    const auto shape = mod.tensor_shape(name);
    if (shape.size() != expected_shape.size())
        throw std::invalid_argument(std::string("Unexpected Inkling2-Loop binding rank: ") + name);
    bool needs_dynamic = false;
    for (std::size_t i = 0; i < expected_shape.size(); ++i) {
        const std::int64_t want = expected_shape[i];
        const std::int64_t got = shape[i];
        if (want >= 0) {
            if (got != want)
                throw std::invalid_argument(
                    std::string("Unexpected Inkling2-Loop binding shape: ") + name);
        } else if (is_input) {
            if (want == -1) {
                needs_dynamic = true;
                if (got != -1 && got < 1)
                    throw std::invalid_argument(
                        std::string("Expected dynamic Inkling2-Loop binding axis: ") + name);
            } else if (want == -2) {
                if (got != -1 && got < 1)
                    throw std::invalid_argument(
                        std::string("Unexpected singleton Inkling2-Loop binding axis: ") + name);
            } else {
                throw std::invalid_argument(
                    std::string("Invalid Inkling2-Loop input shape spec: ") + name);
            }
        } else {
            const std::int64_t expected_max = -want;
            if (got != -1 && got != expected_max)
                throw std::invalid_argument(
                    std::string("Unexpected Inkling2-Loop output profile shape: ") + name);
        }
    }
    if (is_input && needs_dynamic && !mod.input_is_dynamic(name))
        throw std::invalid_argument(std::string("Expected dynamic Inkling2-Loop binding axis: ") +
                                    name);
}

void validate_profile_pair_ready(const ITrtModule& prefill, const ITrtModule& decode,
                                 const char* name) {
    if (!prefill.ok() || !decode.ok())
        throw std::runtime_error(std::string("Inkling2-Loop engine pair is unusable: ") + name);
}

NativeDecoder::NativeDecoder(IBackend& backend, const BundleReader& reader,
                             const nlohmann::json& decoder_meta)
    : impl_(std::make_unique<Impl>(backend, reader, decoder_meta)) {}

NativeDecoder::~NativeDecoder() = default;

void NativeDecoder::reset() {
    impl_->reset();
}

std::int32_t NativeDecoder::max_chunk() const noexcept {
    return impl_->chunk;
}

std::int32_t NativeDecoder::capacity() const noexcept {
    return impl_->capacity;
}

std::int32_t NativeDecoder::hidden_size() const noexcept {
    return impl_->hidden;
}

std::int32_t NativeDecoder::unpadded_vocab_size() const noexcept {
    return impl_->unpadded_vocab;
}

std::vector<float> NativeDecoder::forward(const std::vector<std::int32_t>& token_ids,
                                          const std::vector<std::uint8_t>& media_mask,
                                          const std::vector<std::uint16_t>& media_vectors,
                                          bool need_logits) {
    auto& d = *impl_;
    const auto t_len = static_cast<std::int32_t>(token_ids.size());
    if (t_len <= 0 || t_len > d.chunk)
        throw std::invalid_argument("Inkling2-Loop decoder chunk size out of range");
    if (d.seq_pos + t_len > d.capacity)
        throw std::invalid_argument("Inkling2-Loop sequence exceeds bundle capacity");

    validate_profile_pair_ready(*d.embed.prefill, *d.embed.decode, "embed");
    validate_profile_pair_ready(*d.message_pass.prefill, *d.message_pass.decode, "message_pass");
    for (std::size_t i = 0; i < d.layer_attn.size(); ++i) {
        validate_profile_pair_ready(*d.layer_attn[i].prefill, *d.layer_attn[i].decode,
                                    "layer.attn");
        validate_profile_pair_ready(*d.layer_post[i].prefill, *d.layer_post[i].decode,
                                    "layer.post");
    }
    if (d.expert_nvfp4)
        validate_profile_pair_ready(*d.expert_nvfp4->prefill, *d.expert_nvfp4->decode,
                                    "expert_nvfp4");
    if (d.expert_mxfp8)
        validate_profile_pair_ready(*d.expert_mxfp8->prefill, *d.expert_mxfp8->decode,
                                    "expert_mxfp8");
    if (!d.head->ok())
        throw std::runtime_error("Inkling2-Loop engine is unusable: head");

    const bool is_decode = (t_len == 1 && d.seq_pos > 0);
    std::vector<std::int32_t> pos_ids(static_cast<std::size_t>(t_len));
    for (std::int32_t i = 0; i < t_len; ++i)
        pos_ids[static_cast<std::size_t>(i)] = d.seq_pos + i;

    std::vector<std::int32_t> mask_i32(static_cast<std::size_t>(t_len), 0);
    std::vector<std::uint16_t> media_buf(
        static_cast<std::size_t>(t_len) * static_cast<std::size_t>(d.hidden), 0U);
    if (!media_mask.empty()) {
        if (media_mask.size() != token_ids.size())
            throw std::invalid_argument("Inkling2-Loop media_mask size mismatch");
        std::size_t mv_idx = 0;
        const auto h_u = static_cast<std::size_t>(d.hidden);
        for (std::size_t i = 0; i < token_ids.size(); ++i) {
            if (media_mask[i] != 0) {
                mask_i32[i] = 1;
                if (mv_idx + h_u > media_vectors.size())
                    throw std::invalid_argument("Inkling2-Loop media_vectors underflow");
                std::memcpy(media_buf.data() + i * h_u, media_vectors.data() + mv_idx,
                            h_u * sizeof(std::uint16_t));
                mv_idx += h_u;
            }
        }
        if (mv_idx != media_vectors.size())
            throw std::invalid_argument("Inkling2-Loop unconsumed media_vectors");
    }

    // 1. Token embedding + embed_norm + visual feature substitution.
    TensorMap emb_in;
    emb_in.emplace("token_ids",
                   Tensor{const_cast<std::int32_t*>(token_ids.data()), {t_len}, DType::kInt32});
    emb_in.emplace("media_mask", Tensor{mask_i32.data(), {t_len, 1}, DType::kInt32});
    emb_in.emplace("media_vectors", Tensor{media_buf.data(), {t_len, d.hidden}, DType::kBFloat16});
    auto& emb_mod = *(is_decode ? d.embed.decode : d.embed.prefill);
    const auto emb_out = emb_mod.forward(emb_in);
    const auto emb_saved =
        save_checked(emb_out.at("hidden_states"), DType::kBFloat16, {t_len, d.hidden});
    std::vector<std::uint16_t> hidden(static_cast<std::size_t>(t_len) *
                                      static_cast<std::size_t>(d.hidden));
    std::memcpy(hidden.data(), emb_saved.bytes.data(), emb_saved.bytes.size());

    std::vector<std::uint16_t> block_states;
    std::int32_t b_cur = 0;

    // 2. Pre-loop layers [0, loop_start).
    for (std::int32_t i = 0; i < d.loop_start; ++i) {
        auto next_h = d.run_layer(i, i, hidden, block_states, b_cur, pos_ids, nullptr, is_decode);
        if (i % d.block_size == 0) {
            block_states = append_block_state(block_states, b_cur, hidden.data(), t_len, d.hidden);
            ++b_cur;
        }
        hidden = std::move(next_h);
    }

    const auto pre_loop_hidden = hidden;
    const auto pre_loop_blocks = block_states;
    const std::int32_t num_pre_loop_blocks = b_cur;
    const std::int32_t n_loop = d.loop_end - d.loop_start;

    // 3. First loop pass [loop_start, loop_end) without messages.
    for (std::int32_t i = d.loop_start; i < d.loop_end; ++i) {
        auto next_h = d.run_layer(i, i, hidden, block_states, b_cur, pos_ids, nullptr, is_decode);
        if (i % d.block_size == 0) {
            block_states = append_block_state(block_states, b_cur, hidden.data(), t_len, d.hidden);
            ++b_cur;
        }
        hidden = std::move(next_h);
    }

    // 4. Subsequent loop passes [1, loop_passes) with cross-pass messages and dedicated cache
    // slots.
    const std::int32_t n_prev_blocks = n_loop / d.block_size - 1;
    for (std::int32_t pass = 1; pass < d.loop_passes; ++pass) {
        auto prev_blocks =
            slice_block_states(block_states, b_cur, num_pre_loop_blocks + 1, t_len, d.hidden);
        auto prev_hidden = hidden;

        TensorMap msg_in;
        msg_in.emplace(
            "prev_block_states",
            Tensor{prev_blocks.data(), {t_len, n_prev_blocks, d.hidden}, DType::kBFloat16});
        msg_in.emplace("prev_hidden_states",
                       Tensor{prev_hidden.data(), {t_len, d.hidden}, DType::kBFloat16});
        auto& msg_mod = *(is_decode ? d.message_pass.decode : d.message_pass.prefill);
        const auto msg_out = msg_mod.forward(msg_in);
        const auto msg_saved =
            save_checked(msg_out.at("messages"), DType::kFloat32, {t_len, n_loop, 4, d.hidden});
        const auto* all_msgs = reinterpret_cast<const float*>(msg_saved.bytes.data());

        // Restart from pre-loop state.
        hidden = pre_loop_hidden;
        block_states = pre_loop_blocks;
        b_cur = num_pre_loop_blocks;

        for (std::int32_t j = 0; j < n_loop; ++j) {
            const std::int32_t layer_idx = d.loop_start + j;
            const std::int32_t cache_slot = d.num_layers + (pass - 1) * n_loop + j;

            // Gather per-layer message slice (T, 4, H) from (T, n_loop, 4, H).
            const auto stride_4h = static_cast<std::size_t>(4) * static_cast<std::size_t>(d.hidden);
            std::vector<float> layer_msg(static_cast<std::size_t>(t_len) * stride_4h);
            for (std::int32_t t = 0; t < t_len; ++t) {
                const std::size_t src_off =
                    (static_cast<std::size_t>(t) * static_cast<std::size_t>(n_loop) +
                     static_cast<std::size_t>(j)) *
                    stride_4h;
                std::memcpy(layer_msg.data() + static_cast<std::size_t>(t) * stride_4h,
                            all_msgs + src_off, stride_4h * sizeof(float));
            }

            auto next_h = d.run_layer(layer_idx, cache_slot, hidden, block_states, b_cur, pos_ids,
                                      layer_msg.data(), is_decode);
            if (layer_idx % d.block_size == 0) {
                block_states =
                    append_block_state(block_states, b_cur, hidden.data(), t_len, d.hidden);
                ++b_cur;
            }
            hidden = std::move(next_h);
        }
    }

    // 5. Post-loop layers [loop_end, num_layers).
    for (std::int32_t i = d.loop_end; i < d.num_layers; ++i) {
        auto next_h = d.run_layer(i, i, hidden, block_states, b_cur, pos_ids, nullptr, is_decode);
        if (i % d.block_size == 0) {
            block_states = append_block_state(block_states, b_cur, hidden.data(), t_len, d.hidden);
            ++b_cur;
        }
        hidden = std::move(next_h);
    }

    d.seq_pos += t_len;
    if (!need_logits)
        return {};

    // 6. Final attention residual -> RMSNorm -> unpadded LM head -> softcap on the last token.
    const auto last_t = static_cast<std::size_t>(t_len - 1);
    const auto h_u = static_cast<std::size_t>(d.hidden);
    const auto b_u = static_cast<std::size_t>(b_cur);
    std::vector<std::uint16_t> last_blocks(b_u * h_u);
    std::vector<std::uint16_t> last_hidden(h_u);
    std::memcpy(last_blocks.data(), block_states.data() + last_t * b_u * h_u,
                b_u * h_u * sizeof(std::uint16_t));
    std::memcpy(last_hidden.data(), hidden.data() + last_t * h_u, h_u * sizeof(std::uint16_t));

    TensorMap head_in;
    head_in.emplace("block_states",
                    Tensor{last_blocks.data(), {1, b_cur, d.hidden}, DType::kBFloat16});
    head_in.emplace("hidden_states", Tensor{last_hidden.data(), {1, d.hidden}, DType::kBFloat16});
    const auto head_out = d.head->forward(head_in);
    const auto logits_saved =
        save_checked(head_out.at("logits"), DType::kFloat32, {1, d.unpadded_vocab});

    std::vector<float> logits(static_cast<std::size_t>(d.unpadded_vocab));
    std::memcpy(logits.data(), logits_saved.bytes.data(), logits_saved.bytes.size());
    return logits;
}

} // namespace trtmc::inkling2_loop
