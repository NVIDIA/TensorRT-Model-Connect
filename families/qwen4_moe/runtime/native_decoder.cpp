/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "native_decoder.h"

#include "bf16.h"
#include "experts.h"
#include "json_util.h"
#include "ngram.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <unordered_map>

namespace trtmc::qwen4_moe {
namespace {

struct SavedTensor {
    std::vector<char> bytes;
    std::vector<std::int64_t> shape;
    DType dtype{DType::kFloat32};

    Tensor view() { return Tensor{bytes.data(), shape, dtype}; }
    Tensor view() const { return Tensor{const_cast<char*>(bytes.data()), shape, dtype}; }
};

using Cache = std::unordered_map<std::string, SavedTensor>;
using Module = std::unique_ptr<ITrtModule>;

nlohmann::json read_json_section(const NativeDecoder::ReadSection& read, const char* name) {
    const auto raw = read(name);
    return parse_json_strict({raw.data(), raw.size()});
}

SavedTensor make_zeros(DType dtype, std::vector<std::int64_t> shape) {
    SavedTensor t{{}, std::move(shape), dtype};
    t.bytes.resize(t.view().nbytes());
    return t;
}

SavedTensor save_checked(const Tensor& tensor, DType expected_dtype,
                         const std::vector<std::int64_t>& expected_shape) {
    if (!tensor.data || tensor.dtype != expected_dtype || tensor.shape != expected_shape)
        throw std::runtime_error("Unexpected Qwen4-MoE decoder stage output shape or dtype");
    SavedTensor out{std::vector<char>(tensor.nbytes()), tensor.shape, tensor.dtype};
    std::memcpy(out.bytes.data(), tensor.data, out.bytes.size());
    return out;
}

NgramLookup load_ngram(const NativeDecoder::ReadSection& read, std::int32_t vocab,
                       std::int32_t eos) {
    const auto v = read_json_section(read, "ngram_layout.json");
    const auto hpn = require_int32(v, "heads_per_ngram", 1, 64);
    const auto table_rows = require_int64(v, "table_rows", 1, 1'000'000'000LL);
    const auto& mults = v.at("layer_multipliers");
    const auto& sizes = v.at("ngram_heads_vocab_sizes");
    const auto& offsets = v.at("ngram_heads_offsets");
    const auto expected_heads = static_cast<std::size_t>(hpn) * 2U;
    if (!mults.is_array() || mults.size() != 3U || !sizes.is_array() ||
        sizes.size() != expected_heads || !offsets.is_array() || offsets.size() != expected_heads)
        throw std::invalid_argument("Invalid Qwen4-MoE ngram_layout.json arrays");
    NgramLayout layout{};
    for (std::size_t i = 0; i < 3U; ++i) {
        if (!mults[i].is_number_integer())
            throw std::invalid_argument("Invalid Qwen4-MoE ngram multiplier");
        layout.multipliers[i] = static_cast<std::uint64_t>(mults[i].get<std::int64_t>());
    }
    layout.sizes.reserve(expected_heads);
    layout.offsets.reserve(expected_heads);
    for (std::size_t i = 0; i < expected_heads; ++i) {
        if (!sizes[i].is_number_integer() || !offsets[i].is_number_integer())
            throw std::invalid_argument("Invalid Qwen4-MoE ngram head range");
        layout.sizes.push_back(sizes[i].get<std::int64_t>());
        layout.offsets.push_back(offsets[i].get<std::int64_t>());
    }
    layout.heads_per_ngram = hpn;
    layout.eos = eos;
    layout.vocabulary_size = vocab;
    return NgramLookup(std::move(layout), table_rows);
}

} // namespace

struct NativeDecoder::Impl {
    ReadSection read;
    ReadRows read_rows;
    std::int32_t capacity{0};
    std::int32_t chunk{0};
    std::int32_t vocab{0};
    std::int32_t hidden{0};
    std::int32_t hc_count{0};
    std::int32_t hc_hidden{0};
    std::int32_t kv_heads{0};
    std::int32_t head_dim{0};
    std::int32_t rotary_dim{0};
    std::int32_t idx_head_dim{0};
    std::int32_t compress_ratio{4};
    std::int32_t lin_conv_hist{0};
    std::int32_t lin_conv_dim{0};
    std::int32_t lin_v_heads{0};
    std::int32_t lin_k_dim{0};
    std::int32_t lin_v_dim{0};
    std::int32_t ple_layer_idx{-1};
    std::int32_t ple_embed_dim{0};
    std::int32_t ple_conv_state_len{0};
    std::int32_t used{0};
    float theta{10000000.0F};
    std::array<std::int32_t, 3> mrope_section{};
    ExpertGeometry expert_geom{};
    std::vector<std::string> kinds;
    std::optional<NgramLookup> ngram;
    std::array<std::int32_t, 2> ngram_history{0, 0};
    std::vector<float> rotary;
    Module embed, head, expert, combine;
    Module base_collapse, mtp_input, mtp_layer, mtp_expert, mtp_collapse;
    Module backbone, selector, top;
    std::vector<int> taps;
    int mask_id{}, window{}, fanout{1}, verify_limit{8};
    Cache draft_cache;
    std::vector<float> draft_rotary;
    std::int32_t steps{0}, draft_used{0};
    std::optional<std::int32_t> draft_bookmark;
    ExpertGeometry draft_geom;

    Tensor readout(Tensor row, bool predictor) {
        if (base_collapse) {
            auto& collapse = predictor ? mtp_collapse : base_collapse;
            auto mixed = collapse->forward({{"hyper", row}}).at("mixed");
            if (!mixed.data || mixed.dtype != expert_geom.dtype ||
                mixed.shape != std::vector<std::int64_t>{1, hidden})
                throw std::runtime_error("Invalid Qwen4-MoE residual projection");
            return head->forward({{"mixed", mixed}}).at("logits");
        }
        return head->forward({{"hyper", row}}).at("logits");
    }

    SavedTensor apply_experts(const TensorMap& routed, ITrtModule& module,
                              const ExpertGeometry& geometry, const std::string& prefix,
                              std::int64_t n) {
        auto routed_rows = run_experts(
            module, geometry, routed.at("tokens"), routed.at("selected"),
            [&](std::int32_t id) { return read(prefix + std::to_string(id) + ".bin"); });
        const TensorMap inputs{{"skip", routed.at("skip")},
                               {"shared", routed.at("shared")},
                               {"inject", routed.at("inject")},
                               {"weights", routed.at("weights")},
                               {"experts", Tensor{routed_rows.data(),
                                                  {n, geometry.num_experts_per_tok, hidden},
                                                  geometry.dtype}}};
        return save_checked(combine->forward(inputs).at("hyper_out"), geometry.dtype,
                            {n, hc_hidden});
    }

    std::vector<Module> layers;
    std::vector<Cache> caches;
    struct Update {
        std::vector<Cache> layers;
        std::array<std::int32_t, 2> ngram_history;
        std::int32_t count;
    };
    std::optional<Update> pending;

    void commit(Update& update) {
        const auto offset = static_cast<std::size_t>(used);
        for (std::size_t i = 0; i < caches.size(); ++i) {
            for (auto& [name, next] : update.layers[i]) {
                auto& dst = caches[i].at(name);
                if (name == "key" || name == "value" || name == "index_key") {
                    const auto stride = dst.bytes.size() / static_cast<std::size_t>(capacity);
                    std::memcpy(dst.bytes.data() + offset * stride, next.bytes.data(),
                                next.bytes.size());
                } else {
                    dst = std::move(next);
                }
            }
        }
        ngram_history = update.ngram_history;
        used += update.count;
    }

    Impl(IBackend& backend, const ReadSection& sections, ReadRows rows,
         const nlohmann::json& layout, DType dtype)
        : read(sections), read_rows(std::move(rows)) {
        if (require_int32(layout, "format", 1, 1) != 1)
            throw std::invalid_argument("Unsupported Qwen4-MoE decoder_layout format");
        vocab = require_int32(layout, "vocab_size", 1, 1'000'000);
        hidden = require_int32(layout, "hidden_size", 1, 32768);
        hc_count = require_int32(layout, "hc_count", 2, 16);
        hc_hidden = hc_count * hidden;
        expert_geom.hidden_size = hidden;
        expert_geom.dtype = dtype;
        expert_geom.mixed_nvfp4 = layout.value("mixed_nvfp4", false);
        expert_geom.num_experts = require_int32(layout, "num_experts", 1, 4096);
        expert_geom.num_experts_per_tok =
            require_int32(layout, "num_experts_per_tok", 1, expert_geom.num_experts);
        expert_geom.moe_intermediate_size =
            require_int32(layout, "moe_intermediate_size", 1, 32768);
        kv_heads = require_int32(layout, "num_key_value_heads", 1, 128);
        head_dim = require_int32(layout, "head_dim", 2, 1024);
        rotary_dim = require_int32(layout, "rotary_dim", 2, head_dim);
        theta = static_cast<float>(require_finite_double(layout, "rope_theta"));
        if (!(theta > 0.0F))
            throw std::invalid_argument("Qwen4-MoE rope_theta must be positive");
        const auto& msec = layout.at("mrope_section");
        if (!msec.is_array() || msec.size() != 3U)
            throw std::invalid_argument("Qwen4-MoE mrope_section must have length 3");
        for (std::size_t i = 0; i < 3U; ++i) {
            if (!msec[i].is_number_unsigned() || msec[i].get<std::uint64_t>() == 0 ||
                msec[i].get<std::uint64_t>() > 512)
                throw std::invalid_argument("Invalid Qwen4-MoE mrope_section entry");
            mrope_section[i] = static_cast<std::int32_t>(msec[i].get<std::uint64_t>());
        }
        if ((mrope_section[0] + mrope_section[1] + mrope_section[2]) * 2 != rotary_dim)
            throw std::invalid_argument("Qwen4-MoE mrope_section disagrees with rotary_dim");

        idx_head_dim = require_int32(layout, "indexer_head_dim", rotary_dim, 1024);
        compress_ratio = require_int32(layout, "indexer_compress_ratio", 1, 64);
        capacity = require_int32(layout, "capacity", compress_ratio, 262144);
        if (capacity % compress_ratio != 0)
            throw std::invalid_argument("Qwen4-MoE capacity must be divisible by compress_ratio");
        chunk = require_int32(layout, "max_chunk", 1, capacity);

        lin_conv_hist = require_int32(layout, "linear_conv_kernel_dim", 2, 32) - 1;
        lin_conv_dim = require_int32(layout, "linear_conv_dim", 1, 65536);
        lin_v_heads = require_int32(layout, "linear_num_value_heads", 1, 256);
        lin_k_dim = require_int32(layout, "linear_key_head_dim", 1, 1024);
        lin_v_dim = require_int32(layout, "linear_value_head_dim", 1, 1024);

        const auto& raw_layers = layout.at("layers");
        if (!raw_layers.is_array() || raw_layers.empty() || raw_layers.size() > 256U)
            throw std::invalid_argument("Invalid Qwen4-MoE layers array");
        kinds.reserve(raw_layers.size());
        for (const auto& entry : raw_layers) {
            if (!entry.is_string())
                throw std::invalid_argument("Qwen4-MoE layer type must be a string");
            const auto s = entry.get<std::string>();
            if (s != "linear_attention" && s != "full_attention")
                throw std::invalid_argument("Unsupported Qwen4-MoE layer type: " + s);
            kinds.push_back(s);
        }

        const auto& raw_ple = layout.at("ple_layer_ids");
        if (!raw_ple.is_array() || raw_ple.size() > 1U)
            throw std::invalid_argument("Qwen4-MoE supports at most one PLE layer");
        if (raw_ple.size() == 1U) {
            if (!raw_ple[0].is_number_unsigned())
                throw std::invalid_argument("Invalid Qwen4-MoE ple_layer_ids entry");
            const auto lid = raw_ple[0].get<std::uint64_t>();
            if (lid < 1 || lid > kinds.size())
                throw std::invalid_argument("Qwen4-MoE ple_layer_ids out of range");
            ple_layer_idx = static_cast<std::int32_t>(lid - 1);
            ple_embed_dim = require_int32(layout, "ple_embed_dim", 1, 32768);
            ple_conv_state_len = require_int32(layout, "ple_conv_state_len", 1, 64);
            const auto eos = require_int32(layout, "ngram_eos", 0, vocab - 1);
            if (!read_rows)
                throw std::invalid_argument("Qwen4-MoE PLE layer requires a lexical table reader");
            ngram.emplace(load_ngram(read, vocab, eos));
            ngram_history = ngram->initial_history();
        }

        auto load_mod = [&](const std::string& name) {
            const auto plan = read(name + ".plan");
            ModuleCreateOptions opts{};
            if (embed)
                opts.stream = embed->stream();
            auto m = backend.create_module(plan.data(), plan.size(), opts);
            if (!m || !m->ok())
                throw std::runtime_error("Cannot load Qwen4-MoE TensorRT plan: " + name);
            m->set_timing_label(name);
            return m;
        };

        auto check_io = [&](const ITrtModule& mod, const std::string& stage,
                            const std::string& name, DType dtype,
                            const std::vector<std::int64_t>& shape, bool is_input,
                            const std::vector<std::int64_t>& max_profile = {}) {
            if (!(is_input ? mod.has_input(name) : mod.has_output(name)) ||
                mod.tensor_dtype(name) != dtype)
                throw std::invalid_argument("Qwen4-MoE " + stage +
                                            " tensor contract mismatch: " + name);
            const auto actual = mod.tensor_shape(name);
            if (actual.size() != shape.size())
                throw std::invalid_argument("Qwen4-MoE " + stage +
                                            " tensor rank mismatch: " + name);
            for (std::size_t d = 0; d < shape.size(); ++d) {
                if ((shape[d] >= 0 && actual[d] != shape[d]) || (shape[d] < 0 && actual[d] < 1))
                    throw std::invalid_argument("Qwen4-MoE " + stage +
                                                " tensor shape mismatch: " + name);
            }
            if (is_input && !max_profile.empty()) {
                const auto prof_max =
                    mod.input_profile_shape(name, mod.profile_idx(), ProfileShapeSelector::kMax);
                const auto prof_min =
                    mod.input_profile_shape(name, mod.profile_idx(), ProfileShapeSelector::kMin);
                auto min_expected = max_profile;
                min_expected[0] = 1;
                if (prof_max != max_profile || prof_min != min_expected)
                    throw std::invalid_argument("Qwen4-MoE " + stage +
                                                " profile bounds mismatch: " + name);
            }
        };

        embed = load_mod("embed");
        check_io(*embed, "embed", "ids", DType::kInt32, {-1}, true, {chunk});
        check_io(*embed, "embed", "media_mask", DType::kInt32, {-1, 1}, true, {chunk, 1});
        check_io(*embed, "embed", "media_vectors", expert_geom.dtype, {-1, hidden}, true,
                 {chunk, hidden});
        check_io(*embed, "embed", "hyper", expert_geom.dtype, {-1, hc_hidden}, false);

        head = load_mod("head");
        if (layout.contains("dflash")) {
            const auto& ext = layout.at("dflash");
            taps = ext.at("tap_layers").get<std::vector<int>>();
            if (layout.contains("mtp_seq_len") || taps != std::vector<int>{19, 23, 27, 31, 35} ||
                ext.at("query_rows") != 8 || ext.at("causal") != true ||
                ext.at("tap_mode") != "next_mix" || dtype != DType::kFloat16 || hidden != 2048 ||
                kinds.size() != 40 || chunk < 8)
                throw std::invalid_argument("Invalid Qwen4-MoE DFlash2 layout");
            mask_id = require_int32(ext, "mask_id", 0, vocab - 1);
            window = require_int32(ext, "window", 1, 262144);
            if (ext.contains("draft_top_k") || ext.contains("verify_nodes")) {
                fanout = require_int32(ext, "draft_top_k", 1, 16);
                verify_limit = require_int32(ext, "verify_nodes", fanout + 1, 64);
                if ((fanout == 1 && verify_limit != 8) || (fanout > 1 && !expert_geom.mixed_nvfp4))
                    throw std::invalid_argument("Invalid Qwen4-MoE DFlash2 tree profile");
            }
            backbone = load_mod("dflash.backbone");
            selector = load_mod("dflash.selector");
            top = load_mod("dflash.top");
            base_collapse = load_mod("base.collapse");
            check_io(*head, "head", "mixed", dtype, {-1, hidden}, true, {1, hidden});
        } else if (layout.contains("mtp_seq_len")) {
            steps = require_int32(layout, "mtp_seq_len", 2, chunk) - 1;
            if (dtype != DType::kFloat16)
                throw std::invalid_argument("Qwen4-MoE embedded MTP requires FP16 compute");
            base_collapse = load_mod("base.collapse");
            mtp_input = load_mod("mtp.input");
            mtp_layer = load_mod("mtp.layer.0");
            mtp_expert = load_mod("mtp.expert");
            mtp_collapse = load_mod("mtp.collapse");
            draft_geom = expert_geom;
            draft_geom.mixed_nvfp4 = false;
            check_io(*head, "head", "mixed", dtype, {-1, hidden}, true, {1, hidden});
            check_io(*mtp_input, "mtp.input", "embedding", dtype, {-1, hidden}, true,
                     {chunk, hidden});
            check_io(*mtp_input, "mtp.input", "feedback", dtype, {-1, hc_hidden}, true,
                     {chunk, hc_hidden});
            check_io(*mtp_layer, "mtp.layer.0", "hyper", dtype, {-1, hc_hidden}, true,
                     {chunk, hc_hidden});
            check_io(*mtp_expert, "mtp.expert", "gate_up_proj", dtype,
                     {2 * draft_geom.moe_intermediate_size, hidden}, true);
            draft_cache.emplace("key", make_zeros(dtype, {capacity, kv_heads, head_dim}));
            draft_cache.emplace("value", make_zeros(dtype, {capacity, kv_heads, head_dim}));
            draft_cache.emplace("index_key", make_zeros(dtype, {capacity, idx_head_dim}));
            draft_rotary.resize(static_cast<std::size_t>(capacity) * rotary_dim);
        } else {
            check_io(*head, "head", "hyper", dtype, {-1, hc_hidden}, true, {1, hc_hidden});
        }
        check_io(*head, "head", "logits", DType::kFloat32, {-1, vocab}, false);

        expert = load_mod("expert");
        check_io(*expert, "expert", "tokens", expert_geom.dtype, {-1, hidden}, true,
                 {chunk, hidden});
        if (expert_geom.mixed_nvfp4) {
            for (const auto& field : nvfp4_fields(expert_geom))
                check_io(*expert, "expert", field.name, field.dtype, field.shape, true);
        } else {
            check_io(*expert, "expert", "gate_up_proj", expert_geom.dtype,
                     {2 * expert_geom.moe_intermediate_size, hidden}, true);
            check_io(*expert, "expert", "down_proj", expert_geom.dtype,
                     {hidden, expert_geom.moe_intermediate_size}, true);
        }
        check_io(*expert, "expert", "result", expert_geom.dtype, {-1, hidden}, false);

        combine = load_mod("combine");
        check_io(*combine, "combine", "skip", expert_geom.dtype, {-1, hc_hidden}, true,
                 {chunk, hc_hidden});
        check_io(*combine, "combine", "inject", expert_geom.dtype, {-1, hc_count}, true,
                 {chunk, hc_count});
        check_io(*combine, "combine", "shared", DType::kFloat32, {-1, hidden}, true,
                 {chunk, hidden});
        check_io(*combine, "combine", "weights", expert_geom.dtype,
                 {-1, expert_geom.num_experts_per_tok}, true,
                 {chunk, expert_geom.num_experts_per_tok});
        check_io(*combine, "combine", "experts", expert_geom.dtype,
                 {-1, expert_geom.num_experts_per_tok, hidden}, true,
                 {chunk, expert_geom.num_experts_per_tok, hidden});
        check_io(*combine, "combine", "hyper_out", expert_geom.dtype, {-1, hc_hidden}, false);

        rotary.resize(static_cast<std::size_t>(capacity) * static_cast<std::size_t>(rotary_dim));

        caches.reserve(kinds.size());
        layers.reserve(kinds.size());
        for (std::size_t i = 0; i < kinds.size(); ++i) {
            const std::string lname = "layer." + std::to_string(i);
            auto mod = load_mod(lname);
            check_io(*mod, lname, "hyper", expert_geom.dtype, {-1, hc_hidden}, true,
                     {chunk, hc_hidden});
            check_io(*mod, lname, "skip", expert_geom.dtype, {-1, hc_hidden}, false);
            check_io(*mod, lname, "tokens", expert_geom.dtype, {-1, hidden}, false);
            check_io(*mod, lname, "selected", DType::kInt32, {-1, expert_geom.num_experts_per_tok},
                     false);
            check_io(*mod, lname, "weights", expert_geom.dtype,
                     {-1, expert_geom.num_experts_per_tok}, false);
            check_io(*mod, lname, "shared", DType::kFloat32, {-1, hidden}, false);
            check_io(*mod, lname, "inject", expert_geom.dtype, {-1, hc_count}, false);

            if (std::find(taps.begin(), taps.end(), static_cast<int>(i) - 1) != taps.end())
                check_io(*mod, lname, "next_mix", dtype, {-1, hidden}, false);
            Cache c;
            if (kinds[i] == "linear_attention") {
                c.emplace("history", make_zeros(expert_geom.dtype, {lin_conv_hist, lin_conv_dim}));
                c.emplace("state",
                          make_zeros(DType::kFloat32, {lin_v_heads, lin_k_dim, lin_v_dim}));
            } else {
                check_io(*mod, lname, "position", DType::kInt32, {-1}, true, {chunk});
                check_io(*mod, lname, "rotary", DType::kFloat32, {capacity, rotary_dim}, true);
                c.emplace("key", make_zeros(expert_geom.dtype, {capacity, kv_heads, head_dim}));
                c.emplace("value", make_zeros(expert_geom.dtype, {capacity, kv_heads, head_dim}));
                c.emplace("index_key", make_zeros(expert_geom.dtype, {capacity, idx_head_dim}));
            }
            if (static_cast<std::int32_t>(i) == ple_layer_idx) {
                check_io(*mod, lname, "lexical_embeddings", expert_geom.dtype, {-1, ple_embed_dim},
                         true, {chunk, ple_embed_dim});
                c.emplace("lexical_history",
                          make_zeros(expert_geom.dtype, {ple_conv_state_len, hc_hidden}));
            }
            for (const auto& [cname, saved] : c) {
                check_io(*mod, lname, cname, saved.dtype, saved.shape, true);
                if (cname == "key" || cname == "value" || cname == "index_key") {
                    auto delta_shape = saved.shape;
                    delta_shape[0] = -1;
                    check_io(*mod, lname, "new_" + cname, saved.dtype, delta_shape, false);
                } else {
                    check_io(*mod, lname, "new_" + cname, saved.dtype, saved.shape, false);
                }
            }
            caches.push_back(std::move(c));
            layers.push_back(std::move(mod));
        }
    }
};

NativeDecoder::NativeDecoder(IBackend& backend, const ReadSection& read_section, ReadRows read_rows,
                             DType dtype)
    : impl_(std::make_unique<Impl>(backend, read_section, std::move(read_rows),
                                   read_json_section(read_section, "decoder_layout.json"), dtype)) {
}

NativeDecoder::~NativeDecoder() = default;

std::int32_t NativeDecoder::capacity() const noexcept {
    return impl_->capacity;
}
std::int32_t NativeDecoder::max_chunk() const noexcept {
    return impl_->chunk;
}
std::int32_t NativeDecoder::vocab_size() const noexcept {
    return impl_->vocab;
}
std::int32_t NativeDecoder::hidden_size() const noexcept {
    return impl_->hidden;
}

void NativeDecoder::reset() {
    auto& d = *impl_;
    d.pending.reset();
    d.draft_used = 0;
    d.draft_bookmark.reset();
    for (auto& entry : d.draft_cache)
        std::fill(entry.second.bytes.begin(), entry.second.bytes.end(), 0);
    std::fill(d.draft_rotary.begin(), d.draft_rotary.end(), 0.F);
    d.used = 0;
    if (d.ngram.has_value())
        d.ngram_history = d.ngram->initial_history();
    std::fill(d.rotary.begin(), d.rotary.end(), 0.0F);
    for (auto& layer_cache : d.caches) {
        for (auto& [_, tensor] : layer_cache)
            std::fill(tensor.bytes.begin(), tensor.bytes.end(), 0);
    }
}

std::int32_t NativeDecoder::mtp_steps() const noexcept {
    return impl_->steps;
}
std::int32_t NativeDecoder::bus_size() const noexcept {
    return impl_->hc_hidden;
}

NativeDecoder::Rows NativeDecoder::embed_text(std::int32_t id) {
    auto& d = *impl_;
    if ((!d.steps && !d.backbone) || id < 0 || id >= d.vocab)
        throw std::invalid_argument("Invalid Qwen4-MoE predictor token");
    Rows zero(d.hidden);
    std::int32_t mask = 0;
    const auto out =
        d.embed->forward({{"ids", {&id, {1}, DType::kInt32}},
                          {"media_mask", {&mask, {1, 1}, DType::kInt32}},
                          {"media_vectors", {zero.data(), {1, d.hidden}, DType::kFloat16}}});
    const auto bus = save_checked(out.at("hyper"), DType::kFloat16, {1, d.hc_hidden});
    std::memcpy(zero.data(), bus.bytes.data(), zero.size() * sizeof(std::uint16_t));
    return zero;
}

NativeDecoder::Prediction NativeDecoder::predict(const Rows& embeddings, const Rows& feedback,
                                                 const std::vector<Position>& positions,
                                                 bool want_logits, bool bookmark) {
    auto& d = *impl_;
    const auto n = static_cast<std::int64_t>(positions.size());
    if (!d.steps || n < 1 || n > std::min(d.chunk, d.capacity - d.draft_used) ||
        embeddings.size() != positions.size() * d.hidden ||
        feedback.size() != positions.size() * d.hc_hidden || (bookmark && d.draft_bookmark))
        throw std::invalid_argument("Invalid Qwen4-MoE predictor input or cache transaction");
    const auto dtype = DType::kFloat16;
    const auto projected = d.mtp_input->forward(
        {{"embedding", {const_cast<std::uint16_t*>(embeddings.data()), {n, d.hidden}, dtype}},
         {"feedback", {const_cast<std::uint16_t*>(feedback.data()), {n, d.hc_hidden}, dtype}}});
    std::vector<std::int32_t> slots(positions.size());
    std::iota(slots.begin(), slots.end(), d.draft_used);
    for (std::size_t i = 0; i < slots.size(); ++i) {
        const auto row = rotary_row(positions[i], d.theta, d.mrope_section);
        std::copy(row.begin(), row.end(),
                  d.draft_rotary.begin() + static_cast<std::size_t>(slots[i]) * d.rotary_dim);
    }
    TensorMap inputs{
        {"hyper", projected.at("hyper")},
        {"position", {slots.data(), {n}, DType::kInt32}},
        {"rotary", {d.draft_rotary.data(), {d.capacity, d.rotary_dim}, DType::kFloat32}}};
    for (auto& [name, cache] : d.draft_cache)
        inputs.emplace(name, cache.view());
    const auto routed = d.mtp_layer->forward(inputs);
    auto hyper = d.apply_experts(routed, *d.mtp_expert, d.draft_geom, "mtp.expert.0.", n);
    Prediction result;
    if (want_logits) {
        auto* last = hyper.bytes.data() + (n - 1) * d.hc_hidden * sizeof(std::uint16_t);
        result.hidden.resize(d.hc_hidden);
        std::memcpy(result.hidden.data(), last, result.hidden.size() * sizeof(std::uint16_t));
        auto logits = save_checked(d.readout({last, {1, d.hc_hidden}, dtype}, true),
                                   DType::kFloat32, {1, d.vocab});
        result.logits.resize(d.vocab);
        std::memcpy(result.logits.data(), logits.bytes.data(), logits.bytes.size());
    }
    Cache deltas;
    for (auto& [name, cache] : d.draft_cache) {
        auto shape = cache.shape;
        shape[0] = n;
        deltas.emplace(name, save_checked(routed.at("new_" + name), dtype, shape));
    }
    if (bookmark)
        d.draft_bookmark = d.draft_used;
    for (auto& [name, delta] : deltas) {
        auto& buf = d.draft_cache.at(name).bytes;
        const auto stride = buf.size() / static_cast<std::size_t>(d.capacity);
        std::memcpy(buf.data() + d.draft_used * stride, delta.bytes.data(), delta.bytes.size());
    }
    d.draft_used += static_cast<std::int32_t>(n);
    return result;
}

bool NativeDecoder::has_dflash() const noexcept {
    return !impl_->taps.empty();
}

int NativeDecoder::draft_top_k() const noexcept {
    return impl_->fanout;
}

std::vector<DraftNode> NativeDecoder::external_tree(int32_t anchor, int count, int seen,
                                                    const Rows& features) {
    auto& d = *impl_;
    auto require_shape = [](const Tensor& t, DType dtype, const std::vector<std::int64_t>& shape) {
        if (!t.data || t.dtype != dtype || t.shape != shape)
            throw std::runtime_error("Invalid Qwen4-MoE DFlash2 engine output");
    };
    const auto width = static_cast<int64_t>(d.taps.size()) * d.hidden;
    if (!d.backbone || count < 1 || count > 7 || anchor < 0 || anchor >= d.vocab || seen < 1 ||
        seen >= d.capacity || features.size() != static_cast<size_t>(d.capacity * width))
        throw std::invalid_argument("Invalid Qwen4-MoE DFlash2 conditioning block");
    std::vector<int32_t> tokens(8, d.mask_id), positions(8);
    tokens[0] = anchor;
    Rows embeds = embed_text(anchor);
    const auto mask_embed = embed_text(d.mask_id);
    for (int i = 1; i < 8; ++i)
        embeds.insert(embeds.end(), mask_embed.begin(), mask_embed.end());
    std::iota(positions.begin(), positions.end(), seen);
    const int first = std::max(0, seen - d.window + 1);
    const int context = seen - first;
    std::vector<int32_t> context_positions(context);
    std::iota(context_positions.begin(), context_positions.end(), first);
    const int stride = context + 8;
    std::vector<float> mask(8 * stride, -std::numeric_limits<float>::infinity());
    for (int i = 0; i < 8; ++i) {
        float* row = mask.data() + i * stride;
        int start = std::max(0, positions[i] - d.window + 1);
        if (start < seen)
            std::fill(row + (start - first), row + context, 0.F);
        // The Qwen4 external checkpoint has a causal (not bidirectional) proposal head.
        std::fill(row + context, row + context + i + 1, 0.F);
    }
    auto draft = d.backbone->forward(
        {{"inputs_embeds", {embeds.data(), {8, d.hidden}, DType::kFloat16}},
         {"draft_positions", {positions.data(), {8}, DType::kInt32}},
         {"context_positions", {context_positions.data(), {context}, DType::kInt32}},
         {"target_hidden",
          {const_cast<uint16_t*>(features.data() + first * width),
           {context, width},
           DType::kFloat16}},
         {"draft_attention_mask", {mask.data(), {8, stride}, DType::kFloat32}}});
    auto hidden = draft.at("prediction_hidden"), proj = draft.at("projected_hidden");
    require_shape(hidden, DType::kFloat16, {7, d.hidden});
    require_shape(proj, DType::kFloat16, {7, 256});
    std::vector<float> rows(7 * static_cast<std::size_t>(d.vocab));
    auto* values = static_cast<uint16_t*>(hidden.data);
    for (int i = 0; i < 7; ++i) {
        auto logits =
            d.head->forward({{"mixed", {values + i * d.hidden, {1, d.hidden}, DType::kFloat16}}})
                .at("logits");
        require_shape(logits, DType::kFloat32, {1, d.vocab});
        std::memcpy(rows.data() + static_cast<std::size_t>(i) * d.vocab, logits.data,
                    logits.nbytes());
    }
    auto top = d.top->forward({{"logits", {rows.data(), {7, d.vocab}, DType::kFloat32}}});
    auto ids = top.at("candidate_ids"), unary = top.at("unary_values");
    require_shape(ids, DType::kInt32, {7, 16});
    require_shape(unary, DType::kFloat32, {7, 16});
    auto score = [&](int row, int prev) {
        auto* candidates = static_cast<int32_t*>(ids.data) + row * 16;
        for (int j = 0; j < 16; ++j)
            if (candidates[j] < 0 || candidates[j] >= d.vocab)
                throw std::runtime_error("Invalid Qwen4-MoE DFlash2 vocabulary candidate");
        auto scored =
            d.selector
                ->forward(
                    {{"previous_token", {&prev, {1}, DType::kInt32}},
                     {"candidate_ids", {candidates, {16}, DType::kInt32}},
                     {"unary_values",
                      {static_cast<float*>(unary.data) + row * 16, {1, 16}, DType::kFloat32}},
                     {"projected_hidden",
                      {static_cast<uint16_t*>(proj.data) + row * 256, {1, 256}, DType::kFloat16}}})
                .at("selector_scores");
        require_shape(scored, DType::kFloat32, {1, 16});
        auto* scores = static_cast<const float*>(scored.data);
        if (!std::all_of(scores, scores + 16, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("Non-finite Qwen4-MoE DFlash2 selector output");
        std::vector<std::pair<int, float>> values;
        for (int i = 0; i < 16; ++i)
            values.emplace_back(candidates[i], scores[i]);
        return values;
    };
    return grow_draft_tree(anchor, count, d.fanout, d.verify_limit, score);
}

void NativeDecoder::restore_predictor() {
    auto& d = *impl_;
    if (!d.draft_bookmark)
        throw std::logic_error("No Qwen4-MoE predictor bookmark");
    // QSA only appends deltas. Clear exactly the rejected suffix, not the full history.
    for (auto& [_, cache] : d.draft_cache) {
        const auto stride = cache.bytes.size() / static_cast<std::size_t>(d.capacity);
        std::fill(cache.bytes.begin() + *d.draft_bookmark * stride,
                  cache.bytes.begin() + d.draft_used * stride, 0);
    }
    d.draft_used = *d.draft_bookmark;
    d.draft_bookmark.reset();
}

void NativeDecoder::finish_verification(bool commit) {
    auto& d = *impl_;
    if (!d.pending)
        throw std::logic_error("Qwen4-MoE has no speculative verification to finish");
    if (commit)
        d.commit(*d.pending);
    d.pending.reset();
}

std::vector<float> NativeDecoder::forward(const std::vector<std::int32_t>& ids,
                                          const std::vector<Position>& positions,
                                          const std::vector<std::uint8_t>& media_mask,
                                          const std::vector<std::uint16_t>& media_bf16,
                                          bool want_logits, Feedback* feedback, bool verify_block) {
    auto& d = *impl_;
    if (d.pending || (verify_block && !want_logits))
        throw std::logic_error("Invalid Qwen4-MoE speculative verification lifecycle");
    if (ids.empty() ||
        ids.size() > static_cast<std::size_t>(std::min(d.chunk, d.capacity - d.used)) ||
        ids.size() != positions.size() || (!media_mask.empty() && ids.size() != media_mask.size()))
        throw std::invalid_argument(
            "Qwen4-MoE forward chunk exceeds profile or has mismatched sizes");
    for (const std::int32_t token_id : ids) {
        if (token_id < 0 || token_id >= d.vocab)
            throw std::invalid_argument("Qwen4-MoE input token id outside vocabulary");
    }

    const auto n = static_cast<std::int64_t>(ids.size());
    const auto h = static_cast<std::size_t>(d.hidden);
    std::vector<std::int32_t> mask(ids.size(), 0);
    std::vector<std::uint16_t> media_vectors(ids.size() * h, 0);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (!media_mask.empty() && media_mask[i] != 0) {
            if (media_mask[i] != 1 || media_bf16.size() - cursor < h)
                throw std::invalid_argument("Invalid Qwen4-MoE media mask or media buffer size");
            mask[i] = 1;
            std::copy_n(media_bf16.begin() + static_cast<std::ptrdiff_t>(cursor), h,
                        media_vectors.begin() + static_cast<std::ptrdiff_t>(i * h));
            cursor += h;
        }
    }
    if (cursor != media_bf16.size())
        throw std::invalid_argument("Unconsumed Qwen4-MoE visual feature rows");

    std::optional<NgramChunk> lexical_chunk;
    std::vector<std::uint16_t> lexical_rows;
    if (d.ngram.has_value()) {
        lexical_chunk = d.ngram->lookup(ids, d.ngram_history);
        lexical_rows = d.read_rows(lexical_chunk->rows);
        if (lexical_rows.size() != ids.size() * static_cast<std::size_t>(d.ple_embed_dim))
            throw std::runtime_error("Qwen4-MoE lexical row buffer size mismatch");
    }

    std::vector<std::int32_t> slots(ids.size());
    std::iota(slots.begin(), slots.end(), d.used);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto row = rotary_row(positions[i], d.theta, d.mrope_section);
        std::copy(row.begin(), row.end(),
                  d.rotary.begin() + static_cast<std::ptrdiff_t>(slots[i]) * d.rotary_dim);
    }

    const auto emb_out = d.embed->forward(
        {{"ids", {const_cast<std::int32_t*>(ids.data()), {n}, DType::kInt32}},
         {"media_mask", {mask.data(), {n, 1}, DType::kInt32}},
         {"media_vectors", {media_vectors.data(), {n, d.hidden}, d.expert_geom.dtype}}});
    SavedTensor working = save_checked(emb_out.at("hyper"), d.expert_geom.dtype, {n, d.hc_hidden});

    Feedback collected;
    if (feedback && d.backbone) {
        collected.features.resize(ids.size() * d.taps.size() * h);
    }
    if (feedback && !d.backbone) {
        collected.embeddings.resize(ids.size() * h);
        // embed.plan broadcasts the resolved embedding to each residual stream.
        for (std::size_t row = 0; row < ids.size(); ++row)
            std::memcpy(collected.embeddings.data() + row * h,
                        working.bytes.data() + row * d.hc_hidden * sizeof(std::uint16_t),
                        h * sizeof(std::uint16_t));
    }

    std::vector<Cache> next_caches;
    next_caches.reserve(d.layers.size());
    for (std::size_t i = 0; i < d.layers.size(); ++i) {
        TensorMap inputs{{"hyper", working.view()}};
        if (static_cast<std::int32_t>(i) == d.ple_layer_idx) {
            inputs.emplace("lexical_embeddings",
                           Tensor{lexical_rows.data(), {n, d.ple_embed_dim}, d.expert_geom.dtype});
        }
        if (d.kinds[i] == "full_attention") {
            inputs.emplace("position", Tensor{slots.data(), {n}, DType::kInt32});
            inputs.emplace("rotary",
                           Tensor{d.rotary.data(), {d.capacity, d.rotary_dim}, DType::kFloat32});
        }
        for (auto& [name, saved] : d.caches[i])
            inputs.emplace(name, saved.view());

        const auto routed = d.layers[i]->forward(inputs);
        if (feedback && d.backbone) {
            const auto it = std::find(d.taps.begin(), d.taps.end(), static_cast<int>(i) - 1);
            if (it != d.taps.end()) {
                const auto slot = static_cast<std::size_t>(it - d.taps.begin());
                const auto mixed =
                    save_checked(routed.at("next_mix"), DType::kFloat16, {n, d.hidden});
                for (std::size_t j = 0; j < ids.size(); ++j)
                    std::memcpy(collected.features.data() + (j * d.taps.size() + slot) * h,
                                mixed.bytes.data() + j * h * sizeof(std::uint16_t),
                                h * sizeof(std::uint16_t));
            }
        }
        working = d.apply_experts(routed, *d.expert, d.expert_geom,
                                  "expert." + std::to_string(i) + ".", n);

        Cache layer_next;
        for (const auto& [name, prev] : d.caches[i]) {
            if (name == "key" || name == "value" || name == "index_key") {
                auto delta_shape = prev.shape;
                delta_shape[0] = n;
                layer_next.emplace(name,
                                   save_checked(routed.at("new_" + name), prev.dtype, delta_shape));
            } else {
                layer_next.emplace(name,
                                   save_checked(routed.at("new_" + name), prev.dtype, prev.shape));
            }
        }
        next_caches.push_back(std::move(layer_next));
    }

    if (feedback && !d.backbone) {
        collected.hidden.resize(working.bytes.size() / sizeof(std::uint16_t));
        std::memcpy(collected.hidden.data(), working.bytes.data(), working.bytes.size());
    }
    std::vector<float> result;
    if (want_logits) {
        const auto first = verify_block ? 0 : ids.size() - 1;
        const auto vocab = static_cast<std::size_t>(d.vocab);
        result.resize((ids.size() - first) * vocab);
        const auto row_bytes = static_cast<std::size_t>(d.hc_hidden) * sizeof(std::uint16_t);
        // The primary backbone verifies all proposed rows in one forward. Its existing
        // vocabulary head has a one-row profile; use it unchanged for each verified position.
        for (auto i = first; i < ids.size(); ++i) {
            char* row = working.bytes.data() + i * row_bytes;
            const auto logits = d.readout({row, {1, d.hc_hidden}, d.expert_geom.dtype}, false);
            if (!logits.data || logits.dtype != DType::kFloat32 ||
                logits.shape != std::vector<std::int64_t>{1, d.vocab})
                throw std::runtime_error("Unexpected Qwen4-MoE head logits output shape or dtype");
            std::memcpy(result.data() + (i - first) * vocab, logits.data, logits.nbytes());
        }
    }
    // Rotary slots at or beyond used are scratch: the next call always writes them before use.
    Impl::Update update{std::move(next_caches),
                        lexical_chunk ? lexical_chunk->history : d.ngram_history,
                        static_cast<std::int32_t>(n)};
    if (verify_block)
        d.pending.emplace(std::move(update));
    else
        d.commit(update);
    if (feedback)
        *feedback = std::move(collected);
    return result;
}

} // namespace trtmc::qwen4_moe
