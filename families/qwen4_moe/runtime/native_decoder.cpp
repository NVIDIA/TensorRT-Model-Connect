/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "native_decoder.h"

#include "gdn_kernels.h"
#include "json_util.h"
#include "ngram.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <cuda_runtime_api.h>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <tuple>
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

struct ExpertGeometry {
    std::int32_t num_experts{0};
    std::int32_t num_experts_per_tok{0};
    std::int32_t moe_intermediate_size{0};
};

// One device copy of every layer's routed expert stacks (gate_up_proj then down_proj), uploaded
// once at load and bound as inputs of the MoE engines before each layer's call.
struct ExpertStacks {
    std::vector<void*> layers;
    std::size_t gate_up_bytes{0};
    std::size_t down_bytes{0};

    ExpertStacks() = default;
    ExpertStacks(const ExpertStacks&) = delete;
    ExpertStacks& operator=(const ExpertStacks&) = delete;
    ~ExpertStacks() {
        for (void* buffer : layers)
            cudaFree(buffer);
    }

    void* gate_up(std::size_t layer) const { return layers.at(layer); }
    void* down(std::size_t layer) const {
        return static_cast<char*>(layers.at(layer)) + gate_up_bytes;
    }
};

struct DualStage {
    Module prefill;
    Module decode;

    ITrtModule& select(std::int64_t rows) const {
        return (rows == 1 && decode) ? *decode : *prefill;
    }
};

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
    std::int32_t full_attn_chunk{0};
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
    bool dual_profile{false};
    DualStage embed, moe;
    std::shared_ptr<ExpertStacks> experts;
    Module head;
    std::vector<DualStage> layers;
    std::vector<Cache> caches;

    Impl(IBackend& backend, const ReadSection& sections, ReadRows rows,
         const nlohmann::json& layout)
        : read(sections), read_rows(std::move(rows)) {
        if (require_int32(layout, "format", 1, 2) != 2)
            throw std::invalid_argument("Unsupported Qwen4-MoE decoder_layout format; rebuild the "
                                        "bundle with this release");
        vocab = require_int32(layout, "vocab_size", 1, 1'000'000);
        hidden = require_int32(layout, "hidden_size", 1, 32768);
        hc_count = require_int32(layout, "hc_count", 2, 16);
        hc_hidden = hc_count * hidden;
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
        full_attn_chunk = layout.contains("full_attention_max_chunk")
                              ? require_int32(layout, "full_attention_max_chunk", 1, chunk)
                              : chunk;
        if (layout.contains("dual_profile")) {
            const auto& dp = layout.at("dual_profile");
            if (!dp.is_boolean())
                throw std::invalid_argument("Qwen4-MoE dual_profile must be a boolean");
            dual_profile = dp.get<bool>() && chunk > 1;
        }
        bool byok_gdn = false;
        if (layout.contains("byok_gdn")) {
            const auto& bg = layout.at("byok_gdn");
            if (!bg.is_boolean())
                throw std::invalid_argument("Qwen4-MoE byok_gdn must be a boolean");
            byok_gdn = bg.get<bool>();
        }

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

        bool has_linear_attention = false;
        for (const auto& k : kinds) {
            if (k == "linear_attention") {
                has_linear_attention = true;
                break;
            }
        }
        if (has_linear_attention && byok_gdn)
            initialize_gdn_kernels();

        cudaStream_t shared_stream = nullptr;
        auto load_mod = [&](const std::string& name) {
            const auto plan = read(name + ".plan");
            ModuleCreateOptions opts{};
            opts.stream = shared_stream;
            auto m = backend.create_module(plan.data(), plan.size(), opts);
            if (!m || !m->ok())
                throw std::runtime_error("Cannot load Qwen4-MoE TensorRT plan: " + name);
            m->set_timing_label(name);
            if (!shared_stream)
                shared_stream = m->stream();
            return m;
        };

        auto load_stage = [&](const std::string& name, bool use_dual) {
            DualStage stage;
            if (!use_dual) {
                stage.prefill = load_mod(name);
                return stage;
            }
            const auto plan = read(name + ".plan");
            ModuleCreateOptions opts{};
            opts.stream = shared_stream;
            auto pair = backend.create_dual_profile_modules(plan.data(), plan.size(), opts);
            if (!pair.prefill || !pair.prefill->ok() || !pair.decode || !pair.decode->ok())
                throw std::runtime_error("Cannot load Qwen4-MoE dual-profile TensorRT plan: " +
                                         name);
            pair.prefill->set_timing_label(name + ".prefill");
            pair.decode->set_timing_label(name + ".decode");
            // Reuse static/capacity-sized input allocations (KV caches, index keys, rotary table,
            // expert weights) across both serially-executed profiles to avoid duplicating gigabytes
            // of device memory on long-context bundles.
            for (const auto& info : pair.decode->input_info()) {
                if (!pair.decode->input_is_dynamic(info.name) &&
                    !pair.prefill->input_is_dynamic(info.name) &&
                    pair.decode->tensor_shape(info.name) == pair.prefill->tensor_shape(info.name)) {
                    if (void* ptr = pair.prefill->device_ptr(info.name))
                        pair.decode->bind_external(info.name, ptr);
                }
            }
            if (!shared_stream)
                shared_stream = pair.prefill->stream();
            stage.prefill = std::move(pair.prefill);
            stage.decode = std::move(pair.decode);
            return stage;
        };

        auto check_io = [&](const ITrtModule& mod, const std::string& stage,
                            const std::string& name, DType dtype,
                            const std::vector<std::int64_t>& shape, bool is_input,
                            const std::vector<std::int64_t>& max_profile = {},
                            std::int64_t min_rows = 1) {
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
                min_expected[0] = min_rows;
                if (prof_max != max_profile || prof_min != min_expected)
                    throw std::invalid_argument("Qwen4-MoE " + stage +
                                                " profile bounds mismatch: " + name);
            }
        };

        auto check_stage_io = [&](const DualStage& stage_mod, const std::string& stage,
                                  const std::string& name, DType dtype,
                                  const std::vector<std::int64_t>& shape, bool is_input,
                                  const std::vector<std::int64_t>& max_profile = {}) {
            check_io(*stage_mod.prefill, stage, name, dtype, shape, is_input, max_profile);
            if (stage_mod.decode) {
                auto decode_max = max_profile;
                if (!decode_max.empty())
                    decode_max[0] = 1;
                check_io(*stage_mod.decode, stage + ".decode", name, dtype, shape, is_input,
                         decode_max);
            }
        };

        embed = load_stage("embed", dual_profile);
        check_stage_io(embed, "embed", "ids", DType::kInt32, {-1}, true, {chunk});
        check_stage_io(embed, "embed", "media_mask", DType::kInt32, {-1, 1}, true, {chunk, 1});
        check_stage_io(embed, "embed", "media_vectors", DType::kBFloat16, {-1, hidden}, true,
                       {chunk, hidden});
        check_stage_io(embed, "embed", "hyper", DType::kBFloat16, {-1, hc_hidden}, false);

        head = load_mod("head");
        check_io(*head, "head", "hyper", DType::kBFloat16, {-1, hc_hidden}, true, {1, hc_hidden});
        check_io(*head, "head", "logits", DType::kFloat32, {-1, vocab}, false);

        const auto top_k = expert_geom.num_experts_per_tok;
        const auto inter = expert_geom.moe_intermediate_size;
        experts = std::make_shared<ExpertStacks>();
        experts->gate_up_bytes = static_cast<std::size_t>(expert_geom.num_experts) * 2U *
                                 static_cast<std::size_t>(inter) *
                                 static_cast<std::size_t>(hidden) * sizeof(std::uint16_t);
        experts->down_bytes = experts->gate_up_bytes / 2U;
        for (std::size_t i = 0; i < kinds.size(); ++i) {
            const std::string section = "experts." + std::to_string(i) + ".bin";
            const auto bytes = read(section);
            if (bytes.size() != experts->gate_up_bytes + experts->down_bytes)
                throw std::runtime_error("Invalid Qwen4-MoE expert stack section: " + section);
            void* device = nullptr;
            if (cudaMalloc(&device, bytes.size()) != cudaSuccess)
                throw std::runtime_error("Qwen4-MoE could not allocate expert stacks of layer " +
                                         std::to_string(i));
            experts->layers.push_back(device);
            if (cudaMemcpy(device, bytes.data(), bytes.size(), cudaMemcpyHostToDevice) !=
                cudaSuccess)
                throw std::runtime_error("Qwen4-MoE could not upload expert stacks of layer " +
                                         std::to_string(i));
        }
        const std::vector<ModuleExternalBinding> expert_bindings{
            {"gate_up_proj", experts->gate_up(0), experts->gate_up_bytes},
            {"down_proj", experts->down(0), experts->down_bytes}};
        auto load_moe = [&](const std::string& name) {
            const auto plan = read(name + ".plan");
            ModuleCreateOptions opts{};
            opts.stream = shared_stream;
            auto m =
                backend.create_module_prebound(plan.data(), plan.size(), opts, expert_bindings);
            if (!m || !m->ok())
                throw std::runtime_error("Cannot load Qwen4-MoE TensorRT plan: " + name);
            m->set_timing_label(name);
            m->keep_alive(experts);
            return m;
        };
        moe.decode = load_moe("moe.decode");
        moe.prefill = chunk > 1 ? load_moe("moe.prefill") : nullptr;
        for (ITrtModule* m : {moe.decode.get(), moe.prefill.get()}) {
            if (m == nullptr)
                continue;
            const std::string stage = m == moe.decode.get() ? "moe.decode" : "moe.prefill";
            const std::int64_t rows = m == moe.decode.get() ? 1 : chunk;
            const std::int64_t min_rows = m == moe.decode.get() ? 1 : 2;
            check_io(*m, stage, "gate_up_proj", DType::kBFloat16,
                     {expert_geom.num_experts, 2 * inter, hidden}, true);
            check_io(*m, stage, "down_proj", DType::kBFloat16,
                     {expert_geom.num_experts, hidden, inter}, true);
            const std::vector<std::tuple<const char*, DType, std::int64_t>> row_inputs{
                {"skip", DType::kBFloat16, hc_hidden}, {"inject", DType::kBFloat16, hc_count},
                {"shared", DType::kFloat32, hidden},   {"weights", DType::kBFloat16, top_k},
                {"selected", DType::kInt32, top_k},    {"tokens", DType::kBFloat16, hidden}};
            for (const auto& [name, dtype, width] : row_inputs)
                check_io(*m, stage, name, dtype, {-1, width}, true, {rows, width}, min_rows);
            check_io(*m, stage, "hyper_out", DType::kBFloat16, {-1, hc_hidden}, false);
        }

        rotary.resize(static_cast<std::size_t>(capacity) * static_cast<std::size_t>(rotary_dim));

        caches.reserve(kinds.size());
        layers.reserve(kinds.size());
        for (std::size_t i = 0; i < kinds.size(); ++i) {
            const std::string lname = "layer." + std::to_string(i);
            const bool is_linear = kinds[i] == "linear_attention";
            const std::int32_t layer_chunk = is_linear ? chunk : full_attn_chunk;
            // Sparse full-attention layers keep a single profile with a bounded chunk so TRT
            // never allocates duplicate prefill-sized activation contexts for the QSA gathers.
            auto mod = load_stage(lname, is_linear && dual_profile);
            check_stage_io(mod, lname, "hyper", DType::kBFloat16, {-1, hc_hidden}, true,
                           {layer_chunk, hc_hidden});
            check_stage_io(mod, lname, "skip", DType::kBFloat16, {-1, hc_hidden}, false);
            check_stage_io(mod, lname, "tokens", DType::kBFloat16, {-1, hidden}, false);
            check_stage_io(mod, lname, "selected", DType::kInt32, {-1, top_k}, false);
            check_stage_io(mod, lname, "weights", DType::kBFloat16, {-1, top_k}, false);
            check_stage_io(mod, lname, "shared", DType::kFloat32, {-1, hidden}, false);
            check_stage_io(mod, lname, "inject", DType::kBFloat16, {-1, hc_count}, false);

            Cache c;
            if (is_linear) {
                c.emplace("history", make_zeros(DType::kBFloat16, {lin_conv_hist, lin_conv_dim}));
                c.emplace("state",
                          make_zeros(DType::kFloat32, {lin_v_heads, lin_k_dim, lin_v_dim}));
            } else {
                check_stage_io(mod, lname, "position", DType::kInt32, {-1}, true, {layer_chunk});
                check_stage_io(mod, lname, "rotary", DType::kFloat32, {capacity, rotary_dim}, true);
                c.emplace("key", make_zeros(DType::kBFloat16, {capacity, kv_heads, head_dim}));
                c.emplace("value", make_zeros(DType::kBFloat16, {capacity, kv_heads, head_dim}));
                c.emplace("index_key", make_zeros(DType::kBFloat16, {capacity, idx_head_dim}));
            }
            if (static_cast<std::int32_t>(i) == ple_layer_idx) {
                check_stage_io(mod, lname, "lexical_embeddings", DType::kBFloat16,
                               {-1, ple_embed_dim}, true, {layer_chunk, ple_embed_dim});
                c.emplace("lexical_history",
                          make_zeros(DType::kBFloat16, {ple_conv_state_len, hc_hidden}));
            }
            for (const auto& [cname, saved] : c) {
                check_stage_io(mod, lname, cname, saved.dtype, saved.shape, true);
                if (cname == "key" || cname == "value" || cname == "index_key") {
                    auto delta_shape = saved.shape;
                    delta_shape[0] = -1;
                    check_stage_io(mod, lname, "new_" + cname, saved.dtype, delta_shape, false);
                } else {
                    check_stage_io(mod, lname, "new_" + cname, saved.dtype, saved.shape, false);
                }
            }
            caches.push_back(std::move(c));
            layers.push_back(std::move(mod));
        }
    }

    // Layer outputs that feed the MoE engines: name, dtype, and row width.
    std::vector<std::tuple<std::string, DType, std::int64_t>> routed_outputs() const {
        const std::int64_t top_k = expert_geom.num_experts_per_tok;
        return {{"skip", DType::kBFloat16, hc_hidden}, {"inject", DType::kBFloat16, hc_count},
                {"shared", DType::kFloat32, hidden},   {"weights", DType::kBFloat16, top_k},
                {"selected", DType::kInt32, top_k},    {"tokens", DType::kBFloat16, hidden}};
    }

    // Routed experts and combine of one layer for ``rows`` rows of saved layer outputs.
    SavedTensor run_moe(std::size_t layer_idx, Cache& routed, std::int64_t rows) {
        ITrtModule& module = moe.select(rows);
        module.bind_external("gate_up_proj", experts->gate_up(layer_idx));
        module.bind_external("down_proj", experts->down(layer_idx));
        TensorMap inputs;
        for (auto& [name, saved] : routed)
            inputs.emplace(name, saved.view());
        const auto combined = module.forward(inputs);
        return save_checked(combined.at("hyper_out"), DType::kBFloat16, {rows, hc_hidden});
    }

    // Attention and routing of one layer; returns the saved MoE inputs and the cache delta.
    std::pair<Cache, Cache> run_attention(std::size_t layer_idx, Tensor hyper,
                                          const std::int32_t* pos_ptr, const std::uint16_t* lex_ptr,
                                          Cache& layer_cache) {
        const std::int64_t rows = hyper.shape[0];
        TensorMap inputs{{"hyper", hyper}};
        if (static_cast<std::int32_t>(layer_idx) == ple_layer_idx) {
            inputs.emplace("lexical_embeddings", Tensor{const_cast<std::uint16_t*>(lex_ptr),
                                                        {rows, ple_embed_dim},
                                                        DType::kBFloat16});
        }
        if (kinds[layer_idx] == "full_attention") {
            inputs.emplace("position",
                           Tensor{const_cast<std::int32_t*>(pos_ptr), {rows}, DType::kInt32});
            inputs.emplace("rotary",
                           Tensor{rotary.data(), {capacity, rotary_dim}, DType::kFloat32});
        }
        for (auto& [name, saved] : layer_cache)
            inputs.emplace(name, saved.view());

        const auto routed = layers[layer_idx].select(rows).forward(inputs);
        Cache moe_inputs;
        for (const auto& [name, dtype, width] : routed_outputs())
            moe_inputs.emplace(name, save_checked(routed.at(name), dtype, {rows, width}));

        Cache delta;
        for (const auto& [name, prev] : layer_cache) {
            if (name == "key" || name == "value" || name == "index_key") {
                auto delta_shape = prev.shape;
                delta_shape[0] = rows;
                delta.emplace(name,
                              save_checked(routed.at("new_" + name), prev.dtype, delta_shape));
            } else {
                delta.emplace(name, save_checked(routed.at("new_" + name), prev.dtype, prev.shape));
            }
        }
        return {std::move(moe_inputs), std::move(delta)};
    }

    std::pair<SavedTensor, Cache> run_layer_slice(std::size_t layer_idx, Tensor hyper,
                                                  const std::int32_t* pos_ptr,
                                                  const std::uint16_t* lex_ptr,
                                                  Cache& layer_cache) {
        auto [moe_inputs, delta] = run_attention(layer_idx, hyper, pos_ptr, lex_ptr, layer_cache);
        return {run_moe(layer_idx, moe_inputs, hyper.shape[0]), std::move(delta)};
    }

    // Sparse full-attention layers run attention in sub-chunks of at most full_attn_chunk rows
    // (each attends to the rows before it), then the routed experts once for the whole chunk.
    std::pair<SavedTensor, Cache> run_layer_subchunked(std::size_t layer_idx,
                                                       const SavedTensor& working,
                                                       const std::vector<std::int32_t>& slots,
                                                       const std::vector<std::uint16_t>& lex_rows) {
        const std::int64_t n = working.shape[0];
        const std::size_t hc_row_bytes =
            static_cast<std::size_t>(hc_hidden) * sizeof(std::uint16_t);
        auto& layer_cache = caches[layer_idx];
        const auto base_row = static_cast<std::size_t>(used);
        const auto rows_u = static_cast<std::size_t>(n);
        Cache saved_slice;
        Cache layer_next;
        for (const auto& [name, prev] : layer_cache) {
            if (name == "key" || name == "value" || name == "index_key") {
                const std::size_t row_bytes =
                    prev.bytes.size() / static_cast<std::size_t>(capacity);
                auto slice_shape = prev.shape;
                slice_shape[0] = n;
                SavedTensor backup{std::vector<char>(rows_u * row_bytes), slice_shape, prev.dtype};
                std::memcpy(backup.bytes.data(), prev.bytes.data() + base_row * row_bytes,
                            backup.bytes.size());
                saved_slice.emplace(name, std::move(backup));
                layer_next.emplace(name, make_zeros(prev.dtype, std::move(slice_shape)));
            } else {
                saved_slice.emplace(name, prev);
            }
        }
        struct RollbackGuard {
            Cache& target;
            Cache& backup;
            std::size_t start_row;
            std::int32_t cap;
            ~RollbackGuard() {
                for (auto& [name, saved] : backup) {
                    auto& dst = target.at(name);
                    if (name == "key" || name == "value" || name == "index_key") {
                        const std::size_t row_bytes =
                            dst.bytes.size() / static_cast<std::size_t>(cap);
                        std::memcpy(dst.bytes.data() + start_row * row_bytes, saved.bytes.data(),
                                    saved.bytes.size());
                    } else {
                        dst = std::move(saved);
                    }
                }
            }
        } rollback{layer_cache, saved_slice, base_row, capacity};

        Cache moe_inputs;
        for (const auto& [name, dtype, width] : routed_outputs())
            moe_inputs.emplace(name, make_zeros(dtype, {n, width}));
        for (std::int64_t off = 0; off < n; off += full_attn_chunk) {
            const std::int64_t sub = std::min<std::int64_t>(full_attn_chunk, n - off);
            const auto off_u = static_cast<std::size_t>(off);
            Tensor sub_hyper{const_cast<char*>(working.bytes.data()) + off_u * hc_row_bytes,
                             {sub, hc_hidden},
                             DType::kBFloat16};
            const std::uint16_t* lex_ptr =
                lex_rows.empty()
                    ? nullptr
                    : lex_rows.data() + off_u * static_cast<std::size_t>(ple_embed_dim);
            auto [sub_inputs, sub_delta] =
                run_attention(layer_idx, sub_hyper, slots.data() + off, lex_ptr, layer_cache);
            for (auto& [name, sub_rows] : sub_inputs) {
                auto& dst = moe_inputs.at(name);
                const std::size_t row_bytes = dst.bytes.size() / rows_u;
                std::memcpy(dst.bytes.data() + off_u * row_bytes, sub_rows.bytes.data(),
                            sub_rows.bytes.size());
            }
            for (auto& [name, next_tensor] : sub_delta) {
                auto& work_dst = layer_cache.at(name);
                if (name == "key" || name == "value" || name == "index_key") {
                    const std::size_t row_bytes =
                        work_dst.bytes.size() / static_cast<std::size_t>(capacity);
                    std::memcpy(work_dst.bytes.data() + (base_row + off_u) * row_bytes,
                                next_tensor.bytes.data(), next_tensor.bytes.size());
                    std::memcpy(layer_next.at(name).bytes.data() + off_u * row_bytes,
                                next_tensor.bytes.data(), next_tensor.bytes.size());
                } else {
                    work_dst = next_tensor;
                    layer_next[name] = std::move(next_tensor);
                }
            }
        }
        return {run_moe(layer_idx, moe_inputs, n), std::move(layer_next)};
    }
};

NativeDecoder::NativeDecoder(IBackend& backend, const ReadSection& read_section, ReadRows read_rows)
    : impl_(std::make_unique<Impl>(backend, read_section, std::move(read_rows),
                                   read_json_section(read_section, "decoder_layout.json"))) {}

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
    d.used = 0;
    if (d.ngram.has_value())
        d.ngram_history = d.ngram->initial_history();
    std::fill(d.rotary.begin(), d.rotary.end(), 0.0F);
    for (auto& layer_cache : d.caches) {
        for (auto& [_, tensor] : layer_cache)
            std::fill(tensor.bytes.begin(), tensor.bytes.end(), 0);
    }
}

std::vector<float> NativeDecoder::forward(const std::vector<std::int32_t>& ids,
                                          const std::vector<Position>& positions,
                                          const std::vector<std::uint8_t>& media_mask,
                                          const std::vector<std::uint16_t>& media_bf16,
                                          bool want_logits) {
    auto& d = *impl_;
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

    const auto emb_out = d.embed.select(n).forward(
        {{"ids", {const_cast<std::int32_t*>(ids.data()), {n}, DType::kInt32}},
         {"media_mask", {mask.data(), {n, 1}, DType::kInt32}},
         {"media_vectors", {media_vectors.data(), {n, d.hidden}, DType::kBFloat16}}});
    SavedTensor working = save_checked(emb_out.at("hyper"), DType::kBFloat16, {n, d.hc_hidden});

    std::vector<Cache> next_caches;
    next_caches.reserve(d.layers.size());
    for (std::size_t i = 0; i < d.layers.size(); ++i) {
        if (d.kinds[i] == "full_attention" && n > d.full_attn_chunk) {
            auto [next_working, layer_next] =
                d.run_layer_subchunked(i, working, slots, lexical_rows);
            working = std::move(next_working);
            next_caches.push_back(std::move(layer_next));
        } else {
            const std::uint16_t* lex_ptr = lexical_rows.empty() ? nullptr : lexical_rows.data();
            auto [next_working, layer_next] =
                d.run_layer_slice(i, working.view(), slots.data(), lex_ptr, d.caches[i]);
            working = std::move(next_working);
            next_caches.push_back(std::move(layer_next));
        }
    }

    std::vector<float> result;
    if (want_logits) {
        const std::size_t row_bytes = static_cast<std::size_t>(d.hc_hidden) * sizeof(std::uint16_t);
        char* last_row = working.bytes.data() + static_cast<std::size_t>(n - 1) * row_bytes;
        const auto head_out =
            d.head->forward({{"hyper", Tensor{last_row, {1, d.hc_hidden}, DType::kBFloat16}}});
        const auto& logits = head_out.at("logits");
        if (!logits.data || logits.dtype != DType::kFloat32 ||
            logits.shape != std::vector<std::int64_t>{1, d.vocab})
            throw std::runtime_error("Unexpected Qwen4-MoE head logits output shape or dtype");
        result.resize(static_cast<std::size_t>(d.vocab));
        std::memcpy(result.data(), logits.data, logits.nbytes());
    }

    // Commit per-layer cache deltas and recurrent states only after the complete forward pass
    // succeeds.
    const auto commit_offset = static_cast<std::size_t>(d.used);
    for (std::size_t i = 0; i < d.caches.size(); ++i) {
        for (auto& [name, next_tensor] : next_caches[i]) {
            auto& dst = d.caches[i].at(name);
            if (name == "key" || name == "value" || name == "index_key") {
                const std::size_t row_bytes =
                    dst.bytes.size() / static_cast<std::size_t>(d.capacity);
                std::memcpy(dst.bytes.data() + commit_offset * row_bytes, next_tensor.bytes.data(),
                            next_tensor.bytes.size());
            } else {
                dst = std::move(next_tensor);
            }
        }
    }
    if (lexical_chunk.has_value())
        d.ngram_history = lexical_chunk->history;
    d.used += static_cast<std::int32_t>(n);
    return result;
}

} // namespace trtmc::qwen4_moe
