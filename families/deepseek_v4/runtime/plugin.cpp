/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_v4/runtime/pipeline.h"
#include "families/deepseek_v4/runtime/state.h"
#include "families/deepseek_v4/runtime/tensor_names.h"
#include "families/deepseek_v4/runtime/tokenizer.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::deepseek_v4 {
namespace {

struct RuntimeConfig {
    std::int32_t vocab;
    std::int32_t hidden;
    std::int32_t layers;
    std::int32_t head_dim;
    std::int32_t index_head_dim;
    std::int32_t hc_mult;
    std::int32_t sliding_window;
    std::int32_t csa_rate;
    std::int32_t hca_rate;
    std::int32_t top_k;
    std::int32_t num_experts;
    std::int32_t max_seq;
    std::vector<std::int32_t> eos;
    std::vector<LayerKind> layer_kinds;
    std::vector<std::int32_t> hash_layers;
    std::vector<StageSpec> stages;
};

std::vector<char> require_section(const BundleReader& bundle, std::string_view name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("DeepSeek-V4 bundle section missing or empty: " +
                                 std::string(name));
    return bundle.read_section(name);
}

std::int32_t req_int(const nlohmann::json& obj, const char* key, std::int32_t min,
                     std::int32_t max) {
    if (!obj.contains(key))
        throw std::runtime_error(std::string("Missing DeepSeek-V4 runtime field: ") + key);
    const auto& v = obj.at(key);
    if (!v.is_number_integer() || v < min || v > max ||
        (v.is_number_unsigned() && v.get<std::uint64_t>() > static_cast<std::uint64_t>(max)))
        throw std::runtime_error(std::string("Invalid DeepSeek-V4 runtime field: ") + key);
    return v.get<std::int32_t>();
}

nlohmann::json parse_strict_json(const std::vector<char>& bytes) {
    if (std::find(bytes.begin(), bytes.end(), '\0') != bytes.end())
        throw std::runtime_error("DeepSeek-V4 runtime.json contains a NUL byte");
    std::vector<std::unordered_set<std::string>> stack;
    const auto cb = [&](int, nlohmann::json::parse_event_t ev, nlohmann::json& parsed) {
        if (ev == nlohmann::json::parse_event_t::object_start)
            stack.emplace_back();
        else if (ev == nlohmann::json::parse_event_t::object_end)
            stack.pop_back();
        else if (ev == nlohmann::json::parse_event_t::key &&
                 !stack.back().insert(parsed.get<std::string>()).second)
            throw std::runtime_error("Duplicate key in DeepSeek-V4 runtime.json");
        return true;
    };
    return nlohmann::json::parse(bytes.begin(), bytes.end(), cb);
}

RuntimeConfig parse_config(const BundleReader& bundle) {
    const auto raw = require_section(bundle, "runtime.json");
    const auto j = parse_strict_json(raw);
    if (!j.is_object() || req_int(j, "schema_version", 1, 1) != 1)
        throw std::runtime_error("Invalid DeepSeek-V4 runtime.json schema_version");

    RuntimeConfig cfg{};
    cfg.vocab = req_int(j, "vocab_size", 1, 1 << 21);
    cfg.hidden = req_int(j, "hidden_size", 2, 65536);
    cfg.layers = req_int(j, "num_hidden_layers", 1, 256);
    cfg.head_dim = req_int(j, "head_dim", 2, 2048);
    cfg.index_head_dim = req_int(j, "index_head_dim", 2, 2048);
    cfg.hc_mult = req_int(j, "hc_mult", 1, 64);
    cfg.sliding_window = req_int(j, "sliding_window", 2, 65536);
    cfg.csa_rate = req_int(j, "csa_compress_rate", 2, 1024);
    cfg.hca_rate = req_int(j, "hca_compress_rate", 2, 1024);
    cfg.top_k = req_int(j, "num_experts_per_tok", 1, 256);
    cfg.num_experts = req_int(j, "n_routed_experts", 1, 4096);
    cfg.max_seq = req_int(j, "max_sequence_length", 2, 1 << 20);

    const auto& eos = j.at("eos_token_ids");
    if (!eos.is_array() || eos.empty())
        throw std::runtime_error("Invalid DeepSeek-V4 eos_token_ids");
    std::unordered_set<std::int32_t> seen_eos;
    for (const auto& item : eos) {
        if (!item.is_number_integer() || item < 0 || item >= cfg.vocab)
            throw std::runtime_error("Out-of-range DeepSeek-V4 eos_token_id");
        const auto id = item.get<std::int32_t>();
        if (!seen_eos.insert(id).second)
            throw std::runtime_error("Duplicate DeepSeek-V4 eos_token_id");
        cfg.eos.push_back(id);
    }

    const auto& ltypes = j.at("layer_types");
    if (!ltypes.is_array() || ltypes.size() != static_cast<std::size_t>(cfg.layers))
        throw std::runtime_error("Invalid DeepSeek-V4 layer_types length");
    for (const auto& lt : ltypes) {
        if (!lt.is_string())
            throw std::runtime_error("Invalid DeepSeek-V4 layer_types entry");
        const auto s = lt.get<std::string>();
        if (s == "sliding_attention")
            cfg.layer_kinds.push_back(LayerKind::kSliding);
        else if (s == "compressed_sparse_attention")
            cfg.layer_kinds.push_back(LayerKind::kCsa);
        else if (s == "heavily_compressed_attention")
            cfg.layer_kinds.push_back(LayerKind::kHca);
        else
            throw std::runtime_error("Unknown DeepSeek-V4 layer_type: " + s);
    }

    const auto& hlayers = j.at("hash_layers");
    if (!hlayers.is_array())
        throw std::runtime_error("Invalid DeepSeek-V4 hash_layers");
    std::unordered_set<std::int32_t> seen_hash;
    for (const auto& item : hlayers) {
        if (!item.is_number_integer() || item < 0 || item >= cfg.layers)
            throw std::runtime_error("Invalid DeepSeek-V4 hash_layers entry");
        const auto l = item.get<std::int32_t>();
        if (!seen_hash.insert(l).second)
            throw std::runtime_error("Duplicate DeepSeek-V4 hash_layers entry");
        cfg.hash_layers.push_back(l);
    }

    const auto& stages = j.at("stages");
    if (!stages.is_array() || stages.empty())
        throw std::runtime_error("Invalid DeepSeek-V4 stages");
    std::int32_t expected_start = 0;
    for (const auto& st : stages) {
        if (!st.is_object() || !st.contains("plan") || !st.at("plan").is_string())
            throw std::runtime_error("Invalid DeepSeek-V4 stage entry");
        StageSpec spec;
        spec.plan_name = st.at("plan").get<std::string>();
        spec.start_layer = req_int(st, "start_layer", 0, cfg.layers - 1);
        spec.end_layer = req_int(st, "end_layer", spec.start_layer + 1, cfg.layers);
        if (spec.start_layer != expected_start)
            throw std::runtime_error("Non-contiguous DeepSeek-V4 stages");
        expected_start = spec.end_layer;
        for (std::int32_t l = spec.start_layer; l < spec.end_layer; ++l) {
            const auto kind = cfg.layer_kinds[static_cast<std::size_t>(l)];
            spec.has_csa = spec.has_csa || (kind == LayerKind::kCsa);
            spec.has_hca = spec.has_hca || (kind == LayerKind::kHca);
        }
        cfg.stages.push_back(std::move(spec));
    }
    if (expected_start != cfg.layers)
        throw std::runtime_error("DeepSeek-V4 stages do not cover all layers");
    return cfg;
}

void validate_stage(const ITrtModule& module, const RuntimeConfig& cfg, const StageSpec& stage,
                    bool is_last) {
    std::unordered_set<std::string> expected_in;
    std::unordered_set<std::string> expected_out;
    const auto check = [&](const std::string& name, DType dtype,
                           const std::vector<std::int64_t>& shape, bool input) {
        if (!(input ? module.has_input(name) : module.has_output(name)) ||
            module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape) {
            throw std::runtime_error("DeepSeek-V4 stage tensor mismatch: " + name);
        }
        if (input && module.input_is_dynamic(name)) {
            throw std::runtime_error("DeepSeek-V4 stage input must be static, not dynamic: " +
                                     name);
        }
        (input ? expected_in : expected_out).insert(name);
    };
    check("hidden", DType::kBFloat16, {1, cfg.hc_mult, cfg.hidden}, true);
    check("position_id", DType::kInt32, {1}, true);
    check("sliding_mask", DType::kFloat32, {1, cfg.sliding_window}, true);
    const std::int32_t max_csa = std::max(1, cfg.max_seq / cfg.csa_rate);
    const std::int32_t max_hca = std::max(1, cfg.max_seq / cfg.hca_rate);
    if (stage.has_csa) {
        check("csa_mask", DType::kFloat32, {1, max_csa + 1}, true);
        check("csa_emit_pos", DType::kInt32, {1}, true);
    }
    if (stage.has_hca) {
        check("hca_mask", DType::kFloat32, {1, max_hca + 1}, true);
        check("hca_emit_pos", DType::kInt32, {1}, true);
    }
    if (is_last)
        check("logits", DType::kFloat32, {1, cfg.vocab}, false);
    else
        check("next_hidden", DType::kBFloat16, {1, cfg.hc_mult, cfg.hidden}, false);
    for (std::int32_t l = stage.start_layer; l < stage.end_layer; ++l) {
        const auto kind = cfg.layer_kinds[static_cast<std::size_t>(l)];
        check(layer_tensor_name("sliding_kv", l), DType::kBFloat16,
              {cfg.sliding_window - 1, cfg.head_dim}, true);
        check(layer_tensor_name("present_kv", l), DType::kBFloat16, {1, cfg.head_dim}, false);
        if (kind == LayerKind::kCsa) {
            check(layer_tensor_name("comp_cache", l), DType::kBFloat16, {max_csa, cfg.head_dim},
                  true);
            check(layer_tensor_name("comp_buf_kv", l), DType::kBFloat16,
                  {cfg.csa_rate - 1, 2 * cfg.head_dim}, true);
            check(layer_tensor_name("comp_buf_gate", l), DType::kBFloat16,
                  {cfg.csa_rate - 1, 2 * cfg.head_dim}, true);
            check(layer_tensor_name("comp_prior_kv", l), DType::kBFloat16,
                  {cfg.csa_rate, cfg.head_dim}, true);
            check(layer_tensor_name("comp_prior_gate", l), DType::kFloat32,
                  {cfg.csa_rate, cfg.head_dim}, true);
            check(layer_tensor_name("idx_cache", l), DType::kBFloat16,
                  {max_csa, cfg.index_head_dim}, true);
            check(layer_tensor_name("idx_buf_kv", l), DType::kBFloat16,
                  {cfg.csa_rate - 1, 2 * cfg.index_head_dim}, true);
            check(layer_tensor_name("idx_buf_gate", l), DType::kBFloat16,
                  {cfg.csa_rate - 1, 2 * cfg.index_head_dim}, true);
            check(layer_tensor_name("idx_prior_kv", l), DType::kBFloat16,
                  {cfg.csa_rate, cfg.index_head_dim}, true);
            check(layer_tensor_name("idx_prior_gate", l), DType::kFloat32,
                  {cfg.csa_rate, cfg.index_head_dim}, true);
            check(layer_tensor_name("comp_step_kv", l), DType::kBFloat16, {1, 2 * cfg.head_dim},
                  false);
            check(layer_tensor_name("comp_step_gate", l), DType::kBFloat16, {1, 2 * cfg.head_dim},
                  false);
            check(layer_tensor_name("comp_emitted_kv", l), DType::kBFloat16, {1, cfg.head_dim},
                  false);
            check(layer_tensor_name("comp_emitted_ca_kv", l), DType::kBFloat16,
                  {cfg.csa_rate, cfg.head_dim}, false);
            check(layer_tensor_name("comp_emitted_ca_gate", l), DType::kFloat32,
                  {cfg.csa_rate, cfg.head_dim}, false);
            check(layer_tensor_name("idx_step_kv", l), DType::kBFloat16,
                  {1, 2 * cfg.index_head_dim}, false);
            check(layer_tensor_name("idx_step_gate", l), DType::kBFloat16,
                  {1, 2 * cfg.index_head_dim}, false);
            check(layer_tensor_name("idx_emitted_kv", l), DType::kBFloat16, {1, cfg.index_head_dim},
                  false);
            check(layer_tensor_name("idx_emitted_ca_kv", l), DType::kBFloat16,
                  {cfg.csa_rate, cfg.index_head_dim}, false);
            check(layer_tensor_name("idx_emitted_ca_gate", l), DType::kFloat32,
                  {cfg.csa_rate, cfg.index_head_dim}, false);
        } else if (kind == LayerKind::kHca) {
            check(layer_tensor_name("comp_cache", l), DType::kBFloat16, {max_hca, cfg.head_dim},
                  true);
            check(layer_tensor_name("comp_buf_kv", l), DType::kBFloat16,
                  {cfg.hca_rate - 1, cfg.head_dim}, true);
            check(layer_tensor_name("comp_buf_gate", l), DType::kBFloat16,
                  {cfg.hca_rate - 1, cfg.head_dim}, true);
            check(layer_tensor_name("comp_step_kv", l), DType::kBFloat16, {1, cfg.head_dim}, false);
            check(layer_tensor_name("comp_step_gate", l), DType::kBFloat16, {1, cfg.head_dim},
                  false);
            check(layer_tensor_name("comp_emitted_kv", l), DType::kBFloat16, {1, cfg.head_dim},
                  false);
        }
    }
    for (const auto l : cfg.hash_layers) {
        if (l >= stage.start_layer && l < stage.end_layer)
            check(layer_tensor_name("hash_experts", l), DType::kInt32, {cfg.top_k}, true);
    }
    if (module.input_info().size() != expected_in.size() ||
        module.output_info().size() != expected_out.size()) {
        throw std::runtime_error("DeepSeek-V4 stage has unexpected extra input or output tensors");
    }
}

std::vector<char> require_exact_section(const BundleReader& bundle, std::string_view name,
                                        std::size_t expected_bytes) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length != expected_bytes) {
        throw std::runtime_error("DeepSeek-V4 bundle section missing or size mismatch: " +
                                 std::string(name));
    }
    return bundle.read_section(name);
}

ITask* create(const FamilyContext& context) {
    if (context.reader.info().task != "text_continuation")
        throw std::invalid_argument("DeepSeek-V4 requires task=text_continuation");
    const auto cfg = parse_config(context.reader);
    const auto tok_bytes = require_section(context.reader, "tokenizer.json");
    auto tokenizer = Tokenizer::create({tok_bytes.data(), tok_bytes.size()});
    if (tokenizer->max_id() >= cfg.vocab)
        throw std::runtime_error("DeepSeek-V4 tokenizer ID exceeds vocab_size");
    for (const auto eos : cfg.eos) {
        if (eos > tokenizer->max_id())
            throw std::runtime_error("DeepSeek-V4 EOS ID exceeds tokenizer max_id");
    }

    const std::size_t embed_elems =
        static_cast<std::size_t>(cfg.vocab) * static_cast<std::size_t>(cfg.hidden);
    const std::size_t embed_bytes = embed_elems * sizeof(std::uint16_t);
    constexpr std::size_t kMaxEmbedBytes = 4ULL << 30;
    if (embed_bytes > kMaxEmbedBytes) {
        throw std::runtime_error("DeepSeek-V4 embeddings.bf16 exceeds host memory budget");
    }
    const auto* embed_sec = context.reader.find_section("embeddings.bf16");
    if (embed_sec == nullptr || embed_sec->length != embed_bytes) {
        throw std::runtime_error(
            "DeepSeek-V4 bundle section missing or size mismatch: embeddings.bf16");
    }
    std::vector<std::uint16_t> embeddings(embed_elems);
    constexpr std::size_t kChunkBytes = 16U
                                        << 20; // 16 MiB bounded chunk to avoid duplicating ~1 GiB
    auto* embed_dst = reinterpret_cast<char*>(embeddings.data());
    for (std::size_t off = 0; off < embed_bytes; off += kChunkBytes) {
        const std::size_t take = std::min(kChunkBytes, embed_bytes - off);
        const auto chunk = context.reader.read_section_range("embeddings.bf16", off, take);
        if (chunk.size() != take)
            throw std::runtime_error("DeepSeek-V4 short read on embeddings.bf16");
        std::memcpy(embed_dst + off, chunk.data(), take);
    }
    for (const std::uint16_t bits : embeddings) {
        if ((bits & 0x7F80U) == 0x7F80U)
            throw std::runtime_error("DeepSeek-V4 embeddings.bf16 contains NaN or Inf");
    }

    std::vector<std::int32_t> tid2eid;
    if (!cfg.hash_layers.empty()) {
        const std::size_t tid_elems = cfg.hash_layers.size() * static_cast<std::size_t>(cfg.vocab) *
                                      static_cast<std::size_t>(cfg.top_k);
        const auto tid_raw =
            require_exact_section(context.reader, "tid2eid.i32", tid_elems * sizeof(std::int32_t));
        tid2eid.resize(tid_elems);
        std::memcpy(tid2eid.data(), tid_raw.data(), tid_raw.size());
        for (const auto eid : tid2eid) {
            if (eid < 0 || eid >= cfg.num_experts)
                throw std::runtime_error("DeepSeek-V4 tid2eid entry out of range");
        }
    }

    // Load stages sequentially so only one serialized plan resides in host RAM at a time.
    std::vector<std::unique_ptr<ITrtModule>> stages;
    stages.reserve(cfg.stages.size());
    cudaStream_t shared_stream = nullptr;
    for (std::size_t i = 0; i < cfg.stages.size(); ++i) {
        const auto plan = require_section(context.reader, cfg.stages[i].plan_name);
        ModuleCreateOptions opts;
        opts.stream = shared_stream;
        auto mod = context.backend.create_module(plan.data(), plan.size(), opts);
        if (!mod || !mod->ok())
            throw std::runtime_error("Failed to load DeepSeek-V4 " + cfg.stages[i].plan_name);
        if (i == 0)
            shared_stream = mod->stream();
        else if (mod->stream() != shared_stream)
            throw std::runtime_error("DeepSeek-V4 stages must share one CUDA stream");
        validate_stage(*mod, cfg, cfg.stages[i], i + 1 == cfg.stages.size());
        mod->set_timing_label("DeepSeek-V4 " + cfg.stages[i].plan_name);
        stages.push_back(std::move(mod));
    }

    StateConfig scfg{cfg.layers,   cfg.head_dim, cfg.index_head_dim, cfg.sliding_window,
                     cfg.csa_rate, cfg.hca_rate, cfg.max_seq,        cfg.layer_kinds};
    auto state = std::make_unique<CacheState>(std::move(scfg), shared_stream);
    PipelineConfig pcfg{cfg.vocab,   cfg.hidden, cfg.hc_mult,     cfg.top_k,
                        cfg.max_seq, cfg.eos,    cfg.hash_layers, cfg.stages};
    return new Pipeline(std::move(stages), std::move(state), std::move(tokenizer),
                        std::move(embeddings), std::move(tid2eid), std::move(pcfg));
}

} // namespace
} // namespace trtmc::deepseek_v4

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("deepseek_v4 does not support --kv-cache-size");
    return trtmc::deepseek_v4::create(context);
}
