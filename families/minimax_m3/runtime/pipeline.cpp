/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/minimax_m3/runtime/pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#if TRTMC_MINIMAX_M3_HAS_PRECISION
#include "trtmc/byok.h"

#include <dlfcn.h>
#include <filesystem>
#include <mutex>
#endif

namespace trtmc::minimax_m3 {
namespace {
void load_precision() {
#if TRTMC_MINIMAX_M3_HAS_PRECISION
    static std::once_flag once;
    std::call_once(once, [] {
        static const int location_anchor = 0;
        Dl_info location{};
        if (!dladdr(&location_anchor, &location) || !location.dli_fname)
            throw std::runtime_error("minimax_m3 cannot locate its precision module");
        const auto library = std::filesystem::canonical(location.dli_fname).parent_path() /
                             "libtrtmc_minimax_m3_precision.so";
        trtmc::load_byok_kernel(library.string(), "run", "minimax_m3.gemma_norm");
        trtmc::load_byok_kernel(library.string(), "merge", "minimax_m3.moe_merge");
        trtmc::load_byok_kernel(library.string(), "scores", "minimax_m3.router_scores");
        trtmc::load_byok_kernel(library.string(), "attention", "minimax_m3.causal_attention");
        trtmc::load_byok_kernel(library.string(), "nv_input", "minimax_m3.nv_input");
        trtmc::load_byok_kernel(library.string(), "rope", "minimax_m3.rope");
        trtmc::load_byok_kernel(library.string(), "routing_weights", "minimax_m3.router_weights");
    });
#else
    throw std::runtime_error(
        "minimax_m3 precision module requires a native build with BYOK enabled");
#endif
}
const internal::ConfigField fields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, internal::ConfigValue{int64_t{2}},
     "Maximum greedy continuation tokens; prefix and output must fit the bundle capacity."}};
Tensor tensor(const std::vector<float>& value, std::vector<int64_t> shape) {
    std::size_t count = 1;
    for (auto dimension : shape) {
        if (dimension < 0 || (dimension != 0 && count > value.size() / dimension))
            throw std::runtime_error("minimax_m3 input tensor shape mismatch");
        count *= dimension;
    }
    if (count != value.size())
        throw std::runtime_error("minimax_m3 input tensor size mismatch");
    return {const_cast<float*>(value.data()), std::move(shape), DType::kFloat32};
}
std::vector<float> output(const TensorMap& values, const std::string& name, std::size_t size) {
    const auto& value = values.at(name);
    if (value.dtype != DType::kFloat32 || value.numel() != size || !value.data)
        throw std::runtime_error("minimax_m3 invalid TensorRT output: " + name);
    const auto* begin = static_cast<const float*>(value.data);
    std::vector<float> result(begin, begin + size);
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("minimax_m3 non-finite TensorRT output: " + name);
    return result;
}
} // namespace
Pipeline::Pipeline(BundleReader reader, IBackend& backend) : weights_(reader) {
    auto raw = reader.read_section("runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    capacity_ = config.at("max_sequence_length");
    eos_ = config.at("eos_token_ids").get<std::vector<int32_t>>();
    if (capacity_ < 2 || capacity_ > 128 || config.at("num_layers") != 60 ||
        config.at("precision") != "bf16" || config.at("hidden_size") != 6144 ||
        config.at("vocab_size") != 200064 || eos_.empty() ||
        config.value("nvfp4_input_scale", std::string{}) != "per_token" ||
        config.value("normalization", std::string{}) != "fp64_byok" ||
        config.value("rotary_precision", std::string{}) != "fp64")
        throw std::runtime_error("minimax_m3 bundle contract mismatch");
    load_precision();
    raw = reader.read_section("tokenizer.json");
    tokenizer_ = CreateBpeTokenizer(raw.data(), raw.size(), false);
    for (const std::string kind :
         {"embedding", "attention", "dense", "route", "expert", "merge", "head"}) {
        auto plan = reader.read_section(kind + ".plan");
        auto module = backend.create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error("minimax_m3 invalid " + kind + " engine");
        modules_.emplace(kind, std::move(module));
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, {fields, 1})};
}
std::vector<float> Pipeline::step(const std::string& engine, const std::vector<float>& hidden,
                                  const std::string& prefix, int n, int intermediate) {
    auto gate = weights_.projection(prefix + (engine == "expert" ? ".w1" : ".gate_proj"),
                                    intermediate, 6144);
    auto up =
        weights_.projection(prefix + (engine == "expert" ? ".w3" : ".up_proj"), intermediate, 6144);
    auto down = weights_.projection(prefix + (engine == "expert" ? ".w2" : ".down_proj"), 6144,
                                    intermediate);
    TensorMap inputs{{"hidden", tensor(hidden, {n, 6144})},
                     {"gate", tensor(gate, {intermediate, 6144})},
                     {"up", tensor(up, {intermediate, 6144})},
                     {"down", tensor(down, {6144, intermediate})}};
    std::vector<float> norm;
    if (engine == "dense") {
        norm = weights_.values(prefix.substr(0, prefix.size() - 4) +
                               ".post_attention_layernorm.weight");
        inputs.emplace("norm", tensor(norm, {6144}));
    }
    return output(modules_.at(engine)->forward(inputs), "result",
                  static_cast<std::size_t>(n) * 6144);
}
std::vector<float>
Pipeline::logits(const std::vector<int32_t>& ids,
                 const std::function<void(int, const std::vector<float>&)>& observer) {
    if (ids.empty() || ids.size() > static_cast<std::size_t>(capacity_))
        throw std::invalid_argument("minimax_m3 invalid prefix length");
    for (auto id : ids)
        if (id < 0 || id >= 200064)
            throw std::invalid_argument("minimax_m3 input token outside vocabulary");
    const int n = static_cast<int>(ids.size());
    auto embedding = weights_.projection("language_model.model.embed_tokens", 200064, 6144);
    Tensor token_input{const_cast<int32_t*>(ids.data()), {n}, DType::kInt32};
    auto hidden =
        output(modules_.at("embedding")
                   ->forward({{"ids", token_input}, {"weight", tensor(embedding, {200064, 6144})}}),
               "result", static_cast<std::size_t>(n) * 6144);
    embedding.clear();
    embedding.shrink_to_fit();
    for (int layer = 0; layer < 60; ++layer) {
        const auto prefix = "language_model.model.layers." + std::to_string(layer);
        {
            auto norm = weights_.values(prefix + ".input_layernorm.weight");
            auto qnorm = weights_.values(prefix + ".self_attn.q_norm.weight");
            auto knorm = weights_.values(prefix + ".self_attn.k_norm.weight");
            auto query = weights_.projection(prefix + ".self_attn.q_proj", 8192, 6144);
            auto key = weights_.projection(prefix + ".self_attn.k_proj", 512, 6144);
            auto value = weights_.projection(prefix + ".self_attn.v_proj", 512, 6144);
            auto projected = weights_.projection(prefix + ".self_attn.o_proj", 6144, 8192);
            hidden = output(modules_.at("attention")
                                ->forward({{"hidden", tensor(hidden, {n, 6144})},
                                           {"norm", tensor(norm, {6144})},
                                           {"qnorm", tensor(qnorm, {128})},
                                           {"knorm", tensor(knorm, {128})},
                                           {"query", tensor(query, {8192, 6144})},
                                           {"key", tensor(key, {512, 6144})},
                                           {"value", tensor(value, {512, 6144})},
                                           {"output", tensor(projected, {6144, 8192})}}),
                            "result", static_cast<std::size_t>(n) * 6144);
        }
        if (layer < 3) {
            hidden = step("dense", hidden, prefix + ".mlp", n, 12288);
            if (observer)
                observer(layer, hidden);
            continue;
        }
        const auto moe = prefix + ".block_sparse_moe";
        TensorMap routed;
        {
            auto norm = weights_.values(prefix + ".post_attention_layernorm.weight");
            auto router = weights_.projection(moe + ".gate", 128, 6144);
            auto bias = weights_.values(moe + ".e_score_correction_bias");
            auto gate = weights_.projection(moe + ".shared_experts.gate_proj", 3072, 6144);
            auto up = weights_.projection(moe + ".shared_experts.up_proj", 3072, 6144);
            auto down = weights_.projection(moe + ".shared_experts.down_proj", 6144, 3072);
            routed = modules_.at("route")->forward({{"hidden", tensor(hidden, {n, 6144})},
                                                    {"norm", tensor(norm, {6144})},
                                                    {"router", tensor(router, {128, 6144})},
                                                    {"bias", tensor(bias, {128})},
                                                    {"gate", tensor(gate, {3072, 6144})},
                                                    {"up", tensor(up, {3072, 6144})},
                                                    {"down", tensor(down, {6144, 3072})}});
        }
        auto normalized = output(routed, "normalized", static_cast<std::size_t>(n) * 6144);
        auto base = output(routed, "base", static_cast<std::size_t>(n) * 6144);
        auto routing_weights = output(routed, "weights", static_cast<std::size_t>(n) * 4);
        const auto& id_tensor = routed.at("ids");
        if (id_tensor.dtype != DType::kInt32 ||
            id_tensor.numel() != static_cast<std::size_t>(n) * 4 || !id_tensor.data)
            throw std::runtime_error("minimax_m3 invalid expert routing output");
        const auto* expert_ids = static_cast<const int32_t*>(id_tensor.data);
        std::vector<std::vector<int>> groups(128);
        for (int row = 0; row < n * 4; ++row) {
            if (expert_ids[row] < 0 || expert_ids[row] >= 128)
                throw std::runtime_error("minimax_m3 invalid expert ID");
            groups[expert_ids[row]].push_back(row);
        }
        std::vector<float> contributions(static_cast<std::size_t>(n) * 4 * 6144);
        for (int expert = 0; expert < 128; ++expert) {
            const auto& rows = groups[expert];
            if (rows.empty())
                continue;
            std::vector<float> gathered(rows.size() * 6144);
            for (std::size_t r = 0; r < rows.size(); ++r)
                std::memcpy(gathered.data() + r * 6144, normalized.data() + (rows[r] / 4) * 6144,
                            6144 * sizeof(float));
            auto values = step("expert", gathered, moe + ".experts." + std::to_string(expert),
                               static_cast<int>(rows.size()), 3072);
            for (std::size_t r = 0; r < rows.size(); ++r)
                std::memcpy(contributions.data() + rows[r] * 6144, values.data() + r * 6144,
                            6144 * sizeof(float));
        }
        hidden =
            output(modules_.at("merge")->forward({{"base", tensor(base, {n, 6144})},
                                                  {"residual", tensor(hidden, {n, 6144})},
                                                  {"weights", tensor(routing_weights, {n, 4})},
                                                  {"values", tensor(contributions, {n, 4, 6144})}}),
                   "result", static_cast<std::size_t>(n) * 6144);
        if (observer)
            observer(layer, hidden);
    }
    auto norm = weights_.values("language_model.model.norm.weight");
    auto head = weights_.projection("language_model.lm_head", 200064, 6144);
    return output(modules_.at("head")->forward({{"hidden", tensor(hidden, {n, 6144})},
                                                {"norm", tensor(norm, {6144})},
                                                {"weight", tensor(head, {200064, 6144})}}),
                  "logits", 200064);
}
TextResult Pipeline::generate_ids(std::vector<int32_t> ids, int count) {
    if (ids.empty() || count < 1 || ids.size() > static_cast<std::size_t>(capacity_) ||
        static_cast<std::size_t>(count) > static_cast<std::size_t>(capacity_) - ids.size())
        throw std::invalid_argument(
            "minimax_m3 prefix and requested output must fit 2..128 bundle capacity");
    for (auto id : ids)
        if (id < 0 || id >= 200064)
            throw std::invalid_argument("minimax_m3 input token outside vocabulary");
    const auto begin = std::chrono::steady_clock::now();
    TextResult result;
    for (int step = 0; step < count; ++step) {
        auto values = logits(ids);
        const auto next =
            static_cast<int32_t>(std::max_element(values.begin(), values.end()) - values.begin());
        if (std::find(eos_.begin(), eos_.end(), next) != eos_.end())
            break;
        result.token_ids.push_back(next);
        ids.push_back(next);
    }
    result.text = tokenizer_->decode(result.token_ids);
    result.decode_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    return result;
}
TextResult Pipeline::run(const internal::TextContinuationRequest& request,
                         internal::ConfigView config) {
    internal::validate_config({fields, 1}, config);
    const auto count = *internal::config_get<int64_t>(config, {fields, 1}, "max_new_tokens");
    if (count < 1 || count > capacity_)
        throw internal::ConfigError("minimax_m3 invalid max_new_tokens");
    std::vector<int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix))
        ids = tokenizer_->encode(std::string(*text));
    else {
        auto span = std::get<Span<const int32_t>>(request.prefix);
        ids.assign(span.begin(), span.end());
    }
    return generate_ids(std::move(ids), static_cast<int>(count));
}
} // namespace trtmc::minimax_m3
