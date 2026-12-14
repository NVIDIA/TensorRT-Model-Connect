/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/minimax_m2/runtime/pipeline.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace trtmc::minimax_m2 {
namespace {
const internal::ConfigField fields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, internal::ConfigValue{int64_t{2}},
     "Greedy continuation length; prefix and output must fit the bundle capacity."}};
Tensor tensor(const std::vector<float>& value, std::vector<int64_t> shape) {
    std::size_t count = 1;
    for (auto dimension : shape) {
        if (dimension < 0 || (dimension != 0 && count > value.size() / dimension))
            throw std::runtime_error("minimax_m2 input shape mismatch");
        count *= dimension;
    }
    if (count != value.size())
        throw std::runtime_error("minimax_m2 input size mismatch");
    return {const_cast<float*>(value.data()), std::move(shape), DType::kFloat32};
}
std::vector<float> output(const TensorMap& values, const std::string& name, std::size_t count) {
    const auto& tensor = values.at(name);
    if (tensor.dtype != DType::kFloat32 || tensor.numel() != count || !tensor.data)
        throw std::runtime_error("minimax_m2 invalid output: " + name);
    const auto* data = static_cast<const float*>(tensor.data);
    std::vector<float> result(data, data + count);
    if (!std::all_of(result.begin(), result.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("minimax_m2 non-finite output: " + name);
    return result;
}
} // namespace
Pipeline::Pipeline(BundleReader reader, IBackend& backend) : weights_(reader) {
    auto raw = reader.read_section("runtime.json");
    const auto config = nlohmann::json::parse(raw.begin(), raw.end());
    capacity_ = config.at("max_sequence_length");
    eos_ = config.at("eos_token_ids").get<std::vector<int32_t>>();
    if (capacity_ < 2 || capacity_ > 128 || config.at("num_layers") != 62 ||
        config.at("hidden_size") != 3072 || config.at("vocab_size") != 200064 ||
        config.at("precision") != "fp32" ||
        config.at("weight_semantics") != "fp8_e4m3_128x128_dequantized_fp32" || eos_.empty() ||
        !std::all_of(eos_.begin(), eos_.end(), [](int id) { return id >= 0 && id < 200064; }))
        throw std::runtime_error("minimax_m2 bundle contract mismatch");
    raw = reader.read_section("tokenizer.json");
    tokenizer_ = CreateBpeTokenizer(raw.data(), raw.size(), false);
    if (!tokenizer_)
        throw std::runtime_error("minimax_m2 requires its BPE tokenizer");
    for (const std::string kind : {"embedding", "attention", "route", "expert", "merge", "head"}) {
        const auto plan = reader.read_section(kind + ".plan");
        auto module = backend.create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error("minimax_m2 invalid " + kind + " engine");
        modules_.emplace(kind, std::move(module));
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::ITextContinuation>(*this, {fields, 1})};
}
std::vector<float> Pipeline::step(const std::string& engine, const std::vector<float>& hidden,
                                  const std::string& prefix, int n, int intermediate) {
    auto gate = weights_.projection(prefix + ".w1", intermediate, 3072);
    auto up = weights_.projection(prefix + ".w3", intermediate, 3072);
    auto down = weights_.projection(prefix + ".w2", 3072, intermediate);
    return output(modules_.at(engine)->forward({{"hidden", tensor(hidden, {n, 3072})},
                                                {"gate", tensor(gate, {intermediate, 3072})},
                                                {"up", tensor(up, {intermediate, 3072})},
                                                {"down", tensor(down, {3072, intermediate})}}),
                  "result", static_cast<std::size_t>(n) * 3072);
}
std::vector<float>
Pipeline::logits(const std::vector<int32_t>& ids,
                 const std::function<void(int, const std::vector<float>&)>& observer) {
    if (ids.empty() || ids.size() > static_cast<std::size_t>(capacity_) ||
        !std::all_of(ids.begin(), ids.end(), [](int id) { return id >= 0 && id < 200064; }))
        throw std::invalid_argument("minimax_m2 invalid token prefix");
    const int n = static_cast<int>(ids.size());
    std::vector<float> hidden;
    {
        auto embedding = weights_.projection("model.embed_tokens", 200064, 3072);
        Tensor token_ids{const_cast<int32_t*>(ids.data()), {n}, DType::kInt32};
        hidden = output(
            modules_.at("embedding")
                ->forward({{"ids", token_ids}, {"weight", tensor(embedding, {200064, 3072})}}),
            "result", static_cast<std::size_t>(n) * 3072);
    }
    for (int layer = 0; layer < 62; ++layer) {
        const auto prefix = "model.layers." + std::to_string(layer);
        {
            const auto norm = weights_.values(prefix + ".input_layernorm.weight");
            const auto qnorm = weights_.values(prefix + ".self_attn.q_norm.weight");
            const auto knorm = weights_.values(prefix + ".self_attn.k_norm.weight");
            const auto q = weights_.projection(prefix + ".self_attn.q_proj", 6144, 3072);
            const auto k = weights_.projection(prefix + ".self_attn.k_proj", 1024, 3072);
            const auto v = weights_.projection(prefix + ".self_attn.v_proj", 1024, 3072);
            const auto o = weights_.projection(prefix + ".self_attn.o_proj", 3072, 6144);
            hidden = output(modules_.at("attention")
                                ->forward({{"hidden", tensor(hidden, {n, 3072})},
                                           {"norm", tensor(norm, {1, 3072})},
                                           {"qnorm", tensor(qnorm, {1, 6144})},
                                           {"knorm", tensor(knorm, {1, 1024})},
                                           {"query", tensor(q, {6144, 3072})},
                                           {"key", tensor(k, {1024, 3072})},
                                           {"value", tensor(v, {1024, 3072})},
                                           {"output", tensor(o, {3072, 6144})}}),
                            "result", static_cast<std::size_t>(n) * 3072);
        }
        const auto moe = prefix + ".block_sparse_moe";
        TensorMap routed;
        {
            const auto norm = weights_.values(prefix + ".post_attention_layernorm.weight");
            const auto router = weights_.projection(moe + ".gate", 256, 3072);
            const auto bias = weights_.values(moe + ".e_score_correction_bias");
            routed = modules_.at("route")->forward({{"hidden", tensor(hidden, {n, 3072})},
                                                    {"norm", tensor(norm, {1, 3072})},
                                                    {"router", tensor(router, {256, 3072})},
                                                    {"bias", tensor(bias, {1, 256})}});
        }
        const auto normalized = output(routed, "normalized", static_cast<std::size_t>(n) * 3072);
        const auto routing_weights = output(routed, "weights", static_cast<std::size_t>(n) * 8);
        const auto& route_ids = routed.at("ids");
        if (route_ids.dtype != DType::kInt32 ||
            route_ids.numel() != static_cast<std::size_t>(n) * 8 || !route_ids.data)
            throw std::runtime_error("minimax_m2 invalid routing indices");
        const auto* selected = static_cast<const int32_t*>(route_ids.data);
        std::vector<std::vector<std::size_t>> expert_rows(256);
        for (std::size_t row = 0; row < static_cast<std::size_t>(n) * 8; ++row) {
            if (selected[row] < 0 || selected[row] >= 256)
                throw std::runtime_error("minimax_m2 router selected invalid expert");
            expert_rows[selected[row]].push_back(row);
        }
        std::vector<float> contributions(static_cast<std::size_t>(n) * 8 * 3072);
        for (int expert = 0; expert < 256; ++expert) {
            const auto& rows = expert_rows[expert];
            if (rows.empty())
                continue;
            std::vector<float> gathered(rows.size() * 3072);
            for (std::size_t r = 0; r < rows.size(); ++r)
                std::memcpy(gathered.data() + r * 3072, normalized.data() + (rows[r] / 8) * 3072,
                            3072 * sizeof(float));
            const auto values = step("expert", gathered, moe + ".experts." + std::to_string(expert),
                                     static_cast<int>(rows.size()), 1536);
            for (std::size_t r = 0; r < rows.size(); ++r)
                std::memcpy(contributions.data() + rows[r] * 3072, values.data() + r * 3072,
                            3072 * sizeof(float));
        }
        hidden =
            output(modules_.at("merge")->forward({{"residual", tensor(hidden, {n, 3072})},
                                                  {"weights", tensor(routing_weights, {n, 8})},
                                                  {"values", tensor(contributions, {n, 8, 3072})}}),
                   "result", static_cast<std::size_t>(n) * 3072);
        if (observer)
            observer(layer, hidden);
    }
    const auto norm = weights_.values("model.norm.weight");
    const auto head = weights_.projection("lm_head", 200064, 3072);
    return output(modules_.at("head")->forward({{"hidden", tensor(hidden, {n, 3072})},
                                                {"norm", tensor(norm, {1, 3072})},
                                                {"weight", tensor(head, {200064, 3072})}}),
                  "logits", 200064);
}
TextResult Pipeline::generate_ids(std::vector<int32_t> ids, int count) {
    if (ids.empty() || count < 1 || ids.size() > static_cast<std::size_t>(capacity_) ||
        static_cast<std::size_t>(count) > static_cast<std::size_t>(capacity_) - ids.size())
        throw std::invalid_argument("minimax_m2 prefix and output exceed bundle capacity");
    const auto begin = std::chrono::steady_clock::now();
    TextResult result;
    for (int step = 0; step < count; ++step) {
        const auto values = logits(ids);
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
        throw internal::ConfigError("minimax_m2 invalid max_new_tokens");
    const auto max_prefix = static_cast<std::size_t>(capacity_ - count);
    std::vector<int32_t> ids;
    if (const auto* text = std::get_if<std::string_view>(&request.prefix))
        ids = tokenizer_->encode(*text, max_prefix);
    else {
        auto span = std::get<Span<const int32_t>>(request.prefix);
        if (span.size() > max_prefix)
            throw std::invalid_argument("minimax_m2 prefix and output exceed bundle capacity");
        ids.assign(span.begin(), span.end());
    }
    return generate_ids(std::move(ids), static_cast<int>(count));
}
} // namespace trtmc::minimax_m2
