/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llama/runtime/speculative/engine.h"
#include "families/llama/runtime/speculative/pipeline.h"

#include <iostream>
#include <stdexcept>

namespace {
template <typename F>
void expect_invalid(F&& call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error("invalid contract or result was accepted");
}
void check_continuation_controls() {
    using namespace trtmc::llama::speculative;
    if (continuation_budget(-1) != 128 || continuation_budget(0) != 128 ||
        continuation_budget(7) != 7)
        throw std::runtime_error("EAGLE3 continuation budget differs from its declaration");
    trtmc::LlamaSamplingParams options;
    options.eos_token_id = 6;
    Acceptance middle{3, false, {4, 6, 7}};
    apply_greedy_stops(middle, options);
    if (!middle.stopped || middle.emitted != std::vector<int32_t>{4, 6})
        throw std::runtime_error("greedy EAGLE3 did not stop inside a verified chunk");
    options.eos_token_ids = {2, 3};
    Acceptance no_match{3, false, {4, 6, 7}};
    apply_greedy_stops(no_match, options);
    if (no_match.stopped || no_match.emitted != std::vector<int32_t>{4, 6, 7})
        throw std::runtime_error("greedy EAGLE3 stopped on a replaced checkpoint token");
    Acceptance exhausted{1, true, {7}};
    apply_greedy_stops(exhausted, options);
    if (!exhausted.stopped)
        throw std::runtime_error("EOS replacement lost the output budget");
}
void check_engine_storage() {
    using namespace trtmc;
    using namespace trtmc::llama::speculative;
    const Contract c{2, 4, 1, 4, 16, 32, 8, 12, true};
    const std::vector<int64_t> cache{1, 1, 32, 4};
    const ExecutionProfile profile{{1, 2, 8}, {1, 1, 1}};
    std::vector<TensorInfo> in{{"token_id", {2}, DType::kInt32, true},
                               {"position_id", {2}, DType::kInt32, true},
                               {"attention_mask", {2, 32}, DType::kInt32, true},
                               {"logits_indices", {1}, DType::kInt32, true},
                               {"key_value_lengths", {1}, DType::kInt32, true},
                               {"cache_write_indices", {1}, DType::kInt32, true},
                               {"target_features", {2, 12}, DType::kFloat16, true},
                               {"draft_features", {2, 4}, DType::kFloat16, true}};
    std::vector<TensorInfo> out{{"logits", {1, 16}, DType::kFloat32, false},
                                {"features", {8, 4}, DType::kFloat16, false}};
    for (int layer = 0; layer < c.layers; ++layer) {
        for (const char* kind : {"k", "v"}) {
            const auto suffix = std::string(kind) + "_" + std::to_string(layer);
            in.push_back({"cache_" + suffix, cache, DType::kFloat16, true});
            out.push_back({"present_" + suffix, cache, DType::kFloat16, false});
        }
    }
    c.validate_tensors(in, out, profile);
    auto broken = in;
    broken[6].dtype = DType::kFloat32;
    expect_invalid([&] { c.validate_tensors(broken, out, profile); });
    broken = in;
    broken[7].shape = {2, 12};
    expect_invalid([&] { c.validate_tensors(broken, out, profile); });
    broken = in;
    broken.back().shape = {1, 1, 16, 4};
    expect_invalid([&] { c.validate_tensors(broken, out, profile); });
    broken = out;
    broken.back().is_input = true;
    expect_invalid([&] { c.validate_tensors(in, broken, profile); });
    broken = out;
    broken[1].shape = {2, 4};
    expect_invalid([&] { c.validate_tensors(in, broken, profile); });
    broken = out;
    broken[0].dtype = DType::kFloat16;
    expect_invalid([&] { c.validate_tensors(in, broken, profile); });
    c.validate_tensors(in, out, profile);
}

template <typename F>
void expect_bad_integer(F&& call) {
    try {
        call();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("out-of-range speculative integer was narrowed");
}
} // namespace

int main() {
    using namespace trtmc::llama::speculative;
    try {
        auto manifest = nlohmann::json::parse(R"({
          "version":1,"role":"target","precision":"fp16",
          "cache_layout":"batch_heads_capacity_dim","cache_update":"aliased_contiguous_append",
          "layers":32,"hidden_size":4096,"kv_heads":8,"head_dim":128,"vocab_size":128256,
          "capacity":2048,"max_query":1024,"feature_width":12288,
          "execution_profiles":[
            {"phase":"prefill","query":[1,1024,1024],"logits":[1,1,1]},
            {"phase":"decode","query":[1,5,9],"logits":[1,5,9]}]})");
        check_engine_storage();
        check_continuation_controls();
        for (const auto* field : {"layers", "hidden_size", "kv_heads", "head_dim", "vocab_size",
                                  "capacity", "max_query", "feature_width"}) {
            auto invalid = manifest;
            invalid[field] = (std::uint64_t{1} << 32) + manifest.at(field).get<std::uint64_t>();
            expect_bad_integer([&] { (void)Contract::parse(invalid); });
        }
        auto invalid = manifest;
        invalid["execution_profiles"][1]["query"][2] = (std::uint64_t{1} << 32) + 9;
        expect_bad_integer([&] { (void)Contract::parse(invalid); });
        invalid = manifest;
        invalid["kv_heads"] = INT32_MAX;
        invalid["head_dim"] = INT32_MAX;
        expect_invalid([&] { (void)Contract::parse(invalid); });
        auto contract = Contract::parse(manifest);
        if (contract.query_limit(Phase::kPrefill) != 1024 ||
            contract.query_limit(Phase::kDecode) != 9)
            throw std::runtime_error("phase query limits are not independent");
        manifest["execution_profiles"][0]["phase"] = "decode";
        expect_invalid([&] { Contract::parse(manifest); });
        manifest["execution_profiles"][0]["phase"] = "prefill";
        manifest["execution_profiles"][1]["query"] = {1, 5, 9, 64};
        expect_invalid([&] { Contract::parse(manifest); });
        manifest.erase("execution_profiles");
        manifest["max_query"] = 64;
        contract = Contract::parse(manifest);
        if (contract.query_limit(Phase::kPrefill) != 64 ||
            contract.query_limit(Phase::kDecode) != 64)
            throw std::runtime_error("single-profile contract changed");
        manifest["version"] = 2;
        expect_invalid([&] { Contract::parse(manifest); });
        manifest["version"] = 1;
        manifest["role"] = "draft";
        manifest["vocab_size"] = 1;
        expect_invalid([&] { Contract::parse(manifest); });

        // GPU selection/path algorithms have independent oracle tests in
        // selection_gpu.py and device_policy_gpu.py. Check the readback ABI here.
        StepResult result;
        result.vocab = 4;
        result.ranks = 1;
        result.selection = {2, 1, 0, 0, 1, 1};
        if (result.token() != 2 || result.token(2) != 1)
            throw std::runtime_error("compact selection row order changed");
        expect_invalid([&] { result.token(1); }); // consumed non-finite row
        expect_invalid([&] { result.token(-1); });
        expect_invalid([&] { result.token(3); });
        expect_invalid([&] { result.token(0, 1); });
        result.ranks = 2;
        result.selection = {1, 2, 1};
        if (result.token() != 1 || result.token(0, 1) != 2)
            throw std::runtime_error("compact draft rank order changed");
        result.selection[0] = 4;
        expect_invalid([&] { result.token(); });
        result.selection[0] = -1;
        expect_invalid([&] { result.token(); });
        result.selection.clear();
        expect_invalid([&] { result.token(); });

        result.ranks = 1;
        result.selection = {2, 1};
        result.logits = {0.1F, 0.2F, 0.8F, -0.4F};
        trtmc::LlamaSamplingParams params;
        params.top_k = 4;
        params.seed = 19;
        auto sampled = trtmc::create_llama_sampler(params);
        auto reference = trtmc::create_llama_sampler(params);
        bool non_greedy = false;
        for (int i = 0; i < 32; ++i) {
            const auto actual = result.sample(*sampled, params);
            if (actual != reference->sample(result.logits.data(), 4, params).token_id)
                throw std::runtime_error("sampled step changes native sampler draws");
            non_greedy |= actual != 2;
        }
        if (!non_greedy)
            throw std::runtime_error("sampled step test never leaves argmax");
        result.selection[1] = 0;
        expect_invalid([&] { result.sample(*sampled, params); });
        result.selection[1] = 1;
        result.logits.clear();
        expect_invalid([&] { result.sample(*sampled, params); });

        std::uint16_t feature_data[12]{};
        FeatureView features{feature_data, 3, 4};
        const auto last = features.slice(2, 1);
        if (last.data != feature_data + 8 || last.rows != 1 || last.width != 4)
            throw std::runtime_error("device feature row offset changed");
        expect_invalid([&] { features.slice(2, 2); });
        std::cout << "speculative contract tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
