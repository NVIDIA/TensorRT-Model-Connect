/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llama/runtime/speculative/eagle3.h"

#include "families/llama/runtime/plugin_helpers.h"

#include <algorithm>
#include <numeric>
#include <stdexcept>

namespace trtmc::llama::speculative {
namespace {
void checked(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
std::shared_ptr<void> pinned(std::size_t bytes) {
    void* pointer = nullptr;
    checked(cudaMallocHost(&pointer, bytes));
    return {pointer, [](void* p) { cudaFreeHost(p); }};
}
struct PolicyTensor {
    const char* name;
    DType type;
    std::vector<int64_t> shape;
};
void check_policy(const ITrtModule& module, std::initializer_list<PolicyTensor> inputs,
                  std::initializer_list<PolicyTensor> outputs) {
    const auto in = module.input_info(), out = module.output_info();
    for (const auto& t : inputs)
        require_tensor(in, t.name, true, t.type, t.shape);
    for (const auto& t : outputs) {
        require_tensor(out, t.name, false, t.type, t.shape);
        if (!module.device_ptr(t.name))
            throw std::invalid_argument(std::string("EAGLE3 policy output has no storage: ") +
                                        t.name);
    }
}
void check_rows(const ITrtModule& module, const char* name, std::vector<int64_t> shape,
                int max_rows) {
    if (!module.input_is_dynamic(name) || module.optimization_profile_count() != 1)
        throw std::invalid_argument(std::string("invalid EAGLE3 dynamic policy input: ") + name);
    for (auto selector :
         {ProfileShapeSelector::kMin, ProfileShapeSelector::kOpt, ProfileShapeSelector::kMax}) {
        shape[0] = selector == ProfileShapeSelector::kMin ? 1 : max_rows;
        if (module.input_profile_shape(name, 0, selector) != shape)
            throw std::invalid_argument(std::string("invalid EAGLE3 policy row profile: ") + name);
    }
}
} // namespace

Eagle3::Eagle3(const FamilyContext& context, Engine& target, Engine& draft, int depth)
    : target_(target), draft_(draft), max_depth_(depth) {
    const auto& t = target.contract();
    if (depth < 1 || depth > (INT32_MAX - 1) / 2 || 2 * depth + 1 > t.query_limit(Phase::kDecode) ||
        depth + 1 > draft.contract().query_limit(Phase::kDecode))
        throw std::invalid_argument("EAGLE3 policy depth exceeds the decoder profiles");
    const auto i32 = DType::kInt32, f16 = DType::kFloat16;
    auto load = [&](const std::string& name) {
        auto module =
            load_engine(context.backend, require_section(context.reader, name), name.c_str());
        return module;
    };
    mapping_ = load("policy_mapping.plan");
    features_ = load("policy_features.plan");
    kv_ = load("policy_kv.plan");
    check_policy(*mapping_, {{"selection", i32, {1, 3}}},
                 {{"tokens", i32, {2}}, {"valid", i32, {1}}});
    check_policy(*features_,
                 {{"features", f16, {2 * depth + 1, t.feature_width}}, {"path", i32, {depth + 1}}},
                 {{"features_out", f16, {depth + 1, t.feature_width}}});
    check_rows(*features_, "features", {0, t.feature_width}, 2 * depth + 1);
    check_rows(*features_, "path", {0}, depth + 1);
    const std::vector<int64_t> cache{1, t.heads, t.capacity, t.dim},
        gathered{1, t.heads, depth + 1, t.dim};
    check_policy(
        *kv_,
        {{"k", f16, cache}, {"v", f16, cache}, {"start", i32, {1}}, {"path", i32, {depth + 1}}},
        {{"k_out", f16, gathered}, {"v_out", f16, gathered}});
    check_rows(*kv_, "path", {0}, depth + 1);
    for (int width : {1, 2}) {
        for (int level = 0; level <= depth; ++level) {
            const auto suffix = std::to_string(width) + "_" + std::to_string(level) + ".plan";
            prepare_[width - 1].push_back(load("policy_prepare_" + suffix));
            accept_[width - 1].push_back(load("policy_accept_" + suffix));
            const int rows = 1 + width * level;
            check_policy(*prepare_[width - 1].back(), {{"start", i32, {1}}},
                         {{"attention_mask", i32, {rows, t.capacity}},
                          {"position_id", i32, {rows}},
                          {"key_value_lengths", i32, {1}},
                          {"logits_all", i32, {rows}},
                          {"logits_last", i32, {1}}});
            const auto& accept = *accept_[width - 1].back();
            check_policy(
                accept,
                {{"tokens", i32, {rows}}, {"selection", i32, {rows, 2}}, {"limits", i32, {2}}},
                {{"path", i32, {level + 1}},
                 {"tokens_out", i32, {level + 1}},
                 {"bonus", i32, {1}},
                 {"status", i32, {4}}});
            if (level)
                require_tensor(accept.input_info(), "draft_valid", true, i32, {level});
        }
    }
    const auto stream = mapping_->stream();
    starts_ = DeviceTensor({depth + 1}, DType::kInt32, stream);
    tokens_ = DeviceTensor({2 * depth + 1}, DType::kInt32, stream);
    valid_ = DeviceTensor({depth}, DType::kInt32, stream);
    limits_ = DeviceTensor({2}, DType::kInt32, stream);
    root_ = DeviceTensor({1}, DType::kInt32, stream);
    sampled_features_ = DeviceTensor({depth + 1, target_.contract().feature_width}, DType::kFloat16,
                                     target_.stream());
    if (!starts_.ok() || !tokens_.ok() || !valid_.ok() || !limits_.ok() || !root_.ok() ||
        !sampled_features_.ok())
        throw std::runtime_error("device policy allocation failed");
    upload_ = pinned((depth + 4) * sizeof(std::int32_t));
    readback_ = pinned((depth + 5) * sizeof(std::int32_t));
    cudaEvent_t event = nullptr;
    checked(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));
    event_ = {event, [](void* p) { cudaEventDestroy(static_cast<cudaEvent_t>(p)); }};
}

Eagle3::~Eagle3() {
    // No borrowed buffer may be freed while queued model/policy work reads it.
    cudaStreamSynchronize(target_.stream());
    cudaStreamSynchronize(draft_.stream());
    mapping_->sync();
    features_->sync();
    kv_->sync();
    for (int width = 0; width < 2; ++width) {
        for (auto& module : prepare_[width])
            module->sync();
        for (auto& module : accept_[width])
            module->sync();
    }
}

void Eagle3::order(cudaStream_t consumer, cudaStream_t producer) {
    if (consumer == producer)
        return;
    auto event = static_cast<cudaEvent_t>(event_.get());
    checked(cudaEventRecord(event, producer));
    checked(cudaStreamWaitEvent(consumer, event, 0));
}

void Eagle3::prefill(const std::vector<std::int32_t>& prompt, int root,
                     FeatureView target_features) {
    if (prompt.empty() || prompt.size() > static_cast<std::size_t>(draft_.contract().capacity))
        throw std::invalid_argument("invalid EAGLE3 prefill span");
    root_on_device_ = false;
    std::vector<std::int32_t> shifted(prompt.begin() + 1, prompt.end());
    shifted.push_back(root);
    for (int start = 0; start < static_cast<int>(prompt.size());) {
        const int rows = std::min(draft_.contract().query_limit(Phase::kPrefill),
                                  static_cast<int>(prompt.size()) - start);
        std::vector<std::int32_t> parents(rows);
        std::iota(parents.begin(), parents.end(), -1);
        const auto result =
            draft_.run(Phase::kPrefill, {shifted.begin() + start, shifted.begin() + start + rows},
                       start, parents, false, target_features.slice(start, rows));
        draft_result_ = draft_.device_result(result.features);
        start += rows;
    }
}

ITrtModule& Eagle3::prepare(int width, int depth, int offset, cudaStream_t ready) {
    auto& module = *prepare_[width - 1][depth];
    order(module.stream(), ready);
    module.bind_external("start", static_cast<std::int32_t*>(starts_.data()) + offset);
    module.forward_device_async({});
    return module;
}

void Eagle3::propose(int root, int committed, int remaining, int width, bool ignore_eos) {
    const auto capacity = target_.contract().capacity;
    if ((width != 1 && width != 2) || committed < 0 || committed >= capacity || remaining < 1)
        throw std::invalid_argument("invalid EAGLE3 proposal extent");
    width_ = width;
    depth_ =
        std::min({max_depth_, remaining, (target_.contract().capacity - committed - 1) / width});
    rows_ = 1 + width * depth_;
    auto* upload = static_cast<std::int32_t*>(upload_.get());
    for (int offset = 0; offset <= max_depth_; ++offset)
        upload[offset] = committed + std::min(offset, capacity - committed);
    upload[max_depth_ + 1] = root;
    upload[max_depth_ + 2] = remaining;
    upload[max_depth_ + 3] = ignore_eos;
    const auto stream = mapping_->stream();
    // The prior feedback must consume the old start values before replacing
    // them. This stream dependency does not block the CPU drafting loop.
    order(stream, draft_result_.ready);
    order(stream, target_.stream()); // finish any previous tree commit before reusing starts_
    checked(cudaMemcpyAsync(starts_.data(), upload, (max_depth_ + 1) * sizeof(std::int32_t),
                            cudaMemcpyHostToDevice, stream));
    checked(cudaMemcpyAsync(limits_.data(), upload + max_depth_ + 2, 2 * sizeof(std::int32_t),
                            cudaMemcpyHostToDevice, stream));
    checked(cudaMemcpyAsync(
        tokens_.data(), root_on_device_ ? root_.data() : upload + max_depth_ + 1,
        sizeof(std::int32_t), root_on_device_ ? cudaMemcpyDeviceToDevice : cudaMemcpyHostToDevice,
        stream));
    for (int step = 0; step < depth_; ++step) {
        order(stream, draft_result_.ready);
        mapping_->bind_external("selection", const_cast<std::int32_t*>(draft_result_.selection));
        mapping_->forward_device_async({});
        auto* candidate = static_cast<std::int32_t*>(tokens_.data()) + 1 + step * width;
        checked(cudaMemcpyAsync(candidate, mapping_->device_ptr("tokens"),
                                width * sizeof(std::int32_t), cudaMemcpyDeviceToDevice, stream));
        checked(cudaMemcpyAsync(static_cast<std::int32_t*>(valid_.data()) + step,
                                mapping_->device_ptr("valid"), sizeof(std::int32_t),
                                cudaMemcpyDeviceToDevice, stream));
        if (step + 1 < depth_) {
            auto& metadata = prepare(1, 0, step, stream);
            order(draft_.stream(), metadata.stream());
            draft_result_ = draft_.run_device(
                candidate, 1, metadata, static_cast<std::int32_t*>(starts_.data()) + step, false,
                {}, draft_result_.features.slice(draft_result_.features.rows - 1, 1));
        }
    }
    // The sampled path reads these real proposals but verifies the target
    // with its ordinary one-row shape, preserving the native RNG sequence.
}

void Eagle3::propose_and_verify(int root, int committed, int remaining, int width,
                                bool ignore_eos) {
    propose(root, committed, remaining, width, ignore_eos);
    auto& metadata = prepare(width, depth_, 0, mapping_->stream());
    order(target_.stream(), metadata.stream());
    target_result_ = target_.run_device(static_cast<std::int32_t*>(tokens_.data()), rows_, metadata,
                                        static_cast<std::int32_t*>(starts_.data()), true);
}

Acceptance Eagle3::accept(int committed) {
    auto& module = *accept_[width_ - 1][depth_];
    order(module.stream(), target_result_.ready);
    module.bind_external("tokens", tokens_.data());
    module.bind_external("selection", const_cast<std::int32_t*>(target_result_.selection));
    module.bind_external("limits", limits_.data());
    if (depth_)
        module.bind_external("draft_valid", valid_.data());
    module.forward_device_async({});
    auto* host = static_cast<std::int32_t*>(readback_.get());
    checked(cudaMemcpyAsync(root_.data(), module.device_ptr("bonus"), sizeof(std::int32_t),
                            cudaMemcpyDeviceToDevice, module.stream()));
    checked(cudaMemcpyAsync(host, module.device_ptr("status"), 4 * sizeof(std::int32_t),
                            cudaMemcpyDeviceToHost, module.stream()));
    checked(cudaMemcpyAsync(host + 4, module.device_ptr("tokens_out"),
                            (depth_ + 1) * sizeof(std::int32_t), cudaMemcpyDeviceToHost,
                            module.stream()));
    module.sync();
    if (host[3] != 1)
        throw std::runtime_error("non-finite logits consumed by device policy");
    if (host[0] < 1 || host[0] > depth_ + 1 || host[1] < 1 || host[1] > host[0])
        throw std::runtime_error("invalid device acceptance status");
    root_on_device_ = true;
    if (width_ == 2) {
        order(kv_->stream(), module.stream());
        target_.commit_device(committed, static_cast<std::int32_t*>(starts_.data()),
                              static_cast<std::int32_t*>(module.device_ptr("path")), host[0], *kv_);
        order(target_.stream(), kv_->stream());
    }
    return {host[0], host[2] != 0, {host + 4, host + 4 + host[1]}};
}

void Eagle3::feedback(int length) {
    auto& accepted = *accept_[width_ - 1][depth_];
    order(features_->stream(), accepted.stream());
    features_->bind_external("features", const_cast<std::uint16_t*>(target_result_.features.data),
                             {rows_, target_.contract().feature_width});
    features_->bind_external("path", accepted.device_ptr("path"), {length});
    features_->forward_device_async({});
    auto& metadata = prepare(1, length - 1, 0, features_->stream());
    order(draft_.stream(), metadata.stream());
    draft_result_ =
        draft_.run_device(static_cast<std::int32_t*>(accepted.device_ptr("tokens_out")), length,
                          metadata, static_cast<std::int32_t*>(starts_.data()), false,
                          {static_cast<const std::uint16_t*>(features_->device_ptr("features_out")),
                           length, target_.contract().feature_width});
}

Acceptance Eagle3::sample(int root, int committed, int remaining, int width, bool ignore_eos,
                          LlamaISampler& sampler, const LlamaSamplingParams& params) {
    // Host sampling never borrows the prior greedy policy's device bonus.
    root_on_device_ = false;
    propose(root, committed, remaining, width, ignore_eos);
    std::vector<std::int32_t> proposed(rows_), valid(depth_);
    checked(cudaMemcpyAsync(proposed.data(), tokens_.data(), proposed.size() * sizeof(int32_t),
                            cudaMemcpyDeviceToHost, mapping_->stream()));
    if (depth_)
        checked(cudaMemcpyAsync(valid.data(), valid_.data(), valid.size() * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, mapping_->stream()));
    mapping_->sync();
    if (std::any_of(valid.begin(), valid.end(), [](int32_t value) { return value != 1; }))
        throw std::runtime_error("non-finite draft logits consumed by sampled policy");

    Acceptance result{0, false, {}};
    const int feature_width = target_.contract().feature_width;
    int current = root;
    for (int row = 0; row <= depth_; ++row) {
        const auto verified =
            target_.run(Phase::kDecode, {current}, committed + row, {-1}, false, {}, {}, true);
        checked(cudaMemcpyAsync(static_cast<std::uint16_t*>(sampled_features_.data()) +
                                    std::size_t(row) * feature_width,
                                verified.features.data,
                                std::size_t(feature_width) * sizeof(std::uint16_t),
                                cudaMemcpyDeviceToDevice, target_.stream()));
        ++result.length;
        // This draw is the next output even when it rejects the proposal.
        // Never redraw the same distribution at a block boundary.
        const int next = verified.sample(sampler, params);
        result.emitted.push_back(next);
        result.stopped =
            result.length >= remaining || (!ignore_eos && llama_is_eos_token(params, next));
        if (result.stopped || row == depth_)
            break;
        // Only the primary branch was extended by the draft. A sampled
        // secondary or rejected token becomes the next root; no stale
        // descendant or rejected K/V row is committed to the target.
        if (next != proposed[1 + row * width])
            break;
        current = next;
    }
    checked(cudaStreamSynchronize(target_.stream()));
    if (!result.stopped) {
        std::vector<std::int32_t> parents(result.length);
        std::iota(parents.begin(), parents.end(), -1);
        const auto feedback =
            draft_.run(Phase::kDecode, result.emitted, committed, parents, false,
                       {static_cast<const std::uint16_t*>(sampled_features_.data()), result.length,
                        feature_width});
        draft_result_ = draft_.device_result(feedback.features);
    }
    return result;
}

void Eagle3::finish() {
    checked(cudaStreamSynchronize(target_.stream()));
}

} // namespace trtmc::llama::speculative
