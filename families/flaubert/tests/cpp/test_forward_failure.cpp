/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/flaubert/runtime/plugin.cpp"

#include <iostream>
#include <string_view>

#if defined(__SANITIZE_ADDRESS__)
#include <sanitizer/asan_interface.h>
#endif

namespace {

using namespace trtmc;

struct Probe {
    int calls{0};
    int syncs{0};
    bool inputs_live_during_sync{false};
    bool sync_fails{false};
#if defined(__SANITIZE_ADDRESS__)
    bool inputs_live_at_teardown{false};
#endif
};

class FailingModule final : public ITrtModule {
  public:
    explicit FailingModule(Probe& probe) : probe_(probe) {}

#if defined(__SANITIZE_ADDRESS__)
    ~FailingModule() override {
        if (probe_.sync_fails && probe_.syncs == 1) {
            probe_.inputs_live_at_teardown =
                !__asan_address_is_poisoned(ids_) && !__asan_address_is_poisoned(mask_);
        }
    }
#endif

    TensorMap forward(const TensorMap& inputs) override {
        ++probe_.calls;
        ids_ = static_cast<const std::int32_t*>(inputs.at("input_ids").data);
        mask_ = static_cast<const std::int32_t*>(inputs.at("attention_mask").data);
        throw std::runtime_error("enqueue failed");
    }

    void sync() override {
        ++probe_.syncs;
        probe_.inputs_live_during_sync = ids_[0] == 5 && mask_[0] == 1;
        if (probe_.sync_fails)
            throw std::runtime_error("sync failed");
    }

    DeviceTensorMap forward_device(const DeviceTensorMap&) override {
        throw std::logic_error("unexpected device forward");
    }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return std::vector<TensorInfo>(2); }
    std::vector<TensorInfo> output_info() const override { return std::vector<TensorInfo>(1); }
    bool has_input(const std::string&) const override { return true; }
    bool has_output(const std::string&) const override { return true; }
    DType tensor_dtype(const std::string& name) const override {
        return name == "logits" ? DType::kFloat32 : DType::kInt32;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        return name == "logits" ? std::vector<int64_t>{2, 8} : std::vector<int64_t>{2};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {2};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    Probe& probe_;
    const std::int32_t* ids_{nullptr};
    const std::int32_t* mask_{nullptr};
};

bool rejects_with(flaubert::Pipeline& pipeline, std::string_view expected) {
    const std::int32_t ids[]{5};
    try {
        (void)pipeline.run({Span<const std::int32_t>(ids)}, {});
    } catch (const std::runtime_error& error) {
        return std::string_view(error.what()) == expected;
    }
    return false;
}

} // namespace

int main() {
    for (const bool sync_fails : {false, true}) {
        Probe probe{};
        probe.sync_fails = sync_fails;
        {
            flaubert::Pipeline pipeline(std::make_unique<FailingModule>(probe), {2, 8, 0, 5});
            if (!rejects_with(pipeline, "enqueue failed") ||
                !rejects_with(pipeline,
                              "FlauBERT engine is unavailable after a failed execution") ||
                probe.calls != 1 || probe.syncs != 1 || !probe.inputs_live_during_sync) {
                std::cerr << "Failed forward did not drain and retire the FlauBERT engine\n";
                return 1;
            }
        }
#if defined(__SANITIZE_ADDRESS__)
        if (sync_fails && !probe.inputs_live_at_teardown) {
            std::cerr << "Failed upload inputs did not survive until engine teardown\n";
            return 1;
        }
#endif
    }
}
