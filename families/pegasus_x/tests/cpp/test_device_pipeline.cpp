/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pegasus_x/runtime/plugin.cpp"

#include <array>
#include <iostream>
#include <unordered_map>

namespace trtmc::pegasus_x {
namespace {

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

class TestTokenizer final : public ITokenizer {
  public:
    std::vector<std::int32_t> encode(const std::string&) const override {
        ++calls;
        return {2, 2, 2, 1};
    }
    std::string decode(const std::vector<std::int32_t>&) const override { return {}; }
    std::int32_t id_for_token(std::string_view token) const override { return token == "</s>"; }
    std::string token_for_id(std::int32_t) const override { return {}; }
    mutable int calls = 0;
};

class CheckedModule final : public ITrtModule {
  public:
    CheckedModule(std::vector<TensorInfo> inputs, std::vector<TensorInfo> outputs,
                  CheckedModule* encoder = nullptr)
        : inputs_(std::move(inputs)), outputs_(std::move(outputs)), encoder_(encoder) {
        for (const auto* list : {&inputs_, &outputs_}) {
            for (const auto& info : *list) {
                auto& tensor =
                    storage_.try_emplace(info.name, info.shape, info.dtype, stream()).first->second;
                require(tensor.ok(), "test device allocation failed");
                pointers_.emplace(info.name, tensor.data());
            }
        }
    }

    TensorMap forward(const TensorMap&) override {
        throw std::runtime_error("generation used the host-copy output path");
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}

    void forward_async(const TensorMap& inputs) override {
        if (!encoder_) {
            ++encodes;
            require(inputs.size() == 2 && inputs.count("source_ids") && inputs.count("source_mask"),
                    "unexpected encoder inputs");
            const auto* ids = static_cast<const std::int32_t*>(inputs.at("source_ids").data);
            require(ids[2] == 1 && ids[3] == 0, "runtime did not truncate and restore EOS");
            return;
        }
        if (reject_submit)
            throw std::runtime_error("simulated submission failure");
        require(inputs.size() == 2 && inputs.count("decoder_id") && inputs.count("position"),
                "decoder uploaded more than token and position");
        require(device_ptr("encoder_output") == encoder_->device_ptr("encoder_output") &&
                    device_ptr("source_mask") == encoder_->device_ptr("source_mask"),
                "decoder did not reuse encoder device buffers");
        const auto pos = *static_cast<const std::int32_t*>(inputs.at("position").data);
        for (const auto* kind : {"k", "v"}) {
            auto* past = device_ptr(std::string("past_") + kind + "_0");
            auto* present = device_ptr(std::string("present_") + kind + "_0");
            require(past != present, "past and present must not alias in a step");
            auto& previous = previous_present_[kind];
            if (pos != 0)
                require(past == previous, "decoder did not swap the cache buffers");
            std::array<float, 12> cache{};
            require(cudaMemcpy(cache.data(), past, sizeof(cache), cudaMemcpyDeviceToHost) ==
                        cudaSuccess,
                    "test cache read failed");
            require(std::all_of(cache.begin(), cache.end(),
                                [pos](float value) { return value == pos; }),
                    "device cache did not reset or carry forward");
            cache.fill(static_cast<float>(pos + 1));
            require(cudaMemcpy(present, cache.data(), sizeof(cache), cudaMemcpyHostToDevice) ==
                        cudaSuccess,
                    "test cache write failed");
            previous = present;
        }
        const std::array<float, 3> logits{0, 0, 1};
        require(cudaMemcpy(device_ptr("logits"), logits.data(), sizeof(logits),
                           cudaMemcpyHostToDevice) == cudaSuccess,
                "test logit write failed");
        ++steps;
    }

    void sync() override {
        if (reject_sync)
            throw std::runtime_error("simulated synchronization failure");
        require(cudaStreamSynchronize(stream()) == cudaSuccess,
                "test stream synchronization failed");
    }
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return inputs_; }
    std::vector<TensorInfo> output_info() const override { return outputs_; }
    bool has_input(const std::string& name) const override { return contains(inputs_, name); }
    bool has_output(const std::string& name) const override { return contains(outputs_, name); }
    DType tensor_dtype(const std::string& name) const override { return storage_.at(name).dtype(); }
    Shape tensor_shape(const std::string& name) const override { return storage_.at(name).shape(); }
    Shape input_profile_shape(const std::string&, int32_t, ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 0; }
    void* device_ptr(const std::string& name) const override { return pointers_.at(name); }
    void bind_external(const std::string& name, void* ptr) override { pointers_.at(name) = ptr; }
    void bind_external(const std::string& name, void* ptr, const Shape&) override {
        bind_external(name, ptr);
    }
    int32_t input_rank(const std::string& name) const override { return tensor_shape(name).size(); }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

    int steps = 0;
    int encodes = 0;
    bool reject_submit = false;
    bool reject_sync = false;

  private:
    static bool contains(const std::vector<TensorInfo>& infos, const std::string& name) {
        return std::any_of(infos.begin(), infos.end(),
                           [&](const auto& info) { return info.name == name; });
    }
    std::vector<TensorInfo> inputs_;
    std::vector<TensorInfo> outputs_;
    CheckedModule* encoder_;
    std::unordered_map<std::string, DeviceTensor> storage_;
    std::unordered_map<std::string, void*> pointers_;
    std::unordered_map<std::string, void*> previous_present_;
};

void test_device_pipeline() {
    const Shape caches{3, 4};
    auto encoder = std::make_unique<CheckedModule>(
        std::vector<TensorInfo>{{"source_ids", {4}, kInt}, {"source_mask", {4}, kFloat}},
        std::vector<TensorInfo>{{"encoder_output", {4, 4}, kFloat}});
    auto decoder =
        std::make_unique<CheckedModule>(std::vector<TensorInfo>{{"decoder_id", {1}, kInt},
                                                                {"position", {1}, kInt},
                                                                {"encoder_output", {4, 4}, kFloat},
                                                                {"source_mask", {4}, kFloat},
                                                                {"past_k_0", caches, kFloat},
                                                                {"past_v_0", caches, kFloat}},
                                        std::vector<TensorInfo>{{"logits", {1, 3}, kFloat},
                                                                {"present_k_0", caches, kFloat},
                                                                {"present_v_0", caches, kFloat}},
                                        encoder.get());
    auto* checked = decoder.get();
    auto* checked_encoder = encoder.get();
    auto tokenizer = std::make_unique<TestTokenizer>();
    auto* counted = tokenizer.get();
    Pipeline pipeline(Config{4, 3, 3, 4, 3, 1, 0, 0, 1, 1}, std::move(tokenizer),
                      std::move(encoder), std::move(decoder));
    const internal::ConfigEntry options[]{{"max_new_tokens", std::int64_t{3}}};
    const std::string oversized(256 * 1024 + 1, 'x');
    bool rejected = false;
    try {
        pipeline.run({std::string_view(oversized)}, options);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    require(rejected && counted->calls == 0, "oversized source reached tokenization");
    const std::string boundary(256 * 1024, 'x');
    for (int request = 0; request < 2; ++request)
        require(pipeline.run({std::string_view(boundary)}, options).token_ids ==
                    std::vector<std::int32_t>{2, 2, 1},
                "invalid generation at the byte limit");
    require(counted->calls == 2 && checked->steps == 4, "unexpected request or decode count");
    const auto expect_error = [&](std::string_view message) {
        try {
            pipeline.run({std::string_view(boundary)}, options);
        } catch (const std::runtime_error& error) {
            require(error.what() == message, "unexpected failure diagnostic");
            return;
        }
        throw std::runtime_error("request unexpectedly succeeded");
    };
    checked->reject_submit = true;
    expect_error("simulated submission failure");
    checked->reject_submit = false;
    require(pipeline.run({std::string_view(boundary)}, options).token_ids ==
                    std::vector<std::int32_t>{2, 2, 1} &&
                checked->steps == 6,
            "a drained failure prevented reuse or leaked cache state");

    checked->reject_submit = true;
    checked->reject_sync = true;
    expect_error("simulated submission failure");
    checked->reject_submit = false;
    checked->reject_sync = false;
    expect_error("PEGASUS-X execution is unusable after a stream failure");
    require(checked_encoder->encodes == 5, "a later request overwrote shared encoder buffers");
}

} // namespace
} // namespace trtmc::pegasus_x

int main() {
    try {
        trtmc::pegasus_x::test_device_pipeline();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
