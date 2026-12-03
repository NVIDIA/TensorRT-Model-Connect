/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/neucodec/runtime/pipeline.h"

#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
class Decoder final : public trtmc::ITrtModule {
  public:
    int calls{0};
    std::vector<float> pcm = std::vector<float>(960, 0.25F);
    trtmc::DType output_dtype{trtmc::DType::kFloat32};
    std::vector<std::int64_t> output_shape{1, 960};
    std::vector<std::int32_t> received;
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls;
        const auto& ids = inputs.at("codes");
        const auto* data = static_cast<const std::int32_t*>(ids.data);
        received.assign(data, data + ids.numel());
        trtmc::Tensor result;
        result.data = pcm.data();
        result.shape = output_shape;
        result.dtype = output_dtype;
        return {{"waveform", result}};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return true; }
    bool has_output(const std::string&) const override { return true; }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        return name == "codes" ? trtmc::DType::kInt32 : trtmc::DType::kFloat32;
    }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        return name == "codes" ? std::vector<std::int64_t>{1, 2}
                               : std::vector<std::int64_t>{1, 960};
    }
    std::vector<std::int64_t> input_profile_shape(const std::string&, std::int32_t,
                                                  trtmc::ProfileShapeSelector) const override {
        return {};
    }
    std::int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string&) const override { return 1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}
};

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class Error, class Function>
void rejects(Function&& fn) {
    bool rejected = false;
    try {
        fn();
    } catch (const Error&) {
        rejected = true;
    }
    require(rejected, "invalid request or output must fail");
}
} // namespace
int main() {
    try {
        auto decoder = std::make_unique<Decoder>();
        auto* observed = decoder.get();
        trtmc::neucodec::Pipeline pipeline(std::move(decoder), {2, 65536});
        const std::vector<std::int32_t> valid{0, 65535};
        const std::vector<std::vector<std::int32_t>> invalid{
            {}, {0}, {0, 1, 2}, {-1, 0}, {0, 65536}};
        for (const auto& ids : invalid) {
            rejects<std::invalid_argument>(
                [&] { pipeline.run({{{ids.data(), ids.size()}, 1, 2}}, {}); });
            require(observed->calls == 0, "invalid codes reached engine");
        }
        rejects<std::invalid_argument>(
            [&] { pipeline.run({{{valid.data(), valid.size()}, 2, 2}}, {}); });
        rejects<std::invalid_argument>(
            [&] { pipeline.run({{{valid.data(), valid.size()}, 1, 1}}, {}); });
        rejects<std::invalid_argument>(
            [&] { pipeline.run({{{nullptr, valid.size()}, 1, 2}}, {}); });
        auto result = pipeline.run({{{valid.data(), valid.size()}, 1, 2}}, {});
        require(observed->received == valid, "FSQ boundary IDs changed");
        require(result.samples.size() == 960 && result.sample_rate == 24000 && result.channels == 1,
                "bad audio metadata");
        observed->pcm[0] = 0.75F;
        require(result.samples[0] == 0.25F, "result must own PCM across engine invocations");
        observed->pcm[0] = std::numeric_limits<float>::quiet_NaN();
        rejects<std::runtime_error>(
            [&] { pipeline.run({{{valid.data(), valid.size()}, 1, 2}}, {}); });
        observed->pcm[0] = 0;
        observed->output_dtype = trtmc::DType::kInt32;
        rejects<std::runtime_error>(
            [&] { pipeline.run({{{valid.data(), valid.size()}, 1, 2}}, {}); });
        observed->output_dtype = trtmc::DType::kFloat32;
        observed->output_shape = {960};
        rejects<std::runtime_error>(
            [&] { pipeline.run({{{valid.data(), valid.size()}, 1, 2}}, {}); });
        rejects<std::invalid_argument>([] { trtmc::neucodec::Pipeline p(nullptr, {2, 65536}); });
        std::cout << "NeuCodec pipeline checks passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
