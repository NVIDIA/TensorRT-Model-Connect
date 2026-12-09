/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/informer/runtime/pipeline.h"

#include <array>
#include <iostream>
#include <limits>
#include <stdexcept>
namespace {
using namespace trtmc;
void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
class Module final : public ITrtModule {
  public:
    Module(int step, int& calls) : step_(step), calls_(calls) {}
    TensorMap forward(const TensorMap& inputs) override {
        ++calls_;
        if (step_ == 0) {
            const auto* x = static_cast<float*>(inputs.at("past_values").data);
            std::copy_n(x, 61, history_.begin());
            const auto* mask = static_cast<float*>(inputs.at("observed_mask").data);
            const auto* past = static_cast<float*>(inputs.at("past_time_features").data);
            const auto* future = static_cast<float*>(inputs.at("future_time_features").data);
            const auto cat = *static_cast<int32_t*>(inputs.at("static_category").data);
            scale_ = mask[0] + 1;
            memory_[0] = cat + past[0];
            for (int i = 0; i < 24; ++i)
                features_[6 * i] = future[2 * i];
            return {{"normalized_history", {history_.data(), {1, 61}, DType::kFloat32}},
                    {"encoder_hidden", {memory_.data(), {1, 3, 32}, DType::kFloat32}},
                    {"future_features", {features_.data(), {1, 24, 6}, DType::kFloat32}},
                    {"scale", {&scale_, {1, 1}, DType::kFloat32}}};
        }
        const auto& history = inputs.at("history");
        const auto& features = inputs.at("features");
        check(history.shape == std::vector<std::int64_t>{1, 60 + step_} &&
                  features.shape == std::vector<std::int64_t>{1, step_, 6},
              "decoder prefix shape changed");
        const auto* h = static_cast<float*>(history.data);
        const auto* f = static_cast<float*>(features.data);
        next_ = h[59 + step_] + f[6 * (step_ - 1)] +
                *static_cast<float*>(inputs.at("encoder_hidden").data);
        forecast_ = next_ * (*static_cast<float*>(inputs.at("scale").data));
        return {{"normalized_mean", {&next_, {1, 1}, DType::kFloat32}},
                {"forecast", {&forecast_, {1, 1}, DType::kFloat32}}};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<std::int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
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
    int step_;
    int& calls_;
    float forecast_{}, next_{}, scale_{};
    std::array<float, 61> history_{};
    std::array<float, 96> memory_{};
    std::array<float, 144> features_{};
};
void exercise() {
    int calls = 0;
    std::vector<std::unique_ptr<ITrtModule>> decoders;
    for (int i = 1; i <= 24; ++i)
        decoders.push_back(std::make_unique<Module>(i, calls));
    informer::Pipeline model(std::make_unique<Module>(0, calls), std::move(decoders));
    auto bindings = model.task_bindings();
    using Task = internal::ISeriesAndCovariatesToPointForecast;
    check(bindings.size() == 1 && bindings[0].key.id == Task::kTask && bindings[0].key.major == 1 &&
              bindings[0].key.minor == 0,
          "wrong forecast task");
    auto& task = *static_cast<Task*>(bindings[0].implementation);
    std::array<float, 61> history{};
    history.back() = 1;
    std::array<float, 122> past{};
    past.front() = 2;
    std::array<float, 48> future{};
    for (int i = 0; i < 24; ++i)
        future[2 * i] = float(i + 1);
    const std::int32_t category = 3;
    internal::SeriesAndCovariatesToPointForecastRequest req{{{{history.data(), 61}, 61, 1}, {}},
                                                            {{past.data(), 122}, 61, 2},
                                                            {{future.data(), 48}, 24, 2},
                                                            {&category, 1},
                                                            {}};
    const auto first = task.run(req, {});
    check(calls == 25 && first.values.rows == 24 && first.values.columns == 1 &&
              first.values.values.size() == 24 && first.axes.horizon_steps.size() == 24,
          "forecast shape or engine count changed");
    float last = 1;
    for (int i = 0; i < 24; ++i) {
        last += 5 + float(i + 1);
        check(first.values.values[i] == last * 2 && first.axes.horizon_steps[i] == i + 1,
              "incorrect recurrence or horizon offset");
    }
    req.history.past_values.rows = 0;
    req.history.past_values.columns = 0;
    std::array<std::uint8_t, 61> mask{};
    mask.fill(1);
    mask[0] = 0;
    req.history.observed = {mask.data(), mask.size()};
    auto missing = task.run(req, {});
    check(missing.values.values.back() == last, "observed mask lost");
    const auto before = calls;
    auto rejected = [&](const auto& bad) {
        try {
            (void)task.run(bad, {});
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    auto bad = req;
    bad.history.past_values.rows = 61;
    check(rejected(bad), "accepted partial shape");
    bad = req;
    bad.history.past_values.rows = 1;
    bad.history.past_values.columns = 61;
    check(rejected(bad), "accepted transposed history");
    bad = req;
    bad.past_time_features.columns = 1;
    check(rejected(bad), "accepted wrong covariate count");
    alignas(float) unsigned char unaligned[8]{};
    bad = req;
    bad.future_time_features.values = {reinterpret_cast<const float*>(unaligned + 1), 48};
    check(rejected(bad), "accepted misaligned covariate storage");
    bad = req;
    bad.static_categorical_features = {reinterpret_cast<const int32_t*>(unaligned + 1), 1};
    check(rejected(bad), "accepted misaligned category");
    mask[0] = 2;
    check(rejected(req), "accepted non-binary mask");
    mask[0] = 1;
    check(calls == before, "rejected request invoked an engine");
    check(task.run(req, {}).values.values == first.values.values, "forecast failed to recover");
}
} // namespace
int main() {
    try {
        exercise();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
