/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bros/runtime/pipeline.h"

#include <array>
#include <iostream>
#include <limits>

namespace {
void check(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

class Encoder final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls;
        const auto* ids = static_cast<const int32_t*>(inputs.at("input_ids").data);
        const auto* types = static_cast<const int32_t*>(inputs.at("token_type_ids").data);
        const auto* mask = static_cast<const float*>(inputs.at("attention_mask").data);
        const auto* boxes = static_cast<const float*>(inputs.at("bbox").data);
        check(ids[0] == 101 && ids[1] == 42 && ids[2] == 0 && ids[127] == 0, "invalid ID padding");
        check(types[0] == 0 && types[1] == expected_type && types[2] == 0, "invalid segment IDs");
        check(mask[0] == 0 && mask[1] == expected_mask && mask[2] < -1e30F,
              "invalid attention mask");
        check(boxes[3] == 0 && boxes[4] == 0.25F && boxes[6] == 1 && boxes[8] == 0,
              "invalid normalized boxes");
        features.front() = 7;
        features[768] = 13;
        features[1535] = -12;
        pooled.front() = 19;
        pooled.back() = -17;
        return {{"token_features", {features.data(), {1, 128, 768}, trtmc::DType::kFloat32}},
                {"pooled_features", {pooled.data(), {1, 768}, trtmc::DType::kFloat32}}};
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
    std::vector<trtmc::TensorInfo> input_info() const override {
        return {{"input_ids", {1, 128}, trtmc::DType::kInt32},
                {"token_type_ids", {1, 128}, trtmc::DType::kInt32},
                {"bbox", {1, 128, 4}, trtmc::DType::kFloat32},
                {"attention_mask", {1, 1, 1, 128}, trtmc::DType::kFloat32}};
    }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& name) const override {
        for (auto& t : input_info())
            if (t.name == name)
                return true;
        return false;
    }
    bool has_output(const std::string& name) const override {
        return name == "pooled_features" || name == "token_features";
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        return name == "input_ids" || name == "token_type_ids" ? trtmc::DType::kInt32
                                                               : trtmc::DType::kFloat32;
    }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        for (auto& t : input_info())
            if (t.name == name)
                return t.shape;
        return {};
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override {
        return const_cast<float*>(features.data());
    }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 4; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

    int calls{0}, expected_type{0};
    float expected_mask{0};

  private:
    std::vector<float> features = std::vector<float>(128 * 768);
    std::array<float, 768> pooled{};
};

void check_result(const trtmc::internal::DocumentTokenAndPooledFeaturesResult& result) {
    const auto& t = result.token_features;
    check(t.rows == 2 && t.columns == 768 && t.values.size() == 2 * 768 && t.values.front() == 7 &&
              t.values[768] == 13 && t.values.back() == -12,
          "invalid token features");
    check(result.pooled_features.size() == 768 && result.pooled_features.front() == 19 &&
              result.pooled_features.back() == -17,
          "invalid pooled features");
}

void test() {
    auto encoder = std::make_unique<Encoder>();
    auto* observed = encoder.get();
    trtmc::bros::Pipeline model(std::move(encoder), {});
    using Task = trtmc::internal::IDocumentTokensToTokenAndPooledFeatures;
    const auto bindings = model.task_bindings();
    check(model.task() == Task::kTask && bindings.size() == 1 &&
              bindings[0].key.id == Task::kTask && bindings[0].key.major == 1 &&
              bindings[0].key.minor == 0 && bindings[0].fields.empty() &&
              bindings[0].implementation == static_cast<Task*>(&model),
          "invalid BROS binding");
    auto& task = *static_cast<Task*>(bindings[0].implementation);
    const int32_t ids[]{101, 42}, mask[]{1, 0}, types[]{0, 1};
    float boxes[]{0, 0, 0, 0, 0.25F, 0.5F, 1, 1};
    trtmc::internal::DocumentTokensToTokenAndPooledFeaturesRequest request{
        ids, {boxes, 2, 4}, {}, {}};
    check_result(task.run(request, {}));
    request.attention_mask = mask;
    request.token_type_ids = types;
    observed->expected_type = 1;
    observed->expected_mask = -std::numeric_limits<float>::max();
    check_result(task.run(request, {}));
    boxes[6] = 0.1F;
    try {
        task.run(request, {});
        throw std::runtime_error("BROS accepted reversed corners");
    } catch (const std::invalid_argument&) {
    }
    check(observed->calls == 2, "invalid request reached the engine");
    boxes[6] = 1.0F;
    check_result(task.run(request, {}));
}
} // namespace

int main() {
    try {
        test();
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
    return 0;
}
