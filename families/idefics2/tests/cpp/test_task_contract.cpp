/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/idefics2/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <sys/mman.h>

namespace {
using namespace trtmc;
using namespace trtmc::internal;
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
class Module final : public ITrtModule {
  public:
    explicit Module(bool vision) : vision_(vision) {}
    int calls = 0;
    bool bad_shape = false;
    bool misaligned = false;
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        if (vision_) {
            const auto& input = inputs.at("pixel_values");
            check(input.shape == std::vector<std::int64_t>({1, 3, 378, 378}) &&
                      input.dtype == DType::kFloat32 &&
                      std::isfinite(static_cast<const float*>(input.data)[0]),
                  "wrong crop input");
            values_.assign(64 * 2, static_cast<float>((calls - 1) % 5 + 1));
            void* storage =
                misaligned
                    ? static_cast<void*>(reinterpret_cast<unsigned char*>(values_.data()) + 1)
                    : values_.data();
            return {{"image_features",
                     {storage,
                      bad_shape ? std::vector<std::int64_t>({1, 2, 64})
                                : std::vector<std::int64_t>({1, 64, 2}),
                      DType::kFloat32}}};
        }
        const auto& features = inputs.at("image_features");
        check(features.shape == std::vector<std::int64_t>({320, 2}),
              "five crops must supply 320 features");
        const auto* values = static_cast<const float*>(features.data);
        for (int i = 0; i < 5; ++i)
            check(values[128 * i] == i + 1, "wrong crop order");
        const auto& ids = inputs.at("input_ids");
        const auto& indices = inputs.at("image_indices");
        check(ids.shape == std::vector<std::int64_t>({1, 512}) && ids.dtype == DType::kInt32 &&
                  indices.shape == ids.shape,
              "wrong decoder prefix");
        const auto* tokens = static_cast<const std::int32_t*>(ids.data);
        const auto* positions = static_cast<const std::int32_t*>(indices.data);
        int seen = 0;
        for (int i = 0; i < 512; ++i)
            if (tokens[i] == 32001)
                check(positions[i] == seen++, "wrong visual index");
        check(seen == 320, "missing image placeholders");
        values_.assign(32003, -20.F);
        values_[calls % 2 ? 32002 : 2] = 10.F;
        return {{"logits", {values_.data(), {1, 1, 32003}, DType::kFloat32}}};
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return {}; }
    std::vector<TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 0; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    bool vision_;
    std::vector<float> values_;
};
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            return 2;
        std::ifstream source(argv[1], std::ios::binary);
        const std::string tokenizer(std::istreambuf_iterator<char>(source), {});
        auto vision = std::make_unique<Module>(true), text = std::make_unique<Module>(false);
        auto* v = vision.get();
        auto* t = text.get();
        trtmc::idefics2::Config cfg;
        cfg.hidden_size = 2;
        trtmc::idefics2::Pipeline model(std::move(vision), std::move(text),
                                        trtmc::idefics2::Tokenizer(tokenizer), cfg,
                                        "images_text_to_text");
        auto bindings = model.task_bindings();
        check(bindings.size() == 1 && bindings[0].key.id == IImagesTextToText::kTask,
              "wrong capability");
        auto& task = *static_cast<IImagesTextToText*>(bindings[0].implementation);
        const std::uint8_t rgb[12] = {0, 64, 255, 0, 0, 0, 0, 0, 1, 0, 0, 0};
        const ImageView image{rgb, sizeof(rgb), 2, 2, 3, ImageFormat::UInt8};
        ImagesTextPart parts[] = {image, TextPartView{"hello"}};
        ImagesTextMessage msg{MessageRole::User, parts};
        const ImagesTextToTextRequest req{{&msg, 1}};
        const ConfigEntry bad{"seed", static_cast<std::int64_t>(INT32_MAX) + 1};
        try {
            (void)task.run(req, {&bad, 1});
            throw std::runtime_error("accepted out-of-range seed");
        } catch (const ConfigError&) {
        }
        msg.role = MessageRole::System;
        try {
            (void)task.run(req, {});
            throw std::runtime_error("accepted system message");
        } catch (const std::invalid_argument&) {
        }
        msg.role = MessageRole::User;
        const std::string marker = "<fake_token_around_image>";
        const std::size_t too_long = 2 * marker.size() * cfg.capacity + 1;
        void* guard = mmap(nullptr, too_long, PROT_NONE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
        check(guard != MAP_FAILED, "could not reserve the inaccessible test input");
        parts[1] = TextPartView{{static_cast<const char*>(guard), too_long}};
        bool prompt_rejected = false;
        try {
            (void)task.run(req, {});
        } catch (const std::invalid_argument&) {
            prompt_rejected = true;
        }
        munmap(guard, too_long);
        check(prompt_rejected, "oversized prompt was copied before its profile check");
        parts[1] = TextPartView{"<image>"};
        try {
            (void)task.run(req, {});
            throw std::runtime_error("accepted duplicate placeholder");
        } catch (const std::invalid_argument&) {
        }
        check(!v->calls && !t->calls, "invalid inputs reached engines");
        parts[1] = TextPartView{""};
        v->bad_shape = true;
        bool rejected = false;
        try {
            (void)task.run(req, {});
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected && v->calls == 1 && !t->calls, "bad visual shape reached the decoder");
        v->bad_shape = false;
        v->misaligned = true;
        rejected = false;
        try {
            (void)task.run(req, {});
        } catch (const std::runtime_error&) {
            rejected = true;
        }
        check(rejected && v->calls == 2 && !t->calls, "misaligned features reached the decoder");
        v->misaligned = false;
        v->calls = 0;
        check(task.run(req, {}).token_ids == std::vector<std::int32_t>{32002} && v->calls == 5 &&
                  t->calls == 1,
              "default secondary EOS or crop count differs");
        t->calls = 0;
        const ConfigEntry stop{"eos_token_id", std::int64_t{2}};
        check(task.run(req, {&stop, 1}).token_ids == std::vector<std::int32_t>({32002, 2}) &&
                  v->calls == 10 && t->calls == 2,
              "explicit EOS or ordered crops differ");
        std::string repeated;
        for (int i = 0; i < 160; ++i)
            repeated += marker;
        parts[1] = TextPartView{repeated};
        const ConfigEntry one{"max_new_tokens", std::int64_t{1}};
        check(task.run(req, {&one, 1}).token_ids.size() == 1,
              "valid adjacent special tokens must fit after the processor collapse");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
