/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/flux/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
using namespace trtmc;
void require(bool value, const char* reason) {
    if (!value)
        throw std::runtime_error(reason);
}
class Words final : public ITokenizer {
  public:
    mutable int calls = 0;
    std::vector<int32_t> encode(const std::string&) const override {
        ++calls;
        return {1};
    }
    std::string decode(const std::vector<int32_t>&) const override { return {}; }
    int32_t id_for_token(std::string_view) const override { return 0; }
    std::string token_for_id(int32_t) const override { return {}; }
};

class Stage final : public ITrtModule {
  public:
    enum Kind { text, denoise, decode };
    explicit Stage(Kind kind) : kind_(kind) {}
    using Shape = std::vector<int64_t>;
    std::vector<int> batches;
    bool bad_layout = false;
    int plan_capacity = 1;
    TensorMap forward(const TensorMap& inputs) override {
        Shape shape;
        const char* name;
        int batch = 1;
        if (kind_ == text) {
            batch = static_cast<int>(inputs.at("input_ids").shape.front());
            shape = {batch, 2, 2};
            name = "text_embeddings";
        } else if (kind_ == denoise) {
            const auto& in = inputs.at("hidden_states");
            require(in.shape.size() == (plan_capacity > 1 ? 3U : 2U),
                    "TensorRT input must match its compiled denoiser rank");
            if (in.shape.size() == 3)
                batch = static_cast<int>(in.shape.front());
            shape = in.shape.size() == 3 ? Shape{batch, 4, 4} : Shape{4, 4};
            name = "output";
        } else {
            shape = {1, 3, 4, 4};
            name = "image";
        }
        batches.push_back(batch);
        std::size_t size = 1;
        for (auto n : shape)
            size *= n;
        values_.assign(size, 0.F);
        if (kind_ == decode) {
            const auto* latent = static_cast<const float*>(inputs.at("latents").data);
            for (std::size_t i = 0; i < size; ++i)
                values_[i] = 0.5F * std::tanh(latent[i % 16]);
        }
        if (bad_layout)
            shape.insert(shape.begin(), 7);
        return {{name, {values_.data(), shape, DType::kFloat32}}};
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
    bool has_input(const std::string&) const override { return true; }
    bool has_output(const std::string&) const override { return true; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    Shape tensor_shape(const std::string&) const override { return {}; }
    Shape input_profile_shape(const std::string&, int32_t,
                              ProfileShapeSelector selector) const override {
        return {selector == ProfileShapeSelector::kMin ? 1 : plan_capacity, 4, 4};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const Shape&) override {}
    int32_t input_rank(const std::string&) const override { return plan_capacity > 1 ? 3 : 2; }
    bool input_is_dynamic(const std::string&) const override { return plan_capacity > 1; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    Kind kind_;
    std::vector<float> values_;
};
struct Fixture {
    std::shared_ptr<Words> words = std::make_shared<Words>();
    Stage *text, *denoiser, *vae;
    std::unique_ptr<FluxPipeline> pipeline;
    Fixture(int capacity = 1, int rank = 0, int peers = 1, int default_steps = 1,
            int plan_capacity = 0, std::string primary = {}) {
        FluxDiffusionConfig c;
        c.video_height = c.video_width = 4;
        c.video_num_frames = 1;
        c.z_dim = 1;
        c.scale_factor_spatial = 1;
        c.dit_dim = 4;
        c.dit_num_heads = 1;
        c.text_encoder_dim = c.text_seq_len = 2;
        c.freq_dim = 2;
        c.patch_size = {1, 2, 2};
        c.axes_dims_rope = {2, 2};
        c.num_inference_steps = default_steps;
        c.guidance_scale = 1;
        c.max_batch_size.dit = capacity;
        c.max_batch_size.text_encoder = capacity;
        c.max_batch_size.vae = 1;
        FluxPreprocessorWeights w;
        w.valid = true;
        w.vae_bn_mean.assign(4, 0.F);
        w.vae_bn_var.assign(4, 1.F);
        auto te = std::make_unique<Stage>(Stage::text),
             di = std::make_unique<Stage>(Stage::denoise),
             v = std::make_unique<Stage>(Stage::decode);
        text = te.get();
        denoiser = di.get();
        denoiser->plan_capacity = plan_capacity ? plan_capacity : capacity;
        vae = v.get();
        std::vector<std::unique_ptr<ITrtModule>> enc;
        enc.push_back(std::move(te));
        if (primary.empty())
            primary = capacity > 1 ? "batch_text_to_image" : "text_to_image";
        pipeline = std::make_unique<FluxPipeline>(std::move(enc), std::move(di), std::move(v),
                                                  std::move(c), std::move(w), words, nullptr, "",
                                                  nullptr, rank, peers, std::move(primary));
    }
};
template <class F>
void rejected(F call) {
    try {
        call();
    } catch (const std::invalid_argument&) {
        return;
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error("invalid FLUX request or engine layout was accepted");
}
void test_legacy_scalar_dimensions() {
    using namespace internal;
    Fixture legacy(1, 0, 1, 1, 1, IImageGeneration::kTask);
    Fixture semantic;
    const TextToImageRequest request{"seeded", {}};
    const auto reference = legacy.pipeline->run(request, {});
    for (std::int64_t height : {0, 4}) {
        for (std::int64_t width : {0, 4}) {
            const ConfigEntry dimensions[] = {{"height", height}, {"width", width}};
            const auto result = legacy.pipeline->run(request, dimensions);
            require(result.height == 4 && result.width == 4 && result.pixels == reference.pixels,
                    "legacy scalar zero dimensions must select the compiled size");
            if (height == 0 || width == 0)
                rejected([&] { (void)semantic.pipeline->run(request, dimensions); });
        }
    }
    const auto calls = legacy.words->calls;
    for (const auto* axis : {"height", "width"}) {
        for (std::int64_t size : {-1, 2, 5}) {
            const ConfigEntry invalid[] = {{axis, size}};
            rejected([&] { (void)legacy.pipeline->run(request, invalid); });
        }
    }
    require(legacy.words->calls == calls, "unsupported dimensions reached the tokenizer");
}
void test() {
    using namespace internal;
    Fixture f;
    const auto scalar = f.pipeline->task_bindings();
    require(scalar.size() == 1 && scalar[0].key.id == ITextToImage::kTask, "scalar discovery");
    std::vector<float> latent(16, .25F);
    TextToImageRequest replay{"seeded", {latent.data(), latent.size()}};
    const auto regular = f.pipeline->run(replay, {});
    require(regular.pixels.size() == 48 && regular.height == 4 && regular.width == 4 &&
                regular.num_frames == 1,
            "scalar output");
    auto seeds = ConfigEntry{"seed", std::int64_t{123}};
    require(f.pipeline->run(replay, {&seeds, 1}).pixels == regular.pixels,
            "latent replay overrides seed");
    const ConfigEntry excessive[] = {{"num_steps", std::int64_t{1} << 30}};
    const auto before_steps = f.words->calls;
    rejected([&] { (void)f.pipeline->run(replay, excessive); });
    require(f.words->calls == before_steps, "excessive public schedule reached the tokenizer");
    Fixture huge_default(1, 0, 1, 10001);
    const ConfigEntry fallback[] = {{"num_steps", std::int64_t{0}}};
    rejected([&] { (void)huge_default.pipeline->run(replay, {}); });
    rejected([&] { (void)huge_default.pipeline->run(replay, fallback); });
    require(huge_default.words->calls == 0, "excessive bundle default reached the tokenizer");
    const auto prev = f.words->calls;
    std::string huge(1024 * 1024 + 1, 'x');
    rejected([&] { (void)f.pipeline->run({huge, {}}, {}); });
    rejected([&] { (void)f.pipeline->run({"x", {latent.data(), 1}}, {}); });
    require(prev == f.words->calls, "invalid input must stop before tokenization");
    for (auto* stage : {f.text, f.denoiser, f.vae}) {
        stage->bad_layout = true;
        rejected([&] { (void)f.pipeline->run(replay, {}); });
        stage->bad_layout = false;
        require(f.pipeline->run(replay, {}).pixels == regular.pixels,
                "same model recovers after an invalid engine return");
    }
    Fixture fixed(2, 0, 1, 1, 1, "image_generation_batch");
    require(fixed.pipeline->task_bindings().size() == 1,
            "a fixed DiT only advertises the scalar Task");
    require(fixed.pipeline->run(replay, {}).pixels == regular.pixels,
            "single-image execution on a legacy FLUX.2 batch header");
    const BatchTextToImageItem item[] = {{replay, {}}};
    const auto calls = fixed.words->calls;
    rejected([&] { (void)fixed.pipeline->run_batch({item}); });
    require(fixed.words->calls == calls, "a fixed plan rejects batch before tokenization");
    rejected([] { Fixture invalid(2, 0, 1, 1, 1, "batch_text_to_image"); });
    rejected([] { Fixture invalid(4, 0, 1, 1, 2, "batch_text_to_image"); });
    Fixture batch(2);
    const auto tasks = batch.pipeline->task_bindings();
    require(tasks.size() == 2 && tasks[1].key.id == IBatchTextToImage::kTask,
            "native batch discovery");
    ConfigEntry a[] = {{"seed", std::int64_t{1}}}, b[] = {{"seed", std::int64_t{UINT32_MAX}}};
    const BatchTextToImageItem ordered[] = {{{"one", {}}, a}, {{"two", {}}, b}};
    const auto imgs = batch.pipeline->run_batch({ordered});
    require(imgs.size() == 2 && imgs[0].pixels != imgs[1].pixels,
            "ordered seeds produce distinct images");
    require(batch.denoiser->batches == std::vector<int>{2},
            "one native batch rather than per-item dispatch");
    const auto singleton = batch.pipeline->run(replay, {});
    require(singleton.pixels == regular.pixels && batch.denoiser->batches.back() == 1,
            "singleton replay must run on the loaded batch profile with an explicit batch axis");
    const auto compare = batch.pipeline->generate_image_batch({"one", "two"}, {1, UINT32_MAX}, {});
    require(imgs[0].pixels == compare[0].pixels && imgs[1].pixels == compare[1].pixels,
            "public ordering and unsigned seeds match native batch");
    const ConfigEntry different[] = {{"num_steps", std::int64_t{2}}};
    const BatchTextToImageItem mixed[] = {ordered[0], {{"two", {}}, different}};
    const auto before = batch.words->calls;
    rejected([&] { (void)batch.pipeline->run_batch({mixed}); });
    const BatchTextToImageItem budget[] = {ordered[0], {{"two", {}}, excessive}};
    rejected([&] { (void)batch.pipeline->run_batch({budget}); });
    require(batch.words->calls == before, "incompatible per-item schedules stop before inference");
    Fixture worker(1, 1, 2);
    require(is_worker_completion(worker.pipeline->run(replay, {})), "distributed worker result");
}
} // namespace
int main() {
    try {
        test_legacy_scalar_dimensions();
        test();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
