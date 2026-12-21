/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/ltx_video/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <sys/mman.h>

namespace {
using namespace trtmc;
void check(bool ok, const char* what) {
    if (!ok)
        throw std::runtime_error(what);
}
class Tokens final : public ITokenizer {
  public:
    mutable std::vector<std::string> seen;
    std::vector<int32_t> encode(const std::string& text) const override {
        seen.push_back(text);
        return {text == "conditioning" ? 2 : 3, 1};
    }
    std::string decode(const std::vector<int32_t>&) const override { return {}; }
    int32_t id_for_token(std::string_view) const override { return -1; }
    std::string token_for_id(int32_t) const override { return {}; }
};
enum class Component { Text, DiT, Vae };
class Plan final : public ITrtModule {
  public:
    Plan(Component c, int frames) : which(c), frames_(frames) {}
    int calls{};
    std::vector<float> initial;
    TensorMap forward(const TensorMap& in) override {
        ++calls;
        const auto seq = (frames_ - 1) / 8 + 1;
        if (which == Component::Text) {
            check(in.at("input_ids").shape == std::vector<int64_t>{1, 4}, "T5 fixed padded shape");
            output_.assign(8, 0.25F);
            return {{"text_embeddings", {output_.data(), {1, 4, 2}, DType::kFloat32}}};
        }
        if (which == Component::DiT) {
            const auto& hidden = in.at("hidden_states");
            check(hidden.shape == std::vector<int64_t>({1, seq, 2}), "packed latent geometry");
            if (calls == 1)
                initial.assign(static_cast<float*>(hidden.data),
                               static_cast<float*>(hidden.data) + seq * 2);
            output_.assign(static_cast<size_t>(seq * 2), 0);
            return {{"sample", {output_.data(), {1, seq, 2}, DType::kFloat32}}};
        }
        check(in.at("latents").shape == std::vector<int64_t>({1, 2, seq, 1, 1}),
              "VAE CTHW geometry");
        output_.assign(static_cast<size_t>(frames_ * 12), 0);
        for (int c = 0; c < 3; ++c)
            for (int f = 0; f < frames_; ++f)
                for (int i = 0; i < 4; ++i)
                    output_[(c * frames_ + f) * 4 + i] =
                        c == 0 ? (frames_ == 1 ? -1.0F : -1.0F + 2.0F * f / (frames_ - 1))
                               : float(c - 1);
        return {{"sample", {output_.data(), {1, 3, frames_, 2, 2}, DType::kFloat32}}};
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_async(const TensorMap&) override {}
    void forward_device_async(const DeviceTensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    int32_t optimization_profile_count() const override { return 1; }
    std::vector<TensorInfo> input_info() const override {
        return {{"hidden_states", {}, DType::kFloat32, true},
                {"encoder_hidden_states", {}, DType::kFloat32, true},
                {"encoder_attention_mask", {}, DType::kFloat32, true},
                {"timestep", {}, DType::kFloat32, true},
                {"latents", {}, DType::kFloat32, true}};
    }
    std::vector<TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return true; }
    bool has_output(const std::string&) const override { return true; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {};
    }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return -1; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    Component which;
    int frames_;
    std::vector<float> output_;
};
void exercise(int frames) {
    auto text = std::make_unique<Plan>(Component::Text, frames),
         dit = std::make_unique<Plan>(Component::DiT, frames),
         vae = std::make_unique<Plan>(Component::Vae, frames);
    auto* encoder = text.get();
    auto* diffusion = dit.get();
    auto* decoder = vae.get();
    auto tokenizer = std::make_shared<Tokens>();
    LTXVideoDiffusionConfig cfg;
    cfg.video_num_frames = frames;
    cfg.video_height = 2;
    cfg.video_width = 2;
    cfg.z_dim = 2;
    cfg.scale_factor_temporal = 8;
    cfg.scale_factor_spatial = 2;
    cfg.text_seq_len = 4;
    cfg.text_encoder_dim = 2;
    cfg.num_inference_steps = 2;
    cfg.guidance_scale = 1;
    cfg.latents_mean = {0, 0};
    cfg.latents_std = {1, 1};
    LTXVideoOptions opts;
    opts.frame_rate = 20;
    opts.negative_prompt = "stored";
    LTXVideoPipeline model(std::move(text), std::move(dit), std::move(vae), cfg, opts, tokenizer,
                           "", "text_to_video");
    const auto binding = model.task_bindings();
    check(binding.size() == (frames == 1 ? 2U : 1U) && binding.front().key.id == "text_to_video",
          "incorrect clip capabilities");
    auto& task = *static_cast<internal::ITextToVideo*>(binding.front().implementation);
    std::vector<float> initial(static_cast<size_t>((frames - 1) / 8 + 1) * 2, 0.25F);
    const auto rejected = [&](Span<const float> data, internal::ConfigView fields) {
        try {
            (void)task.run({"conditioning", data}, fields);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    constexpr size_t too_long = 1024 * 1024 + 1;
    void* guard = mmap(nullptr, too_long, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    check(guard != MAP_FAILED, "could not allocate a guarded borrowed prompt");
    const std::string_view borrowed{static_cast<const char*>(guard), too_long};
    bool video_rejected = false, image_rejected = frames != 1;
    try {
        (void)task.run({borrowed, {}}, {});
    } catch (const std::invalid_argument&) {
        video_rejected = true;
    }
    if (frames == 1) {
        auto& still = *static_cast<internal::ITextToImage*>(binding[1].implementation);
        try {
            (void)still.run({borrowed, {}}, {});
        } catch (const std::invalid_argument&) {
            image_rejected = true;
        }
    }
    const internal::ConfigEntry long_negative{"negative_prompt", borrowed};
    check(rejected({}, {&long_negative, 1}), "accepted oversized negative prompt");
    munmap(guard, too_long);
    check(video_rejected && image_rejected && tokenizer->seen.empty(),
          "oversized prompt was read or tokenized");
    const internal::ConfigEntry too_many{"num_steps", int64_t{1001}};
    check(rejected({}, {&too_many, 1}), "accepted excessive denoising steps");
    const internal::ConfigEntry bad_width{"width", int64_t{3}};
    check(rejected({}, {&bad_width, 1}), "accepted wrong frame size");
    check(rejected({initial.data(), initial.size() - 1}, {}), "accepted short packed latents");
    alignas(float) unsigned char unaligned[64]{};
    check(rejected({reinterpret_cast<float*>(unaligned + 1), initial.size()}, {}),
          "accepted unaligned latents");
    initial[0] = std::numeric_limits<float>::infinity();
    check(rejected({initial.data(), initial.size()}, {}), "accepted infinite replay latent");
    check(!encoder->calls && !diffusion->calls && !decoder->calls,
          "invalid operands reached a stage");
    initial[0] = 0.125F;
    const internal::ConfigEntry controls[] = {{"num_steps", int64_t{0}},
                                              {"seed", int64_t{7}},
                                              {"negative_prompt", std::string_view{"unused"}}};
    const auto clip = task.run({"conditioning", {initial.data(), initial.size()}}, controls);
    check(diffusion->initial == initial && diffusion->calls == 2 && decoder->calls == 1,
          "original latent replay or step default changed");
    check(tokenizer->seen == std::vector<std::string>({"conditioning", "stored"}),
          "stored T5 conditioning changed");
    check(clip.frames.num_frames == frames &&
              clip.frames.pixels.size() == static_cast<size_t>(frames * 12) &&
              clip.timestamps_seconds.size() == static_cast<size_t>(frames) &&
              !clip.conditioned_prefix_frames,
          "missing real frames or timing");
    for (int f = 0; f < frames; ++f) {
        const auto start = f * 12;
        check(clip.timestamps_seconds[f] == double(f) / 20 &&
                  clip.frames.pixels[start] == (frames == 1 ? 0.0F : float(f) / (frames - 1)) &&
                  clip.frames.pixels[start + 1] == 0.5F && clip.frames.pixels[start + 2] == 1.0F,
              "incorrect THWC pixels or frame time");
    }
    diffusion->calls = 0;
    tokenizer->seen.clear();
    const internal::ConfigEntry guided[] = {{"guidance_scale", 3.0},
                                            {"negative_prompt", std::string_view{"override"}}};
    (void)task.run({"conditioning", {}}, guided);
    check(tokenizer->seen == std::vector<std::string>({"conditioning", "override"}) &&
              diffusion->calls == 4,
          "guided generation must use the request's negative prompt");
    tokenizer->seen.clear();
    diffusion->calls = 0;
    (void)task.run({"conditioning", {}}, {guided, 1});
    check(tokenizer->seen == std::vector<std::string>({"conditioning", "stored"}),
          "a request override must not change the saved negative prompt");
    diffusion->calls = 0;
    const internal::ConfigEntry seed{"seed", int64_t{42}};
    (void)task.run({"conditioning", {}}, {&seed, 1});
    const auto sampled = diffusion->initial;
    diffusion->calls = 0;
    (void)task.run({"conditioning", {}}, {&seed, 1});
    check(sampled == diffusion->initial && sampled != initial,
          "seeded latent initialization changed");
    if (frames == 1) {
        check(binding[1].key.id == "text_to_image", "single frame still task missing");
        auto& image = *static_cast<internal::ITextToImage*>(binding[1].implementation);
        check(image.run({"conditioning", {initial.data(), initial.size()}}, controls).pixels ==
                  clip.frames.pixels,
              "still image differs from single-frame clip");
    }
}
} // namespace
int main() {
    try {
        exercise(9);
        exercise(1);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
