/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky_imagesr/runtime/pipeline.h"

#include "families/kandinsky_imagesr/runtime/tiling.h"

#include <algorithm>
#include <cuda_runtime_api.h>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::kandinsky_imagesr {
namespace {

void require_io_counts(const ITrtModule& mod, const std::string& label, std::size_t n_in,
                       std::size_t n_out) {
    if (mod.input_info().size() != n_in || mod.output_info().size() != n_out)
        throw std::runtime_error("kandinsky_imagesr engine binding count mismatch in " + label);
}

void require_static_tensor(const ITrtModule& mod, const std::string& label, const std::string& name,
                           bool is_input, DType dtype, const std::vector<std::int64_t>& shape) {
    const bool present = is_input ? mod.has_input(name) : mod.has_output(name);
    if (!present || mod.tensor_dtype(name) != dtype)
        throw std::runtime_error("kandinsky_imagesr tensor missing or wrong dtype in " + label +
                                 ": " + name);
    if (mod.tensor_shape(name) != shape)
        throw std::runtime_error("kandinsky_imagesr tensor shape mismatch in " + label + ": " +
                                 name);
    if (is_input && mod.input_is_dynamic(name))
        throw std::runtime_error("kandinsky_imagesr expected static input in " + label + ": " +
                                 name);
    void* existing_ptr = mod.device_ptr(name);
    if (existing_ptr == nullptr)
        throw std::runtime_error("kandinsky_imagesr tensor has no device binding in " + label +
                                 ": " + name);
    cudaPointerAttributes attr{};
    if (cudaPointerGetAttributes(&attr, existing_ptr) != cudaSuccess ||
        attr.type != cudaMemoryTypeDevice) {
        (void)cudaGetLastError();
        throw std::runtime_error("kandinsky_imagesr tensor is not device-resident in " + label +
                                 ": " + name);
    }
}

void bind_checked(ITrtModule& mod, const std::string& label, const std::string& name,
                  DeviceTensor& buf, std::size_t expected_bytes) {
    if (!buf.ok() || buf.data() == nullptr || buf.nbytes() != expected_bytes) {
        throw std::runtime_error("kandinsky_imagesr buffer byte extent mismatch in " + label +
                                 ": " + name);
    }
    mod.bind_external(name, buf.data());
    if (mod.device_ptr(name) != buf.data()) {
        throw std::runtime_error("kandinsky_imagesr failed to bind external buffer in " + label +
                                 ": " + name);
    }
}

} // namespace

Pipeline::Pipeline(RuntimeConfig config, std::unique_ptr<ITrtModule> vae_encoder,
                   std::vector<std::unique_ptr<ITrtModule>> dit_chunks,
                   std::unique_ptr<ITrtModule> vae_decoder)
    : config_(std::move(config)), config_fields_(make_config_fields(config_)),
      vae_encoder_(std::move(vae_encoder)), dit_chunks_(std::move(dit_chunks)),
      vae_decoder_(std::move(vae_decoder)) {
    validate_engines();
    cudaStream_t stream = vae_encoder_->stream();
    d_pixels_ = DeviceTensor({1, 3, config_.tile_size, config_.tile_size}, DType::kFloat32, stream);
    d_timestep_index_ = DeviceTensor({1}, DType::kInt32, stream);
    d_timestep_ = DeviceTensor({1}, DType::kFloat32, stream);
    d_latent_ = DeviceTensor({1, config_.latent_channels, config_.latent_size, config_.latent_size},
                             DType::kFloat32, stream);
    d_decoder_latent_ =
        DeviceTensor({1, config_.latent_channels, config_.latent_size, config_.latent_size},
                     DType::kBFloat16, stream);
    d_out_pixels_ =
        DeviceTensor({1, 3, config_.tile_size, config_.tile_size}, DType::kFloat32, stream);
    if (!d_pixels_.ok() || !d_timestep_index_.ok() || !d_timestep_.ok() || !d_latent_.ok() ||
        !d_decoder_latent_.ok() || !d_out_pixels_.ok()) {
        throw std::runtime_error("kandinsky_imagesr failed to allocate tile device buffers");
    }
    if (dit_chunks_.size() > 1) {
        d_hidden_a_ =
            DeviceTensor({1, config_.seq_len, config_.model_dim}, DType::kBFloat16, stream);
        d_hidden_b_ =
            DeviceTensor({1, config_.seq_len, config_.model_dim}, DType::kBFloat16, stream);
        if (!d_hidden_a_.ok() || !d_hidden_b_.ok())
            throw std::runtime_error("kandinsky_imagesr failed to allocate DiT hidden buffers");
    }
    bind_buffers();
}

Pipeline::~Pipeline() {
    // Release stream-borrowing modules before vae_encoder_ (stream owner) and DeviceTensors.
    vae_decoder_.reset();
    dit_chunks_.clear();
    vae_encoder_.reset();
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToImageEdit>(
        *this, Span<const internal::ConfigField>{config_fields_.data(), config_fields_.size()})};
}

void Pipeline::validate_engines() const {
    if (!vae_encoder_ || !vae_encoder_->ok() || !vae_decoder_ || !vae_decoder_->ok())
        throw std::runtime_error("kandinsky_imagesr VAE engine failed to load");
    if (static_cast<std::int32_t>(dit_chunks_.size()) != config_.num_dit_chunks)
        throw std::runtime_error("kandinsky_imagesr DiT chunk count mismatch");

    const std::vector<std::int64_t> pixel_shape = {1, 3, config_.tile_size, config_.tile_size};
    const std::vector<std::int64_t> latent_shape = {1, config_.latent_channels, config_.latent_size,
                                                    config_.latent_size};
    const std::vector<std::int64_t> hidden_shape = {1, config_.seq_len, config_.model_dim};
    const std::vector<std::int64_t> idx_shape = {1};

    require_io_counts(*vae_encoder_, "vae_encoder.plan", 1, 1);
    require_static_tensor(*vae_encoder_, "vae_encoder.plan", "pixels", true, DType::kFloat32,
                          pixel_shape);
    require_static_tensor(*vae_encoder_, "vae_encoder.plan", "latent", false, DType::kFloat32,
                          latent_shape);

    for (std::size_t i = 0; i < dit_chunks_.size(); ++i) {
        const auto& chunk = dit_chunks_[i];
        const std::string label = "dit_chunk_" + std::to_string(i) + ".plan";
        if (!chunk || !chunk->ok())
            throw std::runtime_error("kandinsky_imagesr engine failed to load: " + label);
        const bool is_first = (i == 0);
        const bool is_last = (i + 1 == dit_chunks_.size());
        const std::size_t expected_in =
            2U + ((!is_first && is_last) ? 1U : 0U) + (is_last ? 1U : 0U);
        require_io_counts(*chunk, label, expected_in, 1);
        require_static_tensor(*chunk, label, "timestep_index", true, DType::kInt32, idx_shape);
        if (is_last)
            require_static_tensor(*chunk, label, "timestep", true, DType::kFloat32, idx_shape);
        if (is_first) {
            require_static_tensor(*chunk, label, "latent", true, DType::kFloat32, latent_shape);
        } else {
            require_static_tensor(*chunk, label, "hidden_in", true, DType::kBFloat16, hidden_shape);
            if (is_last) {
                require_static_tensor(*chunk, label, "latent", true, DType::kFloat32, latent_shape);
            }
        }
        if (is_last) {
            require_static_tensor(*chunk, label, "decoder_latent", false, DType::kBFloat16,
                                  latent_shape);
        } else {
            require_static_tensor(*chunk, label, "hidden_out", false, DType::kBFloat16,
                                  hidden_shape);
        }
    }

    require_io_counts(*vae_decoder_, "vae_decoder.plan", 1, 1);
    require_static_tensor(*vae_decoder_, "vae_decoder.plan", "latent", true, DType::kBFloat16,
                          latent_shape);
    require_static_tensor(*vae_decoder_, "vae_decoder.plan", "pixels", false, DType::kFloat32,
                          pixel_shape);
}

void Pipeline::bind_buffers() {
    const std::size_t pixel_bytes = static_cast<std::size_t>(3) *
                                    static_cast<std::size_t>(config_.tile_size) *
                                    static_cast<std::size_t>(config_.tile_size) * sizeof(float);
    const std::size_t idx_bytes = sizeof(std::int32_t);
    const std::size_t t_bytes = sizeof(float);
    const std::size_t latent_elems = static_cast<std::size_t>(config_.latent_channels) *
                                     static_cast<std::size_t>(config_.latent_size) *
                                     static_cast<std::size_t>(config_.latent_size);
    const std::size_t latent_f32_bytes = latent_elems * sizeof(float);
    const std::size_t latent_bf16_bytes = latent_elems * dtype_size(DType::kBFloat16);
    const std::size_t hidden_bf16_bytes = static_cast<std::size_t>(config_.seq_len) *
                                          static_cast<std::size_t>(config_.model_dim) *
                                          dtype_size(DType::kBFloat16);

    bind_checked(*vae_encoder_, "vae_encoder.plan", "pixels", d_pixels_, pixel_bytes);
    bind_checked(*vae_encoder_, "vae_encoder.plan", "latent", d_latent_, latent_f32_bytes);

    for (std::size_t i = 0; i < dit_chunks_.size(); ++i) {
        auto& chunk = *dit_chunks_[i];
        const std::string label = "dit_chunk_" + std::to_string(i) + ".plan";
        const bool is_first = (i == 0);
        const bool is_last = (i + 1 == dit_chunks_.size());
        bind_checked(chunk, label, "timestep_index", d_timestep_index_, idx_bytes);
        if (is_last)
            bind_checked(chunk, label, "timestep", d_timestep_, t_bytes);
        if (is_first) {
            bind_checked(chunk, label, "latent", d_latent_, latent_f32_bytes);
        } else {
            DeviceTensor& in_buf = (i % 2 == 1) ? d_hidden_a_ : d_hidden_b_;
            bind_checked(chunk, label, "hidden_in", in_buf, hidden_bf16_bytes);
            if (is_last)
                bind_checked(chunk, label, "latent", d_latent_, latent_f32_bytes);
        }
        if (is_last) {
            bind_checked(chunk, label, "decoder_latent", d_decoder_latent_, latent_bf16_bytes);
        } else {
            DeviceTensor& out_buf = (i % 2 == 0) ? d_hidden_a_ : d_hidden_b_;
            bind_checked(chunk, label, "hidden_out", out_buf, hidden_bf16_bytes);
        }
    }

    bind_checked(*vae_decoder_, "vae_decoder.plan", "latent", d_decoder_latent_, latent_bf16_bytes);
    bind_checked(*vae_decoder_, "vae_decoder.plan", "pixels", d_out_pixels_, pixel_bytes);
}

void Pipeline::run_tile(const std::vector<float>& tile_in, std::int32_t timestep_index,
                        float timestep, std::vector<float>& tile_out) {
    bool stream_dirty = false;
    bool enqueue_started = false;
    try {
        if (!d_pixels_.copy_from_host(tile_in.data()))
            throw std::runtime_error("kandinsky_imagesr failed H2D pixel copy for tile");
        stream_dirty = true;
        if (!d_timestep_index_.copy_from_host(&timestep_index))
            throw std::runtime_error("kandinsky_imagesr failed H2D timestep_index copy for tile");
        if (!d_timestep_.copy_from_host(&timestep))
            throw std::runtime_error("kandinsky_imagesr failed H2D timestep copy for tile");

        enqueue_started = true;
        vae_encoder_->forward_device_async({});
        for (auto& chunk : dit_chunks_)
            chunk->forward_device_async({});
        vae_decoder_->forward_device_async({});
        vae_decoder_->sync();
        enqueue_started = false;
        stream_dirty = false;

        if (!d_out_pixels_.copy_to_host(tile_out.data()))
            throw std::runtime_error("kandinsky_imagesr failed D2H copy for decoded tile");
    } catch (...) {
        if (enqueue_started)
            poisoned_ = true;
        if (stream_dirty) {
            if (cudaStreamSynchronize(vae_encoder_->stream()) != cudaSuccess)
                poisoned_ = true;
        }
        throw;
    }
}

ImageResult Pipeline::run(const internal::ImagesTextToImageEditRequest& request,
                          internal::ConfigView config) {
    if (poisoned_) {
        throw std::runtime_error(
            "kandinsky_imagesr pipeline is unusable after an unrecoverable CUDA stream failure");
    }
    const auto resolved = resolve_request_config(
        config_, Span<const internal::ConfigField>{config_fields_.data(), config_fields_.size()},
        config);
    if (request.images.size() != 1 || !request.prompt.empty() || !request.initial_latents.empty()) {
        throw std::invalid_argument(
            "kandinsky_imagesr requires one RGB image, an empty prompt, and no initial_latents");
    }

    const std::int32_t tile_size = config_.tile_size;
    const std::int32_t lq_tile = tile_size / resolved.upscale_factor;
    const auto plan =
        plan_tiling(request.images[0], lq_tile, resolved.upscale_factor, resolved.overlap);
    const auto padded = validate_and_pad_input(request.images[0], lq_tile);

    const std::size_t out_plane =
        static_cast<std::size_t>(plan.out_h) * static_cast<std::size_t>(plan.out_w);
    std::vector<float> accum_chw(3 * out_plane, 0.0F);
    std::vector<float> weight_hw(out_plane, 0.0F);
    std::vector<float> tile_out(static_cast<std::size_t>(3) * static_cast<std::size_t>(tile_size) *
                                static_cast<std::size_t>(tile_size));

    for (std::size_t r = 0; r < plan.tops.size(); ++r) {
        const std::int32_t top_hr = plan.tops[r] * resolved.upscale_factor;
        const bool is_top =
            (r == 0) || (plan.tops[r - 1] * resolved.upscale_factor + tile_size <= top_hr);
        const bool is_bottom = (r + 1 == plan.tops.size()) ||
                               (top_hr + tile_size <= plan.tops[r + 1] * resolved.upscale_factor);
        for (std::size_t c = 0; c < plan.lefts.size(); ++c) {
            const std::int32_t left_hr = plan.lefts[c] * resolved.upscale_factor;
            const bool is_left =
                (c == 0) || (plan.lefts[c - 1] * resolved.upscale_factor + tile_size <= left_hr);
            const bool is_right =
                (c + 1 == plan.lefts.size()) ||
                (left_hr + tile_size <= plan.lefts[c + 1] * resolved.upscale_factor);
            const auto tile_in =
                extract_and_upscale_tile(padded, plan.tops[r], plan.lefts[c], lq_tile, tile_size);
            run_tile(tile_in, resolved.timestep_index, static_cast<float>(resolved.timestep),
                     tile_out);
            const auto window =
                boundary_aware_window(tile_size, tile_size, is_top, is_bottom, is_left, is_right);
            accumulate_tile(tile_out.data(), window.data(), tile_size, top_hr, left_hr, plan.out_h,
                            plan.out_w, accum_chw, weight_hw);
        }
    }

    return finalize_blended_image(accum_chw, weight_hw, plan.out_h, plan.out_w,
                                  plan.orig_h * resolved.upscale_factor,
                                  plan.orig_w * resolved.upscale_factor);
}

} // namespace trtmc::kandinsky_imagesr
