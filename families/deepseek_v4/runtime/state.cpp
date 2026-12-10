/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_v4/runtime/state.h"

#include "families/deepseek_v4/runtime/tensor_names.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace trtmc::deepseek_v4 {

namespace {

void check_cuda(cudaError_t status, const char* what) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("DeepSeek-V4 CUDA error during ") + what);
}

void zero_tensor(DeviceTensor& tensor, cudaStream_t stream) {
    if (tensor.data() == nullptr)
        return;
    check_cuda(cudaMemsetAsync(tensor.data(), 0, tensor.nbytes(), stream), "cache memset");
}

void copy_d2d(void* dst, const void* src, std::size_t bytes, cudaStream_t stream,
              const char* what) {
    if (dst == nullptr || src == nullptr)
        throw std::runtime_error(std::string("DeepSeek-V4 null device pointer during ") + what);
    check_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, stream), what);
}

void bind_checked(ITrtModule& module, const std::string& name, DeviceTensor& tensor) {
    if (!module.has_input(name) || module.tensor_shape(name) != tensor.shape() ||
        module.tensor_dtype(name) != tensor.dtype()) {
        throw std::runtime_error("DeepSeek-V4 stage tensor contract mismatch: " + name);
    }
    module.bind_external(name, tensor.data());
}

} // namespace

CacheState::CacheState(StateConfig config, cudaStream_t stream)
    : cfg_(std::move(config)), stream_(stream) {
    max_csa_ = std::max(1, cfg_.max_sequence_length / cfg_.csa_compress_rate);
    max_hca_ = std::max(1, cfg_.max_sequence_length / cfg_.hca_compress_rate);
    neg_inf_comp_.assign(static_cast<std::size_t>(cfg_.csa_compress_rate) *
                             static_cast<std::size_t>(cfg_.head_dim),
                         -std::numeric_limits<float>::infinity());
    neg_inf_idx_.assign(static_cast<std::size_t>(cfg_.csa_compress_rate) *
                            static_cast<std::size_t>(cfg_.index_head_dim),
                        -std::numeric_limits<float>::infinity());
    sliding_mask_.resize(static_cast<std::size_t>(cfg_.sliding_window));
    csa_mask_.resize(static_cast<std::size_t>(max_csa_ + 1));
    hca_mask_.resize(static_cast<std::size_t>(max_hca_ + 1));

    layers_.reserve(static_cast<std::size_t>(cfg_.num_layers));
    ok_ = true;
    for (std::int32_t i = 0; i < cfg_.num_layers; ++i) {
        LayerBuffers buf;
        buf.kind = cfg_.layer_kinds[static_cast<std::size_t>(i)];
        buf.sliding_kv =
            DeviceTensor({cfg_.sliding_window - 1, cfg_.head_dim}, DType::kBFloat16, stream_);
        ok_ = ok_ && buf.sliding_kv.ok();
        if (buf.kind == LayerKind::kCsa) {
            const auto r = cfg_.csa_compress_rate;
            const auto d = cfg_.head_dim;
            const auto id = cfg_.index_head_dim;
            buf.comp_cache = DeviceTensor({max_csa_, d}, DType::kBFloat16, stream_);
            buf.comp_buf_kv = DeviceTensor({r - 1, 2 * d}, DType::kBFloat16, stream_);
            buf.comp_buf_gate = DeviceTensor({r - 1, 2 * d}, DType::kBFloat16, stream_);
            buf.comp_prior_kv = DeviceTensor({r, d}, DType::kBFloat16, stream_);
            buf.comp_prior_gate = DeviceTensor({r, d}, DType::kFloat32, stream_);
            buf.idx_cache = DeviceTensor({max_csa_, id}, DType::kBFloat16, stream_);
            buf.idx_buf_kv = DeviceTensor({r - 1, 2 * id}, DType::kBFloat16, stream_);
            buf.idx_buf_gate = DeviceTensor({r - 1, 2 * id}, DType::kBFloat16, stream_);
            buf.idx_prior_kv = DeviceTensor({r, id}, DType::kBFloat16, stream_);
            buf.idx_prior_gate = DeviceTensor({r, id}, DType::kFloat32, stream_);
            ok_ = ok_ && buf.comp_cache.ok() && buf.comp_buf_kv.ok() && buf.comp_buf_gate.ok() &&
                  buf.comp_prior_kv.ok() && buf.comp_prior_gate.ok() && buf.idx_cache.ok() &&
                  buf.idx_buf_kv.ok() && buf.idx_buf_gate.ok() && buf.idx_prior_kv.ok() &&
                  buf.idx_prior_gate.ok();
        } else if (buf.kind == LayerKind::kHca) {
            const auto r = cfg_.hca_compress_rate;
            const auto d = cfg_.head_dim;
            buf.comp_cache = DeviceTensor({max_hca_, d}, DType::kBFloat16, stream_);
            buf.comp_buf_kv = DeviceTensor({r - 1, d}, DType::kBFloat16, stream_);
            buf.comp_buf_gate = DeviceTensor({r - 1, d}, DType::kBFloat16, stream_);
            ok_ = ok_ && buf.comp_cache.ok() && buf.comp_buf_kv.ok() && buf.comp_buf_gate.ok();
        }
        layers_.push_back(std::move(buf));
    }
    if (ok_)
        reset();
}

void CacheState::reset() {
    try {
        for (auto& layer : layers_) {
            zero_tensor(layer.sliding_kv, stream_);
            if (layer.kind == LayerKind::kCsa) {
                zero_tensor(layer.comp_cache, stream_);
                zero_tensor(layer.comp_buf_kv, stream_);
                zero_tensor(layer.comp_buf_gate, stream_);
                zero_tensor(layer.comp_prior_kv, stream_);
                zero_tensor(layer.idx_cache, stream_);
                zero_tensor(layer.idx_buf_kv, stream_);
                zero_tensor(layer.idx_buf_gate, stream_);
                zero_tensor(layer.idx_prior_kv, stream_);
                check_cuda(cudaMemcpyAsync(layer.comp_prior_gate.data(), neg_inf_comp_.data(),
                                           layer.comp_prior_gate.nbytes(), cudaMemcpyHostToDevice,
                                           stream_),
                           "reset comp_prior_gate");
                check_cuda(cudaMemcpyAsync(layer.idx_prior_gate.data(), neg_inf_idx_.data(),
                                           layer.idx_prior_gate.nbytes(), cudaMemcpyHostToDevice,
                                           stream_),
                           "reset idx_prior_gate");
            } else if (layer.kind == LayerKind::kHca) {
                zero_tensor(layer.comp_cache, stream_);
                zero_tensor(layer.comp_buf_kv, stream_);
                zero_tensor(layer.comp_buf_gate, stream_);
            }
        }
        check_cuda(cudaStreamSynchronize(stream_), "reset sync");
    } catch (...) {
        cudaStreamSynchronize(stream_);
        throw;
    }
}

void CacheState::bind_stage(ITrtModule& module, const StageSpec& stage) {
    for (std::int32_t layer = stage.start_layer; layer < stage.end_layer; ++layer) {
        auto& buf = layers_[static_cast<std::size_t>(layer)];
        bind_checked(module, layer_tensor_name("sliding_kv", layer), buf.sliding_kv);
        if (buf.kind == LayerKind::kCsa) {
            bind_checked(module, layer_tensor_name("comp_cache", layer), buf.comp_cache);
            bind_checked(module, layer_tensor_name("comp_buf_kv", layer), buf.comp_buf_kv);
            bind_checked(module, layer_tensor_name("comp_buf_gate", layer), buf.comp_buf_gate);
            bind_checked(module, layer_tensor_name("comp_prior_kv", layer), buf.comp_prior_kv);
            bind_checked(module, layer_tensor_name("comp_prior_gate", layer), buf.comp_prior_gate);
            bind_checked(module, layer_tensor_name("idx_cache", layer), buf.idx_cache);
            bind_checked(module, layer_tensor_name("idx_buf_kv", layer), buf.idx_buf_kv);
            bind_checked(module, layer_tensor_name("idx_buf_gate", layer), buf.idx_buf_gate);
            bind_checked(module, layer_tensor_name("idx_prior_kv", layer), buf.idx_prior_kv);
            bind_checked(module, layer_tensor_name("idx_prior_gate", layer), buf.idx_prior_gate);
        } else if (buf.kind == LayerKind::kHca) {
            bind_checked(module, layer_tensor_name("comp_cache", layer), buf.comp_cache);
            bind_checked(module, layer_tensor_name("comp_buf_kv", layer), buf.comp_buf_kv);
            bind_checked(module, layer_tensor_name("comp_buf_gate", layer), buf.comp_buf_gate);
        }
    }
}

void CacheState::prepare_masks(std::int32_t pos) {
    const float neg_inf = -std::numeric_limits<float>::infinity();
    pos_host_ = pos;

    const std::int32_t win = cfg_.sliding_window;
    const std::int32_t valid_past = std::min(pos, win - 1);
    std::fill(sliding_mask_.begin(), sliding_mask_.end(), neg_inf);
    std::fill(sliding_mask_.begin(), sliding_mask_.begin() + valid_past, 0.0F);
    sliding_mask_[static_cast<std::size_t>(win - 1)] = 0.0F;

    const std::int32_t csa_r = cfg_.csa_compress_rate;
    const std::int32_t csa_past = pos / csa_r;
    const bool csa_emit = ((pos + 1) % csa_r) == 0;
    csa_emit_pos_host_ = std::max(0, pos + 1 - csa_r);
    std::fill(csa_mask_.begin(), csa_mask_.end(), neg_inf);
    std::fill(csa_mask_.begin(), csa_mask_.begin() + std::min(csa_past, max_csa_), 0.0F);
    if (csa_emit)
        csa_mask_[static_cast<std::size_t>(max_csa_)] = 0.0F;

    const std::int32_t hca_r = cfg_.hca_compress_rate;
    const std::int32_t hca_past = pos / hca_r;
    const bool hca_emit = ((pos + 1) % hca_r) == 0;
    hca_emit_pos_host_ = std::max(0, pos + 1 - hca_r);
    std::fill(hca_mask_.begin(), hca_mask_.end(), neg_inf);
    std::fill(hca_mask_.begin(), hca_mask_.begin() + std::min(hca_past, max_hca_), 0.0F);
    if (hca_emit)
        hca_mask_[static_cast<std::size_t>(max_hca_)] = 0.0F;
}

void CacheState::attach_stage_inputs(TensorMap& inputs, const StageSpec& stage) {
    inputs["position_id"] = Tensor{&pos_host_, {1}, DType::kInt32};
    inputs["sliding_mask"] =
        Tensor{sliding_mask_.data(), {1, cfg_.sliding_window}, DType::kFloat32};
    if (stage.has_csa) {
        inputs["csa_mask"] = Tensor{csa_mask_.data(), {1, max_csa_ + 1}, DType::kFloat32};
        inputs["csa_emit_pos"] = Tensor{&csa_emit_pos_host_, {1}, DType::kInt32};
    }
    if (stage.has_hca) {
        inputs["hca_mask"] = Tensor{hca_mask_.data(), {1, max_hca_ + 1}, DType::kFloat32};
        inputs["hca_emit_pos"] = Tensor{&hca_emit_pos_host_, {1}, DType::kInt32};
    }
}

void CacheState::update_stage(const ITrtModule& module, const StageSpec& stage, std::int32_t pos) {
    const std::size_t kv_row_bytes = static_cast<std::size_t>(cfg_.head_dim) * 2U;
    const std::size_t idx_row_bytes = static_cast<std::size_t>(cfg_.index_head_dim) * 2U;
    const std::size_t win_slot = static_cast<std::size_t>(pos % (cfg_.sliding_window - 1));

    for (std::int32_t layer = stage.start_layer; layer < stage.end_layer; ++layer) {
        auto& buf = layers_[static_cast<std::size_t>(layer)];
        auto* win_dst = static_cast<std::uint8_t*>(buf.sliding_kv.data()) + win_slot * kv_row_bytes;
        copy_d2d(win_dst, module.device_ptr(layer_tensor_name("present_kv", layer)), kv_row_bytes,
                 stream_, "present_kv");

        if (buf.kind == LayerKind::kCsa) {
            const std::int32_t r = cfg_.csa_compress_rate;
            const std::int32_t slot = pos % r;
            if (slot < r - 1) {
                const auto off_c = static_cast<std::size_t>(slot) * (2U * kv_row_bytes);
                copy_d2d(static_cast<std::uint8_t*>(buf.comp_buf_kv.data()) + off_c,
                         module.device_ptr(layer_tensor_name("comp_step_kv", layer)),
                         2U * kv_row_bytes, stream_, "comp_step_kv");
                copy_d2d(static_cast<std::uint8_t*>(buf.comp_buf_gate.data()) + off_c,
                         module.device_ptr(layer_tensor_name("comp_step_gate", layer)),
                         2U * kv_row_bytes, stream_, "comp_step_gate");
                const auto off_i = static_cast<std::size_t>(slot) * (2U * idx_row_bytes);
                copy_d2d(static_cast<std::uint8_t*>(buf.idx_buf_kv.data()) + off_i,
                         module.device_ptr(layer_tensor_name("idx_step_kv", layer)),
                         2U * idx_row_bytes, stream_, "idx_step_kv");
                copy_d2d(static_cast<std::uint8_t*>(buf.idx_buf_gate.data()) + off_i,
                         module.device_ptr(layer_tensor_name("idx_step_gate", layer)),
                         2U * idx_row_bytes, stream_, "idx_step_gate");
            } else {
                const std::int32_t entry = pos / r;
                if (entry < max_csa_) {
                    copy_d2d(static_cast<std::uint8_t*>(buf.comp_cache.data()) +
                                 static_cast<std::size_t>(entry) * kv_row_bytes,
                             module.device_ptr(layer_tensor_name("comp_emitted_kv", layer)),
                             kv_row_bytes, stream_, "comp_emitted_kv");
                    copy_d2d(static_cast<std::uint8_t*>(buf.idx_cache.data()) +
                                 static_cast<std::size_t>(entry) * idx_row_bytes,
                             module.device_ptr(layer_tensor_name("idx_emitted_kv", layer)),
                             idx_row_bytes, stream_, "idx_emitted_kv");
                }
                copy_d2d(buf.comp_prior_kv.data(),
                         module.device_ptr(layer_tensor_name("comp_emitted_ca_kv", layer)),
                         buf.comp_prior_kv.nbytes(), stream_, "comp_prior_kv");
                copy_d2d(buf.comp_prior_gate.data(),
                         module.device_ptr(layer_tensor_name("comp_emitted_ca_gate", layer)),
                         buf.comp_prior_gate.nbytes(), stream_, "comp_prior_gate");
                copy_d2d(buf.idx_prior_kv.data(),
                         module.device_ptr(layer_tensor_name("idx_emitted_ca_kv", layer)),
                         buf.idx_prior_kv.nbytes(), stream_, "idx_prior_kv");
                copy_d2d(buf.idx_prior_gate.data(),
                         module.device_ptr(layer_tensor_name("idx_emitted_ca_gate", layer)),
                         buf.idx_prior_gate.nbytes(), stream_, "idx_prior_gate");
            }
        } else if (buf.kind == LayerKind::kHca) {
            const std::int32_t r = cfg_.hca_compress_rate;
            const std::int32_t slot = pos % r;
            if (slot < r - 1) {
                const auto off = static_cast<std::size_t>(slot) * kv_row_bytes;
                copy_d2d(static_cast<std::uint8_t*>(buf.comp_buf_kv.data()) + off,
                         module.device_ptr(layer_tensor_name("comp_step_kv", layer)), kv_row_bytes,
                         stream_, "hca_step_kv");
                copy_d2d(static_cast<std::uint8_t*>(buf.comp_buf_gate.data()) + off,
                         module.device_ptr(layer_tensor_name("comp_step_gate", layer)),
                         kv_row_bytes, stream_, "hca_step_gate");
            } else {
                const std::int32_t entry = pos / r;
                if (entry < max_hca_) {
                    copy_d2d(static_cast<std::uint8_t*>(buf.comp_cache.data()) +
                                 static_cast<std::size_t>(entry) * kv_row_bytes,
                             module.device_ptr(layer_tensor_name("comp_emitted_kv", layer)),
                             kv_row_bytes, stream_, "hca_emitted_kv");
                }
            }
        }
    }
}

} // namespace trtmc::deepseek_v4
