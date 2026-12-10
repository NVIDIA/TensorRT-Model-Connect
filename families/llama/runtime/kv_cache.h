/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// LlamaKvCache: autoregressive KV cache state manager.
// HF equivalent: DynamicCache / past_key_values.
//
// Manages per-layer K/V device tensors and position tracking. Native TensorRT
// KV engines update these buffers in place; standard engines use present rows
// plus an attention mask. Runtime-sized engines (dynamic cache rows) bind only
// the valid prefix of the allocation, rounded up to a row bucket, so attention
// cost follows the context rather than the allocated capacity.

#include "families/llama/runtime/inference_state.h"
#include "trtmc/runtime/device_tensor.h"

#include <cstdint>
#include <string>
#include <vector>

namespace trtmc {

class ITrtModule;

// Explicit tensor names for KV cache I/O binding.
// Per-layer vectors hold expanded names; scalar names are for single inputs.
struct LlamaKvCacheNames {
    std::vector<std::string> cache_k;
    std::vector<std::string> cache_v;
    std::vector<std::string> present_k;
    std::vector<std::string> present_v;
    std::string cache_write_indices{"cache_write_indices"};
    std::string key_value_lengths{"key_value_lengths"};
    std::string key_positions{"key_positions"};
    std::string position_id{"position_id"};
    std::string attention_mask{"attention_mask"};
};

// Geometry shared by the decoder and prefill plans of one loaded bundle.
struct LlamaKvPlanLayout {
    int32_t layers, capacity, heads, head_dim;
    DType dtype;
    bool native, dynamic;
};
void validate_llama_kv_plan(const ITrtModule& module, const LlamaKvPlanLayout& layout,
                            int32_t query_rows);

class LlamaKvCache : public LlamaInferenceState {
  public:
    // Allocate cache buffers for the given configuration.
    // kv_dim = num_kv_heads * head_dim (size of one K or V row per layer).
    // cache_dtype controls the element type for K/V cache buffers (default FP32).
    // names provides explicit tensor names for engine I/O binding.
    LlamaKvCache(int32_t num_layers, int32_t max_length, int32_t kv_dim, cudaStream_t stream,
                 DType cache_dtype = DType::kFloat32, LlamaKvCacheNames names = {});

    // --- LlamaInferenceState overrides ---
    void reset() override;
    void bind_to(ITrtModule& module) override;
    void prepare_step(TensorMap& inputs, int32_t seq_len = 1) override;
    void advance(int32_t n_tokens = 1) override;
    // Rejects a prompt longer than the cache with internal::ConfigError, the
    // request-rejection type callers answer as a request error. The cache never
    // drops rows: advance() throws once it is full, and the pipeline stops
    // generating before that.
    void set_prompt_length(int32_t prompt_length) override;
    int32_t position() const override { return position_; }
    int32_t max_length() const override { return max_length_; }
    int32_t num_layers() const override { return num_layers_; }
    bool needs_attention_mask() const override { return !native_kv_update_enabled_; }
    std::size_t device_memory_bytes() const override;
    const char* state_type() const override { return "dense_kv_cache"; }
    bool ok() const override;

    // Rows a native engine with a `key_positions` input attends over: the
    // valid context rounded up to the 32-row bucket, capped at the capacity.
    int32_t active_key_rows(int32_t valid_rows) const;

    // --- LlamaKvCache-specific methods (not on the interface) ---

    // Direct access for advanced use (cross-attention, VL embedding).
    DeviceTensor& cache_k(int32_t layer) { return cache_k_[static_cast<std::size_t>(layer)]; }
    DeviceTensor& cache_v(int32_t layer) { return cache_v_[static_cast<std::size_t>(layer)]; }

    // Complete a batched prefill and advance position_ to seq_len. Native
    // TensorRT KV engines have already updated the aliased cache in place;
    // standard engines copy their per-layer outputs into the cache.
    void write_prefill_kv(const std::vector<const void*>& prefill_k,
                          const std::vector<const void*>& prefill_v, int32_t seq_len);

    // Prepare a multi-token block whose new tokens may attend bidirectionally
    // to one another while still seeing the valid prefix cache.
    void prepare_bidirectional_step(TensorMap& inputs, int32_t seq_len);

    // Append batched present K/V at the current position. Used after causal
    // block verification in diffusion-style text decoders.
    void append_prefill_kv(const std::vector<const void*>& prefill_k,
                           const std::vector<const void*>& prefill_v, int32_t seq_len);

    // Move the logical cache length without touching device memory. Stale rows
    // remain masked out by subsequent prepare_step calls.
    void set_position(int32_t position);

    // Bind prefill KV tensors. Native TensorRT engines bind cache and present
    // to the same full-capacity storage; standard engines bind cache inputs only.
    void bind_cache_inputs(ITrtModule& module);

  private:
    bool configure_binding_mode(ITrtModule& module);
    void validate_native_kv_contract(ITrtModule& module) const;
    void validate_native_aliases(const std::vector<const void*>& present_k,
                                 const std::vector<const void*>& present_v) const;
    void ensure_standard_present_buffers();
    void bind_native_cache(ITrtModule& module);
    void write_native_kv_inputs(TensorMap& inputs, int32_t seq_len);
    void write_position_input(TensorMap& inputs, int32_t seq_len);
    void write_batched_mask(TensorMap& inputs, int32_t seq_len);
    void write_bidirectional_mask(TensorMap& inputs, int32_t seq_len);
    void write_decode_mask(TensorMap& inputs);
    // Cache rows the next step binds: the allocation for static engines, the
    // bucketed valid prefix for runtime-sized ones.
    int32_t step_cache_rows() const;
    void bind_dynamic_cache_rows(ITrtModule& module, int32_t cache_rows);
    void rebind_cache_rows(int32_t cache_rows);

    std::vector<DeviceTensor> cache_k_; // [num_layers], shape [max_length, kv_dim]
    std::vector<DeviceTensor> cache_v_; // [num_layers]
    // Standard-only single-step outputs, allocated lazily when a standard engine is bound.
    std::vector<DeviceTensor> present_k_;
    std::vector<DeviceTensor> present_v_;
    int32_t num_layers_{0};
    int32_t max_length_{0};
    int32_t kv_dim_{0};
    int32_t position_{0};
    cudaStream_t stream_{nullptr};
    // Buffers owned by this object — Tensor.data in prepare_step() points here.
    std::vector<float> mask_buf_;
    std::vector<int32_t> pos_buf_vec_;
    int32_t cache_write_index_{0};
    int32_t key_value_length_{0};
    // 0..capacity-1; bound with length active_key_rows() when the native
    // engine slices its cache to the active rows.
    std::vector<int32_t> key_positions_;
    bool slices_active_rows_{false};
    bool has_position_input_{false};
    bool binding_mode_initialized_{false};
    bool native_kv_update_enabled_{false};
    bool dynamic_binding_enabled_{false};
    int32_t bound_cache_rows_{0};
    DType cache_dtype_{DType::kFloat32};
    std::size_t cache_element_size_{sizeof(float)};
    LlamaKvCacheNames names_;
    ITrtModule* bound_module_{nullptr};
};

} // namespace trtmc
