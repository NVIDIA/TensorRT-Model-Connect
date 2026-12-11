/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// LanceKvCache: autoregressive KV cache state manager.
// HF equivalent: DynamicCache / past_key_values.
//
// Manages per-layer K/V device tensors, position tracking, and attention mask
// construction. Binds directly to a ITrtModule via bind_to().

#include "families/lance/runtime/inference_state.h"
#include "trtmc/runtime/device_tensor.h"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace trtmc {

class ITrtModule;

// Explicit tensor names for KV cache I/O binding.
// Per-layer vectors hold expanded names; scalar names are for single inputs.
struct LanceKvCacheNames {
    std::vector<std::string> cache_k;
    std::vector<std::string> cache_v;
    std::vector<std::string> present_k;
    std::vector<std::string> present_v;
    std::string position_id{"position_id"};
    std::string attention_mask{"attention_mask"};
};

class LanceKvCache : public LanceInferenceState {
  public:
    // Allocate cache buffers for the given configuration.
    // kv_dim = num_kv_heads * head_dim (size of one K or V row per layer).
    // cache_dtype controls the element type for K/V cache buffers (default FP32).
    // names provides explicit tensor names for engine I/O binding.
    LanceKvCache(int32_t num_layers, int32_t max_length, int32_t kv_dim, cudaStream_t stream,
                 DType cache_dtype = DType::kFloat32, LanceKvCacheNames names = {});

    // Validate the rows the backend can write or the pipeline can copy.
    static void validate_present(const ITrtModule& module, const LanceKvCacheNames& names,
                                 int32_t columns, DType dtype, int32_t min_rows, int32_t max_rows);
    void check_prefill_outputs(const ITrtModule& module, int32_t count) const;
    // --- LanceInferenceState overrides ---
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
    bool needs_attention_mask() const override { return true; }
    std::size_t device_memory_bytes() const override;
    const char* state_type() const override { return "dense_kv_cache"; }
    bool ok() const override;

    // --- LanceKvCache-specific methods (not on the interface) ---

    // Direct access for advanced use (cross-attention, VL embedding).
    DeviceTensor& cache_k(int32_t layer) { return cache_k_[static_cast<std::size_t>(layer)]; }
    DeviceTensor& cache_v(int32_t layer) { return cache_v_[static_cast<std::size_t>(layer)]; }

    // Write per-layer KV produced by a batched prefill engine into the cache
    // at positions [0, seq_len). Device-to-device copy on this cache's stream;
    // advances position_ to seq_len. Requires seq_len <= max_length.
    void write_prefill_kv(const std::vector<const void*>& prefill_k,
                          const std::vector<const void*>& prefill_v, int32_t seq_len);

    // Prepare a multi-token block whose new tokens may attend bidirectionally
    // to one another while still seeing the valid prefix cache.
    void prepare_bidirectional_step(TensorMap& inputs, int32_t seq_len);

    // Prepare a causal prompt with one bidirectional sub-block. Lance's
    // official x2t path uses this for the vision_start/image/vision_end span.
    void prepare_prefill_with_bidirectional_block(TensorMap& inputs, int32_t seq_len,
                                                  int32_t block_start, int32_t block_end);

    // Append batched present K/V at the current position. Used after causal
    // block verification in diffusion-style text decoders.
    void append_prefill_kv(const std::vector<const void*>& prefill_k,
                           const std::vector<const void*>& prefill_v, int32_t seq_len);

    // Move the logical cache length without touching device memory. Stale rows
    // remain masked out by subsequent prepare_step calls.
    void set_position(int32_t position);

    // Bind only the cache_k/v INPUT pointers to `module`. Used for the
    // prefill ITrtModule whose present_k/v outputs have shape (Sq, kv_dim)
    // — too big for LanceKvCache's single-row present buffer. The caller reads
    // the prefill outputs directly from the module's own allocations and
    // copies them via write_prefill_kv().
    void bind_cache_inputs(ITrtModule& module);

  private:
    void write_position_input(TensorMap& inputs, int32_t seq_len);
    void write_batched_mask(TensorMap& inputs, int32_t seq_len);
    void write_segmented_prefill_mask(TensorMap& inputs, int32_t seq_len, int32_t block_start,
                                      int32_t block_end);
    void write_bidirectional_mask(TensorMap& inputs, int32_t seq_len);
    void write_decode_mask(TensorMap& inputs);

    std::vector<DeviceTensor> cache_k_;   // [num_layers], shape [max_length, kv_dim]
    std::vector<DeviceTensor> cache_v_;   // [num_layers]
    std::vector<DeviceTensor> present_k_; // [num_layers], shape [1, kv_dim] (single step output)
    std::vector<DeviceTensor> present_v_; // [num_layers]
    int32_t num_layers_{0};
    int32_t max_length_{0};
    int32_t kv_dim_{0};
    int32_t position_{0};
    cudaStream_t stream_{nullptr};
    // Buffers owned by this object — Tensor.data in prepare_step() points here.
    std::vector<float> mask_buf_;
    std::vector<int32_t> pos_buf_vec_;
    std::array<int32_t, 3> mrope_pos_buf_{};
    bool has_position_input_{false};
    bool has_mrope_position_input_{false};
    DType cache_dtype_{DType::kFloat32};
    std::size_t cache_element_size_{sizeof(float)};
    LanceKvCacheNames names_;
    ITrtModule* bound_module_{nullptr};
};

} // namespace trtmc
