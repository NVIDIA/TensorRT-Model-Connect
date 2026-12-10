/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/tensor.h"

#include <cstdint>
#include <cuda_runtime_api.h>
#include <string>
#include <vector>

namespace trtmc {
class ITrtModule;
}

namespace trtmc::deepseek_v4 {

enum class LayerKind {
    kSliding = 0,
    kCsa = 1,
    kHca = 2,
};

struct StageSpec {
    std::string plan_name;
    std::int32_t start_layer{0};
    std::int32_t end_layer{0};
    bool has_csa{false};
    bool has_hca{false};
};

struct StateConfig {
    std::int32_t num_layers{0};
    std::int32_t head_dim{0};
    std::int32_t index_head_dim{0};
    std::int32_t sliding_window{0};
    std::int32_t csa_compress_rate{0};
    std::int32_t hca_compress_rate{0};
    std::int32_t max_sequence_length{0};
    std::vector<LayerKind> layer_kinds;
};

class CacheState {
  public:
    CacheState(StateConfig config, cudaStream_t stream);

    bool ok() const { return ok_; }
    std::int32_t max_sequence_length() const { return cfg_.max_sequence_length; }
    std::int32_t max_csa() const { return max_csa_; }
    std::int32_t max_hca() const { return max_hca_; }

    void reset();
    void bind_stage(ITrtModule& module, const StageSpec& stage);
    void prepare_masks(std::int32_t pos);
    void attach_stage_inputs(TensorMap& inputs, const StageSpec& stage);
    void update_stage(const ITrtModule& module, const StageSpec& stage, std::int32_t pos);

  private:
    struct LayerBuffers {
        LayerKind kind{LayerKind::kSliding};
        DeviceTensor sliding_kv;
        DeviceTensor comp_cache;
        DeviceTensor comp_buf_kv;
        DeviceTensor comp_buf_gate;
        DeviceTensor comp_prior_kv;
        DeviceTensor comp_prior_gate;
        DeviceTensor idx_cache;
        DeviceTensor idx_buf_kv;
        DeviceTensor idx_buf_gate;
        DeviceTensor idx_prior_kv;
        DeviceTensor idx_prior_gate;
    };

    StateConfig cfg_;
    cudaStream_t stream_{nullptr};
    std::int32_t max_csa_{1};
    std::int32_t max_hca_{1};
    bool ok_{false};
    std::vector<LayerBuffers> layers_;
    std::vector<float> neg_inf_comp_;
    std::vector<float> neg_inf_idx_;
    std::int32_t pos_host_{0};
    std::int32_t csa_emit_pos_host_{0};
    std::int32_t hca_emit_pos_host_{0};
    std::vector<float> sliding_mask_;
    std::vector<float> csa_mask_;
    std::vector<float> hca_mask_;
};

} // namespace trtmc::deepseek_v4
