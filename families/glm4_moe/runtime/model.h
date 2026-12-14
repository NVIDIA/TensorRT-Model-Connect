/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/glm4_moe/runtime/kv_cache.h"
#include "families/glm4_moe/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/device_tensor.h"
#include "trtmc/runtime/trt_module.h"

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

namespace trtmc::glm4_moe {

struct ModelConfig {
    std::int32_t vocab_size{0};
    std::int32_t hidden_size{0};
    std::int32_t num_layers{0};
    std::vector<std::int32_t> eos_token_ids;
};

class OwnedStream {
  public:
    OwnedStream();
    ~OwnedStream();
    OwnedStream(OwnedStream&& other) noexcept : stream_(std::exchange(other.stream_, nullptr)) {}
    OwnedStream& operator=(OwnedStream&& other) noexcept;
    OwnedStream(const OwnedStream&) = delete;
    OwnedStream& operator=(const OwnedStream&) = delete;

    cudaStream_t get() const noexcept { return stream_; }

  private:
    cudaStream_t stream_{nullptr};
};

// Autoregressive continuation with host-side token embedding lookup,
// per-layer TensorRT engines sharing one CUDA stream and in-place KV caches,
// and a separate LM-head engine.
class Glm4MoeModel final : public internal::IModel, public internal::ITextContinuation {
  public:
    Glm4MoeModel(OwnedStream stream, BundleReader reader,
                 std::vector<std::unique_ptr<ITrtModule>> layers, std::unique_ptr<ITrtModule> head,
                 std::unique_ptr<KvCache> cache, std::unique_ptr<Tokenizer> tokenizer,
                 ModelConfig config);

    const char* task() const noexcept override { return internal::ITextContinuation::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView config) override;

  private:
    std::vector<std::int32_t> prompt_ids(const internal::TextSource& prefix) const;
    void step(std::int32_t token_id, std::int32_t position, bool need_logits,
              std::vector<float>& logits);

    // stream_ is declared first so it outlives all modules and device buffers.
    OwnedStream stream_;
    BundleReader reader_;
    std::vector<std::unique_ptr<ITrtModule>> layers_;
    std::unique_ptr<ITrtModule> head_;
    std::unique_ptr<KvCache> cache_;
    std::unique_ptr<Tokenizer> tokenizer_;
    ModelConfig config_;
    std::array<DeviceTensor, 2> hidden_bufs_;
    DeviceTensor pos_buf_;
    std::vector<char> host_embed_row_;
    std::int32_t host_position_{0};
    bool stream_failed_{false};
    std::mutex generation_;
};

} // namespace trtmc::glm4_moe
