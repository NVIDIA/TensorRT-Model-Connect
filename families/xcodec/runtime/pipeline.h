/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>

namespace trtmc::xcodec {
struct Config {
    int sample_rate{16000}, codebooks{8}, codebook_size{1024}, hop{320}, max_samples{65536};
    std::string codec_id;
};
class Pipeline final : public IAudioCodec {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             Config config);
    AudioCodecTokens encode(const AudioCodecRequest&) override;
    AudioResult decode(const AudioCodecTokens&) override;

  private:
    std::unique_ptr<ITrtModule> encoder_, decoder_;
    Config config_;
    std::mutex encode_mutex_, decode_mutex_;
};
} // namespace trtmc::xcodec
