/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/internal/audio.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <mutex>

namespace trtmc::encodec {
struct Config {
    int sample_rate{24000}, codebooks{2}, codebook_size{1024}, hop{320}, max_samples{6400};
    std::string codec_id;
    std::string primary_task{"audio_to_codec_tokens"};
    bool valid() const;
};
class Pipeline final : public IAudioCodec,
                       public internal::IModel,
                       public internal::IAudioToCodecTokens,
                       public internal::ICodecTokensToAudio {
  public:
    Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
             Config config);
    const char* task() const noexcept override { return config_.primary_task.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::CodecTokenPacket run(const internal::AudioToCodecTokensRequest&,
                                   internal::ConfigView) override;
    internal::AudioResult run(const internal::CodecTokensToAudioRequest&,
                              internal::ConfigView) override;
    AudioCodecTokens encode(const AudioCodecRequest&) override;
    AudioResult decode(const AudioCodecTokens&) override;

  private:
    AudioResult decode_packet(const internal::CodecTokenPacketView&);
    std::unique_ptr<ITrtModule> encoder_, decoder_;
    Config config_;
    std::mutex encode_mutex_, decode_mutex_;
};
} // namespace trtmc::encodec
