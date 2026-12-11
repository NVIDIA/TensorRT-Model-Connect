/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_factory.h"

#include <stdexcept>
namespace {
class Fixture final : public trtmc::IAudioDiffusionGeneration {
  public:
    trtmc::AudioResult generate_audio(const std::string& prompt,
                                      const trtmc::AudioDiffusionConfig& config) override {
        if (prompt == "tone") {
            if (config.num_steps != 3 || config.duration_seconds != 1.25F ||
                config.guidance_scale != 2.5F || config.seed != 7 ||
                config.negative_prompt != "noise" ||
                config.initial_latents != std::vector<float>{.1F, -.2F, .3F})
                throw std::invalid_argument("audio diffusion request fields changed");
        } else if (prompt == "defaults") {
            if (config.num_steps != 0 || config.duration_seconds != 0 ||
                config.guidance_scale != -1 || config.seed != -1 ||
                !config.negative_prompt.empty() || !config.initial_latents.empty())
                throw std::invalid_argument("audio diffusion defaults changed");
        } else
            throw std::invalid_argument("unexpected protocol fixture prompt");
        return {{.25F, .5F, -.125F, .75F}, 4, 32000, 2};
    }
};
} // namespace
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext&) {
    return new Fixture;
}
