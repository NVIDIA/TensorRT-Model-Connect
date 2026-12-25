/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/elf_flow/runtime/runtime_config.h"

#include <iostream>
#include <stdexcept>
#include <string>

int main() {
    for (const char* name :
         {"text_generation", "conditional_text_generation", "unconditional_text_generation"})
        trtmc::elf_flow::validate_primary_task(name);
    for (const char* name : {"", "text_to_video", "latent_denoising_step"}) {
        try {
            trtmc::elf_flow::validate_primary_task(name);
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    const std::string valid =
        R"json({"max_length":32,"max_input_length":0,"input_dim":64,"text_encoder_dim":64,"vocab_size":100,"denoiser_noise_scale":1.0,"denoiser_p_mean":-1.5,"denoiser_p_std":0.8,"timestep_epsilon":0.05,"latent_mean":0.0,"latent_std":0.2,"encoder_pad_token_id":0})json";
    try {
        trtmc::elf_flow::validate_runtime_config_json(valid);
    } catch (const std::exception& error) {
        std::cerr << "valid runtime config rejected: " << error.what() << '\n';
        return 1;
    }

    const auto rejects = [](const std::string& text) {
        try {
            trtmc::elf_flow::validate_runtime_config_json(text);
        } catch (const std::exception&) {
            return true;
        }
        return false;
    };
    if (!rejects(valid.substr(0, valid.size() - 1) + ",\"extra\":1}"))
        return 1;
    for (const char* dimension :
         {"32.5", "-1", "4294967328", "18446744073709551615", "2147483647"}) {
        auto invalid = valid;
        invalid.replace(invalid.find("32"), 2, dimension);
        if (!rejects(invalid)) {
            std::cerr << "accepted invalid native geometry: " << dimension << '\n';
            return 1;
        }
    }
    auto wide_scale = valid;
    wide_scale.replace(wide_scale.find("-1.5"), 4, "1e100");
    return rejects(wide_scale) ? 0 : 1;
}
