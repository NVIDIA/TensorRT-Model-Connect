/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <fstream>
#include <iostream>
#include <trtmc/runtime/family_loader.h>
#include <trtmc/task.h>
#include <trtmc/trtmc.hpp>

namespace {
void compare(const trtmc_f32_matrix_view_v1& matrix, const trtmc::EmbeddingResult& old,
             uint64_t rows) {
    if (old.dim <= 0 || matrix.rows != rows || matrix.columns != static_cast<uint64_t>(old.dim) ||
        matrix.count != rows * matrix.columns || matrix.count != old.data.size() || !matrix.data ||
        !std::equal(old.data.begin(), old.data.end(), matrix.data))
        throw std::runtime_error("ELF matrix dimensions or values differ from the neural operator");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument(
                "usage: test_elf_flow_numeric BUNDLE RUNTIME_ROOT INITIAL_F32");
        // The de-en profile stores 512 T5 channels per position. Its neural operator
        // consumes each input row followed by an equally wide self-conditioning row.
        constexpr size_t rows = 128, channels = 512;
        std::ifstream stream(argv[3], std::ios::binary);
        std::vector<float> initial(rows * channels), packed(rows * channels * 2);
        if (!stream.read(reinterpret_cast<char*>(initial.data()), initial.size() * sizeof(float)) ||
            stream.peek() != std::char_traits<char>::eof())
            throw std::runtime_error("invalid de-en initial replay tensor");
        for (size_t row = 0; row < rows; ++row)
            std::copy_n(initial.data() + row * channels, channels,
                        packed.data() + row * channels * 2);
        auto original = trtmc::load_task(argv[1], argv[2]);
        auto& solver = dynamic_cast<trtmc::INeuralOperator&>(*original);
        trtmc::LoadOptions load;
        load.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], load);
        const trtmc::FloatMatrixView logical{{initial.data(), initial.size()}, rows, channels};
        const trtmc::Config options{{"self_cond_cfg_scale", 1.0}};
        for (bool decode : {false, true}) {
            const float controls[] = {0.5F, 1.F, decode ? 1.F : 0.F};
            auto old =
                solver.solve(packed.data(), static_cast<int32_t>(packed.size()), controls, 3);
            if (decode) {
                auto out =
                    model.task<trtmc::LatentToTokenLogits>().run({logical, {}, 0.5}, options);
                compare(out.view().logits, old, rows);
            } else {
                auto out =
                    model.task<trtmc::LatentDenoisingStep>().run({logical, {}, 0.5}, options);
                compare(out.view().latents, old, rows);
            }
            std::cout << (decode ? "token_logits " : "denoised_latents ") << rows << 'x' << old.dim
                      << '\n';
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
