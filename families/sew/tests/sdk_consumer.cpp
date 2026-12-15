/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/audio.hpp"

#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
int main(int argc, char** argv) {
    if (argc != 5)
        return 2;
    try {
        nlohmann::json input;
        std::ifstream(argv[3]) >> input;
        auto samples = input.at("samples").get<std::vector<float>>();
        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        auto model = trtmc::Model::load(argv[1], options);
        auto task = model.task<trtmc::AudioToFrameFeatures>();
        trtmc::AudioView audio{
            {samples.data(), samples.size()},
            (input.contains("sample_rate")
                 ? std::optional<uint32_t>{input.at("sample_rate").get<uint32_t>()}
                 : std::nullopt),
            input.value("channels", 1U)};
        auto result = task.run({audio});
        const auto features = result.features();
        std::ofstream raw(std::string(argv[4]) + ".f32", std::ios::binary);
        raw.write(reinterpret_cast<const char*>(features.values.data()),
                  features.values.size() * sizeof(float));
        std::ofstream(argv[4]) << nlohmann::json{{"rows", features.rows},
                                                 {"columns", features.columns},
                                                 {"sample_rate", result.sample_rate()},
                                                 {"frame_stride_samples",
                                                  result.frame_stride_samples()},
                                                 {"first_frame_center_samples",
                                                  result.first_frame_center_samples()}}
                                      .dump();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
