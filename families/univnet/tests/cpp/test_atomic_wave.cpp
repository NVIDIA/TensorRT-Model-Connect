/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "atomic_wave.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>

namespace fs = std::filesystem;

static std::string read_file(const fs::path& path) {
    std::ifstream file(path);
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

static void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}

static void exercise(const fs::path& root) {
    const auto input = root / "input";
    const auto output = root / "output.wav";
    std::ofstream(input) << "original input";
    std::ofstream(output) << "previous WAV";
    const std::array<fs::path, 2> sources{input, input};

    bool writer_failed = false;
    try {
        trtmc::univnet::write_atomic_wave(output, sources, [](FILE* file) {
            std::fputs("partial", file);
            throw std::runtime_error("simulated short write");
        });
    } catch (const std::runtime_error& error) {
        writer_failed = std::string(error.what()) == "simulated short write";
    }
    require(writer_failed && read_file(output) == "previous WAV",
            "A failed writer did not preserve the existing waveform.");

    bool alias_rejected = false;
    try {
        trtmc::univnet::write_atomic_wave(output, sources, [&](FILE* file) {
            std::fputs("complete", file);
            fs::remove(output);
            fs::create_hard_link(input, output);
        });
    } catch (const std::invalid_argument& error) {
        alias_rejected =
            std::string(error.what()).find("distinct from its inputs") != std::string::npos;
    }
    require(alias_rejected && fs::equivalent(input, output) && read_file(input) == "original input",
            "An input alias created during the write was not rejected.");

    fs::remove(output);
    trtmc::univnet::write_atomic_wave(output, sources,
                                      [](FILE* file) { std::fputs("complete", file); });
    require(read_file(output) == "complete", "A successful write did not publish the waveform.");
    require(std::distance(fs::directory_iterator(root), fs::directory_iterator()) == 2,
            "A staging path was left behind.");
}

int main() {
    std::string pattern = (fs::temp_directory_path() / "trtmc-univnet-wave-XXXXXX").string();
    if (!mkdtemp(pattern.data()))
        return 1;
    std::error_code error;
    try {
        exercise(pattern);
    } catch (const std::exception& exception) {
        std::cerr << exception.what() << '\n';
        fs::remove_all(pattern, error);
        return 1;
    }
    fs::remove_all(pattern, error);
    return error ? 1 : 0;
}
