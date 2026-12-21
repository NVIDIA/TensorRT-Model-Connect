/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/cli.h"

#include "atomic_wave.h"
#include "trtmc/audio.hpp"
#include "trtmc/bundle.h"

#include <array>
#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <regex>
#include <stdexcept>

namespace trtmc::univnet {
namespace {

struct Spectrogram {
    std::vector<float> mel;
    std::uint64_t frames;
};

Spectrogram read_spectrogram(const std::filesystem::path& path) {
    static_assert(std::numeric_limits<float>::is_iec559 && sizeof(float) == 4);
    const std::uint16_t one = 1;
    if (*reinterpret_cast<const unsigned char*>(&one) != 1)
        throw std::runtime_error("UnivNet NumPy and WAV I/O require a little-endian host");

    std::ifstream input(path, std::ios::binary);
    const std::array<unsigned char, 8> signature{0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0};
    std::array<unsigned char, 8> magic{};
    std::array<unsigned char, 2> size{};
    input.read(reinterpret_cast<char*>(magic.data()), magic.size());
    input.read(reinterpret_cast<char*>(size.data()), size.size());
    if (!input || magic != signature)
        throw std::invalid_argument("Expected a NumPy v1.0 file");
    const auto length = size[0] + 256u * size[1];
    if (length == 0 || length > 512)
        throw std::invalid_argument("Invalid UnivNet NumPy header length");
    std::string header(length, '\0');
    input.read(header.data(), header.size());
    // Accept the canonical v1.0 header written by numpy.save for this format.
    static const std::regex layout(
        R"(\{'descr': '<f4', 'fortran_order': False, 'shape': \(([1-9][0-9]{0,3}), 100\), \} *\n)");
    std::smatch match;
    if (!input || !std::regex_match(header, match, layout))
        throw std::invalid_argument("Expected C-order little-endian float32 shape [frames, 100]");
    const auto frames = std::stoul(match[1].str());
    if (frames < 4 || frames > 1024)
        throw std::invalid_argument("UnivNet supports 4 to 1024 mel frames");

    Spectrogram result{std::vector<float>(frames * 100), frames};
    input.read(reinterpret_cast<char*>(result.mel.data()), result.mel.size() * sizeof(float));
    if (!input || input.peek() != std::char_traits<char>::eof())
        throw std::invalid_argument("UnivNet NumPy data length differs from its shape");
    return result;
}

void write_wave(const std::filesystem::path& path,
                const std::array<std::filesystem::path, 2>& sources,
                const AudioGenerationResult& result) {
    const auto samples = result.samples();
    if (result.channels() != 1 || result.sample_rate() != 24000 || samples.size() < 4 * 256 ||
        samples.size() > 1024 * 256)
        throw std::runtime_error("Invalid UnivNet waveform metadata");
    write_atomic_wave(path, sources, [&](FILE* stream) {
        auto number = [&](std::uint32_t value, int bytes) {
            for (int i = 0; i < bytes; ++i)
                std::fputc(static_cast<int>((value >> (i * 8)) & 0xffU), stream);
        };
        const auto data_bytes = static_cast<std::uint32_t>(samples.size() * sizeof(float));
        std::fwrite("RIFF", 1, 4, stream);
        number(48 + data_bytes, 4);
        std::fwrite("WAVEfmt ", 1, 8, stream);
        number(16, 4);
        number(3, 2); // IEEE float
        number(1, 2);
        number(result.sample_rate(), 4);
        number(result.sample_rate() * sizeof(float), 4);
        number(sizeof(float), 2);
        number(32, 2);
        std::fwrite("fact", 1, 4, stream);
        number(4, 4);
        number(static_cast<std::uint32_t>(samples.size()), 4);
        std::fwrite("data", 1, 4, stream);
        number(data_bytes, 4);
        std::fwrite(samples.data(), 1, data_bytes, stream);
    });
}

nlohmann::json execute(std::string_view handler, const nlohmann::json& args,
                       const char* default_runtime_root) {
    if (handler != "vocode")
        throw std::invalid_argument("Unknown UnivNet command");
    const auto input_path = args.at("spectrogram").get<std::string>();
    const auto output_path = args.at("output").get<std::string>();
    const auto bundle = args.at("bundle").get<std::string>();
    if (std::filesystem::exists(output_path) &&
        (std::filesystem::equivalent(input_path, output_path) ||
         std::filesystem::equivalent(bundle, output_path)))
        throw std::invalid_argument("UnivNet output must be distinct from its inputs");
    const auto input = read_spectrogram(input_path);
    if (BundleReader(bundle).info().family != "univnet")
        throw std::invalid_argument("UnivNet command requires a univnet bundle");
    LoadOptions options;
    options.runtime_root = args.value("runtime_root", std::string(default_runtime_root));
    const auto task = Model::load(bundle, options).task<SpectrogramToAudio>();
    Config config;
    if (args.contains("seed"))
        config.add("seed", args.at("seed").get<std::int64_t>());
    const auto result =
        task.run({{{input.mel.data(), input.mel.size()}, input.frames, 100}}, config);
    write_wave(output_path, {input_path, bundle}, result);
    return {{"samples", result.samples().size()},
            {"sample_rate", result.sample_rate()},
            {"channels", result.channels()}};
}

} // namespace
} // namespace trtmc::univnet

extern "C" int trtmc_family_cli_v1(const char* handler, const char* values_json,
                                   const char* default_runtime_root, void* context,
                                   trtmc_cli_write_v1 output, trtmc_cli_write_v1 error) {
    try {
        const auto result = trtmc::univnet::execute(handler, nlohmann::json::parse(values_json),
                                                    default_runtime_root)
                                .dump() +
                            '\n';
        output(context, result.data(), result.size());
        return 0;
    } catch (const std::exception& exception) {
        const std::string message = "Error: " + std::string(exception.what()) + '\n';
        error(context, message.data(), message.size());
        return 1;
    }
}
