/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "atomic_output.h"
#include "cli/cli.h"
#include "cli/io.h"
#include "task_runtime.h"

#include <csignal>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <sys/resource.h>

namespace {
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
trtmc::cli::Command parse(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& arg : args)
        argv.push_back(arg.data());
    return trtmc::cli::parse_args(static_cast<int>(argv.size()), argv.data());
}
class Codec final : public trtmc::IAudioCodec {
  public:
    std::vector<float> captured;
    trtmc::AudioCodecTokens encoded;
    int decodes{0};
    trtmc::AudioCodecTokens encode(const trtmc::AudioCodecRequest& request) override {
        check(request.sample_rate == 8000 && request.channels == 2 && request.num_codebooks == 2,
              "codec input format or codebook selection was changed");
        captured.assign(request.samples.begin(), request.samples.end());
        encoded = {{3, 7, 11, 13}, 2, 2, 3, 8000, 2, "test-checkpoint/profile"};
        return encoded;
    }
    trtmc::AudioResult decode(const trtmc::AudioCodecTokens& tokens) override {
        ++decodes;
        check(tokens.codes == encoded.codes && tokens.codebooks == 2 && tokens.frames == 2 &&
                  tokens.audio_frames == 3 && tokens.sample_rate == 8000 && tokens.channels == 2 &&
                  tokens.codec_id == "test-checkpoint/profile",
              "codec metadata or integer tokens were changed");
        return {captured, static_cast<std::int32_t>(captured.size()), 8000, 2};
    }
};

std::string contents(const std::filesystem::path& path) {
    std::ifstream input(path);
    return {std::istreambuf_iterator<char>(input), std::istreambuf_iterator<char>()};
}

void check_atomic_output(const std::filesystem::path& root) {
    namespace fs = std::filesystem;
    const auto output = root / "atomic.json", victim = root / "victim.json";
    {
        std::ofstream file(output);
        file << "previous";
    }
    {
        std::ofstream file(victim);
        file << "untouched";
    }
    const auto detached = root / "detached-staging";
    fs::path replacement;
    trtmc::app::write_atomic_output(output.string(), "codec output", [&](std::ostream& stream) {
        for (const auto& entry : fs::directory_iterator(root)) {
            if (entry.path().filename().string().find("atomic.json.tmp.") == 0) {
                replacement = entry.path();
                fs::rename(replacement, detached);
                fs::create_directory(replacement);
                fs::create_symlink(fs::absolute(victim), replacement / "output");
                break;
            }
        }
        check(!replacement.empty(), "missing private codec staging directory");
        stream << "replacement";
    });
    check(contents(victim) == "untouched" && contents(output) == "replacement" &&
              !fs::is_symlink(output),
          "staging replacement redirected a write or published an attacker's file");
    fs::remove(replacement / "output");
    fs::remove(replacement);
    fs::remove(detached);

    // Force a real write failure on the retained descriptor, after some bytes
    // have been written. The previously committed file must remain intact.
    struct rlimit previous{};
    check(getrlimit(RLIMIT_FSIZE, &previous) == 0, "cannot read file size limit");
    struct rlimit limited = previous;
    limited.rlim_cur = 4;
    const auto handler = std::signal(SIGXFSZ, SIG_IGN);
    check(setrlimit(RLIMIT_FSIZE, &limited) == 0, "cannot set file size limit");
    bool rejected = false;
    try {
        trtmc::app::write_atomic_output(output.string(), "codec output", [](std::ostream& stream) {
            stream << "cannot finish writing this payload";
        });
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    const int restored = setrlimit(RLIMIT_FSIZE, &previous);
    std::signal(SIGXFSZ, handler);
    check(restored == 0, "cannot restore file size limit");
    check(rejected && contents(output) == "replacement", "failed write replaced the old output");
    for (const auto& entry : fs::directory_iterator(root))
        check(entry.path().filename().string().find("atomic.json.tmp.") != 0,
              "failed codec write leaked its staging directory");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("usage: test_audio_codec_cli TEMP_DIR");
        const std::filesystem::path root(argv[1]);
        std::filesystem::create_directories(root);
        check_atomic_output(root);
        const auto wav = root / "input.wav", json_path = root / "codes.json",
                   output = root / "output.wav";
        const std::vector<float> samples{0.25F, -0.125F, 0.5F, -0.25F, 0.75F, -0.5F};
        trtmc::cli::io::write_wav({samples, 6, 8000, 2}, wav.string());
        Codec codec;
        check(trtmc::app::uses_existing_task_runtime(codec.task()),
              "codec Task is not selected by the native loader");
        std::ostringstream stream;
        auto encode = parse({"trtmc", "encode-audio", "fixture.bundle", "--input", wav.string(),
                             "--output", json_path.string(), "--num-codebooks", "2"});
        check(encode.kind == trtmc::cli::CommandKind::kEncodeAudio,
              "encode command parsed incorrectly");
        check(trtmc::cli::dispatch(encode, codec, stream) == 0 && codec.captured == samples,
              "encode did not preserve interleaved PCM");
        if (std::filesystem::exists("/dev/full")) {
            auto full = encode;
            full.options.at("--output") = "/dev/full";
            std::ostringstream response;
            bool write_failed = false;
            try {
                (void)trtmc::cli::dispatch(full, codec, response);
            } catch (const std::runtime_error& error) {
                write_failed =
                    std::string_view(error.what()).find("unable to write codec output:") == 0;
            }
            check(write_failed && response.str().empty(), "codec accepted a failed buffered write");
        }
        auto decode = parse({"trtmc", "decode-audio", "fixture.bundle", "--input",
                             json_path.string(), "--output", output.string()});
        check(trtmc::cli::dispatch(decode, codec, stream) == 0, "decode command failed");
        const auto audio = trtmc::cli::io::read_wav_interleaved(output.string());
        check(audio.samples == samples && audio.sample_rate == 8000 && audio.channels == 2,
              "decode did not preserve PCM geometry or values");
        std::ifstream file(json_path);
        const auto valid = nlohmann::json::parse(file);
        for (int mode = 0; mode < 3; ++mode) {
            auto invalid = valid;
            if (mode == 0)
                invalid["codes"][0] = std::uint64_t{4294967299ULL};
            if (mode == 1)
                invalid["frames"] = std::numeric_limits<std::uint64_t>::max();
            if (mode == 2)
                invalid["channels"] = 1.5;
            {
                std::ofstream bad(json_path);
                bad << invalid.dump();
            }
            bool rejected = false;
            try {
                (void)trtmc::cli::dispatch(decode, codec, stream);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            check(rejected && codec.decodes == 1, "invalid codec integers reached the family");
        }
        std::cout << "Audio codec PCM, integer payload, identity and metadata round trips passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
