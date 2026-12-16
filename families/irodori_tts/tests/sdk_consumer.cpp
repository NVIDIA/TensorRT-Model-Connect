/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <trtmc/audio.hpp>
#include <unistd.h>
#include <utility>
#include <vector>

namespace {

bool is_within_directory(const std::filesystem::path& path, const std::filesystem::path& root) {
    auto root_it = root.begin();
    auto path_it = path.begin();
    for (; root_it != root.end(); ++root_it, ++path_it) {
        if (path_it == path.end() || *path_it != *root_it)
            return false;
    }
    return true;
}

std::pair<std::filesystem::path, std::string>
resolve_safe_pcm_output(const std::filesystem::path& prompt_path,
                        const std::filesystem::path& raw_out) {
    namespace fs = std::filesystem;
    const fs::path work_dir = fs::canonical(prompt_path).parent_path();
    const fs::path tmp_root = fs::canonical(fs::temp_directory_path());
    const fs::path cwd_root = fs::canonical(fs::current_path());
    if (!is_within_directory(work_dir, tmp_root) && !is_within_directory(work_dir, cwd_root)) {
        throw std::runtime_error("Refusing to write PCM output outside temp or working directory");
    }
    const std::string name = raw_out.filename().string();
    if (raw_out.extension() != ".f32" || name.empty() || name == "." || name == ".." ||
        name.find('/') != std::string::npos || name.find('\\') != std::string::npos) {
        throw std::runtime_error("PCM output path must be a regular .f32 filename");
    }
    if (fs::is_symlink(raw_out)) {
        throw std::runtime_error("Refusing to overwrite symlink PCM output path");
    }
    const fs::path out_parent =
        raw_out.has_parent_path() ? fs::canonical(raw_out.parent_path()) : cwd_root;
    if (out_parent != work_dir) {
        throw std::runtime_error("PCM output path escapes prompt test work directory");
    }
    return {work_dir, name};
}

void write_pcm_exclusive(const std::filesystem::path& work_dir, const std::string& filename,
                         const char* data, std::size_t byte_count) {
    const int dir_fd = ::open(work_dir.c_str(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW);
    if (dir_fd < 0)
        throw std::runtime_error("Could not open prompt test work directory");
    const int fd =
        ::openat(dir_fd, filename.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0600);
    ::close(dir_fd);
    if (fd < 0)
        throw std::runtime_error("Could not exclusively create Irodori-TTS PCM output file");
    std::size_t written = 0;
    while (written < byte_count) {
        const ssize_t n = ::write(fd, data + written, byte_count - written);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            ::close(fd);
            throw std::runtime_error("Could not write Irodori-TTS PCM");
        }
        written += static_cast<std::size_t>(n);
    }
    if (::close(fd) != 0)
        throw std::runtime_error("Could not close Irodori-TTS PCM output file");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 5 || argc > 9) {
        std::cerr << "Usage: test_irodori_tts_sdk_cpp <bundle> <runtime> <prompt.txt> <pcm.f32> "
                     "[num_steps] [seconds] [voice_caption] [style_caption]\n";
        return 2;
    }
    try {
        const std::filesystem::path prompt_path(argv[3]);
        const auto [work_dir, out_name] =
            resolve_safe_pcm_output(prompt_path, std::filesystem::path(argv[4]));

        std::ifstream input(prompt_path, std::ios::binary);
        if (!input)
            throw std::runtime_error("Could not open the synthesis prompt");
        const std::string text{std::istreambuf_iterator<char>(input), {}};
        const std::int64_t num_steps = (argc >= 6) ? std::stoll(argv[5]) : 40;
        const double seconds = (argc >= 7) ? std::stod(argv[6]) : 0.0;
        const std::string voice_caption = (argc >= 8) ? std::string(argv[7]) : std::string{};
        const std::string style_caption = (argc >= 9) ? std::string(argv[8]) : std::string{};

        trtmc::LoadOptions options;
        options.runtime_root = argv[2];
        const auto model = trtmc::Model::load(argv[1], options);
        const auto task = model.task<trtmc::TextToSpeech>();

        const trtmc::Config cfg{
            {"seed", std::int64_t{42}},
            {"num_steps", num_steps},
            {"seconds", seconds},
            {"voice_caption", voice_caption},
            {"style_caption", style_caption},
        };
        const auto rendered = task.run({text, {}}, cfg);
        const auto audio = rendered.samples();
        if (rendered.channels() != 1 || rendered.sample_rate() != 48000 || audio.empty() ||
            !std::all_of(audio.begin(), audio.end(),
                         [](float sample) { return std::isfinite(sample); })) {
            throw std::runtime_error("Unexpected Irodori-TTS audio format or samples");
        }

        const std::vector<float> original(audio.begin(), audio.end());
        const auto repeat = task.run({text, {}}, cfg);
        const auto repeated = repeat.samples();
        if (!std::equal(original.begin(), original.end(), repeated.begin(), repeated.end()) ||
            !std::equal(original.begin(), original.end(), audio.begin(), audio.end())) {
            throw std::runtime_error("Deterministic Irodori-TTS synthesis changed across calls");
        }

        write_pcm_exclusive(work_dir, out_name, reinterpret_cast<const char*>(audio.data()),
                            audio.size() * sizeof(float));
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return 0;
}
