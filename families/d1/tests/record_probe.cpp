/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
// Host-side d1 probe for parity tests, without TensorRT:
//   d1_record_probe plan RUNTIME_JSON TOKENIZER_JSON RECORD [CROP_PREFIX]
//     the decoder passes, image positions, usage, readout groups and option ids of a record file;
//     with CROP_PREFIX each crop's normalized patches go to CROP_PREFIX<k>.f32
//   d1_record_probe read RUNTIME_JSON RECORD
//     the CLI's reader: every image's (height, width) after the size check against runtime.json
//   d1_record_probe tokenize TOKENIZER_JSON TEXTS_JSON [LIMIT]
//     the ids of every string of a JSON array (optionally with a per-string token limit)
//   d1_record_probe render MAX_BYTES RECORD
//     the record's state rendered via python_json(..., MAX_BYTES)
//   d1_record_probe suffix RUNTIME_JSON TOKENIZER_JSON RECORD MAX_BYTES
//     the first question's suffix rendered via suffix_text(..., MAX_BYTES)
//   d1_record_probe positions TABLE_BF16 SIDE DIM GRID_HEIGHT GRID_WIDTH OUT
//     the position table resampled to a grid, written as BF16 bits
//   d1_record_probe resize pillow|torch RGB_FILE HEIGHT WIDTH OUT_HEIGHT OUT_WIDTH OUT
//     one uint8 resampler applied to raw RGB bytes
#include "families/d1/runtime/decision.h"
#include "families/d1/runtime/media_io.h"

#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <iterator>
#include <unistd.h>

namespace {
std::string slurp(const char* path) {
    std::ifstream source(path, std::ios::binary);
    if (!source)
        throw std::invalid_argument(std::string("cannot read ") + path);
    return {std::istreambuf_iterator<char>(source), std::istreambuf_iterator<char>()};
}

template <typename T>
void dump(const std::string& path, const std::vector<T>& values) {
    // Create exclusively without following symlinks so probe runs never overwrite existing files.
    const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0600);
    if (fd < 0)
        throw std::runtime_error("cannot create exclusive output file " + path);
    const auto* ptr = reinterpret_cast<const char*>(values.data());
    std::size_t remaining = values.size() * sizeof(T);
    while (remaining > 0) {
        const ssize_t written = ::write(fd, ptr, remaining);
        if (written < 0) {
            if (errno == EINTR)
                continue;
            ::close(fd);
            throw std::runtime_error("cannot write " + path);
        }
        ptr += written;
        remaining -= static_cast<std::size_t>(written);
    }
    if (::close(fd) != 0)
        throw std::runtime_error("cannot close " + path);
}

int plan(int argc, char** argv) {
    using namespace trtmc::d1;
    const auto runtime = parse_runtime(slurp(argv[2]), slurp(argv[3]));
    const auto request = read_request(argv[4]);
    const auto record = parse_record(request.document);
    const auto images = prepare_request_images(request.images, runtime);
    const auto passes = plan_passes(runtime, record, images);
    nlohmann::json out = {{"input_tokens", passes.input_tokens},
                          {"image_positions", passes.image_positions}};
    out["passes"] = nlohmann::json::array();
    for (const auto& pass : passes.passes)
        out["passes"].push_back({{"ids", pass.ids}, {"image_span", pass.image_span}});
    out["questions"] = nlohmann::json::array();
    for (const auto& question : record.questions)
        out["questions"].push_back({{"name", question.name},
                                    {"option_ids", option_ids(question)},
                                    {"readout", readout_groups(*runtime.tokenizer, question)}});
    out["crops"] = nlohmann::json::array();
    std::size_t index = 0;
    for (const auto& image : images)
        for (const auto& crop : image.crops) {
            out["crops"].push_back({crop.grid_height, crop.grid_width});
            if (argc > 5)
                dump(std::string(argv[5]) + std::to_string(index) + ".f32", crop.patches);
            ++index;
        }
    std::cout << out.dump() << '\n';
    return 0;
}

int read(char** argv) {
    using namespace trtmc::d1;
    const auto request = read_request(argv[3], request_limits(slurp(argv[2])));
    nlohmann::json sizes = nlohmann::json::array();
    for (const auto& image : request.images)
        sizes.push_back({image.height, image.width});
    std::cout << nlohmann::json({{"images", sizes}}).dump() << '\n';
    return 0;
}

int tokenize(int argc, char** argv) {
    const trtmc::d1::Tokenizer tokenizer(slurp(argv[2]));
    const auto texts = nlohmann::json::parse(slurp(argv[3]));
    nlohmann::json out = nlohmann::json::array();
    if (argc == 5) {
        const auto limit = static_cast<std::size_t>(std::stoull(argv[4]));
        for (const auto& text : texts)
            out.push_back(tokenizer.encode(text.get<std::string>(), limit));
    } else {
        for (const auto& text : texts)
            out.push_back(tokenizer.encode(text.get<std::string>()));
    }
    std::cout << out.dump() << '\n';
    return 0;
}

int render(char** argv) {
    using namespace trtmc::d1;
    const auto limit = static_cast<std::size_t>(std::stoull(argv[2]));
    const auto record = parse_record(slurp(argv[3]));
    std::cout << python_json(record.state, limit) << '\n';
    return 0;
}

int suffix(char** argv) {
    using namespace trtmc::d1;
    const auto runtime = parse_runtime(slurp(argv[2]), slurp(argv[3]));
    const auto record = parse_record(slurp(argv[4]));
    const auto limit = static_cast<std::size_t>(std::stoull(argv[5]));
    std::cout << suffix_text(*runtime.tokenizer, record.questions.at(0), limit) << '\n';
    return 0;
}

int positions(char** argv) {
    const auto bytes = slurp(argv[2]);
    std::vector<std::uint16_t> table(bytes.size() / 2);
    std::memcpy(table.data(), bytes.data(), table.size() * 2);
    dump(argv[7], trtmc::d1::resample_positions(table, std::stoi(argv[3]), std::stoi(argv[4]),
                                                std::stoi(argv[5]), std::stoi(argv[6])));
    return 0;
}

int resize(char** argv) {
    const auto bytes = slurp(argv[3]);
    const std::vector<std::uint8_t> rgb(bytes.begin(), bytes.end());
    const int height = std::stoi(argv[4]), width = std::stoi(argv[5]);
    const int out_height = std::stoi(argv[6]), out_width = std::stoi(argv[7]);
    const std::string kind = argv[2];
    if (kind != "pillow" && kind != "torch")
        throw std::invalid_argument("resize kind must be pillow or torch");
    dump(argv[8], kind == "pillow"
                      ? trtmc::d1::pillow_bicubic(rgb, height, width, out_height, out_width)
                      : trtmc::d1::torch_bicubic_aa(rgb, height, width, out_height, out_width));
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "";
        if (mode == "plan" && (argc == 5 || argc == 6))
            return plan(argc, argv);
        if (mode == "read" && argc == 4)
            return read(argv);
        if (mode == "tokenize" && (argc == 4 || argc == 5))
            return tokenize(argc, argv);
        if (mode == "render" && argc == 4)
            return render(argv);
        if (mode == "suffix" && argc == 6)
            return suffix(argv);
        if (mode == "positions" && argc == 8)
            return positions(argv);
        if (mode == "resize" && argc == 9)
            return resize(argv);
        throw std::invalid_argument(
            "usage: d1_record_probe plan|read|tokenize|render|suffix|positions|resize ...");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
