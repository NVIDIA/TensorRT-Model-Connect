/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/cli.h"

#include "trtmc/bundle.h"
#include "trtmc/language.hpp"

#include <cstdio>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string_view>

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#define STBI_MAX_DIMENSIONS 8192
#define STBI_ONLY_JPEG
#define STBI_ONLY_PNG
#include "stb_image.h"

namespace {
using Json = nlohmann::json;
using Pixels = std::unique_ptr<stbi_uc, decltype(&stbi_image_free)>;

Json execute(std::string_view handler, const Json& values, const char* runtime_root) {
    if (handler != "video_to_text")
        throw std::invalid_argument("Unknown ERNIE VL CLI handler");
    const auto bundle = values.at("bundle").get<std::string>();
    if (trtmc::BundleReader(bundle).info().family != "ernie4_5_vl_moe")
        throw std::invalid_argument("ERNIE VL CLI requires an ernie4_5_vl_moe bundle");

    const auto paths = values.at("frames").get<std::vector<std::string>>();
    if (paths.empty() || paths.size() > 32)
        throw std::invalid_argument("Supply between one and 32 video frames");
    std::vector<Pixels> buffers;
    std::vector<trtmc::ImageInput> frames;
    const auto close_file = [](std::FILE* file) { std::fclose(file); };
    for (const auto& path : paths) {
        std::unique_ptr<std::FILE, decltype(close_file)> file(std::fopen(path.c_str(), "rb"),
                                                              close_file);
        int width = 0, height = 0, channels = 0;
        if (!file || !stbi_info_from_file(file.get(), &width, &height, &channels) || width <= 0 ||
            height <= 0 || width > 8192 || height > 8192 ||
            static_cast<int64_t>(width) * height > 32 * 1024 * 1024)
            throw std::invalid_argument("Invalid PNG or JPEG frame: " + path);
        int loaded_width = 0, loaded_height = 0;
        Pixels pixels(
            stbi_load_from_file(file.get(), &loaded_width, &loaded_height, &channels, STBI_rgb),
            &stbi_image_free);
        if (!pixels)
            throw std::invalid_argument("Could not decode video frame: " + path);
        if (loaded_width != width || loaded_height != height)
            throw std::invalid_argument("Video frame dimensions changed during decoding: " + path);
        const auto size = static_cast<size_t>(width) * height * 3;
        frames.emplace_back(trtmc::Span<const uint8_t>{pixels.get(), size},
                            static_cast<uint32_t>(height), static_cast<uint32_t>(width));
        buffers.push_back(std::move(pixels));
    }
    trtmc::LoadOptions load;
    const auto root = values.find("runtime_root");
    if (root != values.end() && !root->is_null())
        load.runtime_root = root->get<std::string>();
    else if (runtime_root)
        load.runtime_root = runtime_root;
    else
        throw std::invalid_argument("ERNIE VL CLI requires a runtime root");
    const auto model = trtmc::Model::load(bundle, load);
    const auto prompt = values.at("prompt").get<std::string>();
    trtmc::Config config;
    config.add("max_new_tokens", values.at("max_new_tokens").get<int64_t>());
    config.add("thinking_mode", values.at("thinking").get<bool>());
    const auto result = model.task<trtmc::VideoTextToText>().run(
        trtmc::VideoTextToTextRequest::from_parts(
            {trtmc::VideoInput{std::move(frames)}, trtmc::TextPart{prompt}}),
        config);
    return {
        {"text", std::string(result.text())},
        {"token_ids", std::vector<int32_t>(result.token_ids().begin(), result.token_ids().end())}};
}
} // namespace

extern "C" int trtmc_family_cli_v1(const char* handler, const char* values_json,
                                   const char* default_runtime_root, void* context,
                                   trtmc_cli_write_v1 output, trtmc_cli_write_v1 error) {
    try {
        const auto result =
            execute(handler, Json::parse(values_json), default_runtime_root).dump() + '\n';
        output(context, result.data(), result.size());
        return 0;
    } catch (const std::exception& exception) {
        const std::string message = "Error: " + std::string(exception.what()) + '\n';
        error(context, message.data(), message.size());
        return 1;
    }
}
