/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <memory>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>

extern "C" int check_flux_c(const char*, const char*, trtmc_batch_text_to_image_item_v1*, size_t,
                            int, uint32_t, uint32_t, FILE*);
extern "C" int write_flux_pixels(FILE*, const trtmc_image_result_view_v1*, uint32_t, uint32_t);
namespace {
std::vector<float> read_latents(const std::string& path) {
    if (path.empty())
        return {};
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    const auto bytes = file.tellg();
    if (bytes <= 0 || bytes % sizeof(float))
        throw std::runtime_error("invalid FLUX latent fixture");
    std::vector<float> values(static_cast<std::size_t>(bytes) / sizeof(float));
    file.seekg(0);
    if (!file.read(reinterpret_cast<char*>(values.data()), bytes))
        throw std::runtime_error("short FLUX latent fixture");
    return values;
}

void check_cpp(const char* bundle, const char* root, bool batch, bool batch_available,
               const std::vector<trtmc::BatchTextToImageItem>& items, uint32_t height,
               uint32_t width, FILE* out) {
    trtmc::LoadOptions load;
    load.runtime_root = root;
    const auto open = [&] {
        auto model = trtmc::Model::load(bundle, load);
        if (!model.supports<trtmc::TextToImage>() ||
            model.supports<trtmc::BatchTextToImage>() != batch_available)
            throw std::runtime_error("unexpected FLUX Task inventory");
        return model;
    };
    const auto write = [&](auto pixels, auto h, auto w, auto c) {
        const trtmc_image_result_view_v1 view{pixels.data(), pixels.size(), h, w, c};
        if (!write_flux_pixels(out, &view, height, width))
            throw std::runtime_error("invalid FLUX image result");
    };
    if (batch) {
        auto model = open();
        auto batched = model.task<trtmc::BatchTextToImage>();
        auto result = batched.run(items);
        if (result.size() != items.size())
            throw std::runtime_error("FLUX batch result count mismatch");
        for (std::size_t i = 0; i < items.size(); ++i) {
            const auto image = result.at(i);
            write(image.pixels, image.height, image.width, image.channels);
        }
        const auto& first = items.front();
        auto single = model.task<trtmc::TextToImage>().run(first.input, first.config);
        auto one = batched.run({first});
        const auto image = one.at(0);
        const auto pixels = single.pixels();
        if (one.size() != 1 || single.height() != image.height || single.width() != image.width ||
            single.channels() != image.channels || pixels.size() != image.pixels.size() ||
            !std::equal(pixels.begin(), pixels.end(), image.pixels.begin()))
            throw std::runtime_error("FLUX scalar and singleton batch disagree on the batch plan");
    } else {
        const auto& item = items.at(0);
        auto result = open().task<trtmc::TextToImage>().run(item.input, item.config);
        write(result.pixels(), result.height(), result.width(), result.channels());
    }
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 6)
            throw std::invalid_argument("usage: test_flux_sdk c|cpp BUNDLE RUNTIME FIXTURE OUTPUT");
        std::ifstream file(argv[4]);
        const auto fixture = nlohmann::json::parse(file);
        const uint32_t height = fixture.at("height"), width = fixture.at("width");
        const auto latents = read_latents(fixture.value("latents", std::string{}));
        const bool batch = fixture.at("batch").get<bool>();
        std::vector<trtmc::BatchTextToImageItem> items;
        for (const auto& item : fixture.at("items")) {
            trtmc::Config config{{"seed", item.at("seed").get<int64_t>()},
                                 {"num_steps", fixture.at("steps").get<int64_t>()},
                                 {"height", int64_t{height}},
                                 {"width", int64_t{width}}};
            for (const auto* key : {"guidance_scale", "cfg_scale"})
                if (fixture.contains(key))
                    config.add(key, fixture.at(key).get<double>());
            if (fixture.contains("negative_prompt"))
                config.add("negative_prompt", fixture.at("negative_prompt").get<std::string>());
            items.push_back(
                {{item.at("prompt").get<std::string>(), {latents.data(), latents.size()}},
                 std::move(config)});
        }
        if (items.empty() || (!batch && items.size() != 1))
            throw std::invalid_argument("invalid FLUX fixture item count");
        const auto* rank_variable = std::getenv("OMPI_COMM_WORLD_RANK");
        const int rank = rank_variable ? std::stoi(rank_variable) : 0;
        const auto close_output = [](FILE* file) { std::fclose(file); };
        std::unique_ptr<FILE, decltype(close_output)> output(
            rank ? nullptr : std::fopen(argv[5], "wb"), close_output);
        if (!rank && !output)
            throw std::runtime_error("cannot open FLUX result file");
        const std::string language(argv[1]);
        if (language == "c") {
            std::vector<trtmc::Config::CEntries> configs;
            std::vector<trtmc_batch_text_to_image_item_v1> wire;
            configs.reserve(items.size());
            for (const auto& item : items) {
                configs.push_back(item.config.c_entries());
                wire.push_back({{{item.input.prompt.data(), item.input.prompt.size()},
                                 {latents.data(), latents.size()}},
                                configs.back().view()});
            }
            if (!check_flux_c(argv[2], argv[3], wire.data(), wire.size(), batch, height, width,
                              output.get()))
                throw std::runtime_error("C11 FLUX Task invocation failed");
        } else if (language == "cpp") {
            check_cpp(argv[2], argv[3], batch, fixture.value("batch_available", batch), items,
                      height, width, output.get());
        } else {
            throw std::invalid_argument("unknown FLUX SDK language");
        }
        if (output && std::fclose(output.release()) != 0)
            throw std::runtime_error("cannot finish the FLUX result file");
        std::cout << nlohmann::json{{"flux_sdk", language},
                                    {"rank", rank},
                                    {"worker", rank != 0},
                                    {"items", items.size()}}
                         .dump()
                  << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
