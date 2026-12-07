/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/runtime/family_loader.h"

#include <fstream>
#include <iostream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
namespace {
nlohmann::json json(const trtmc::MultiVectorEmbeddingResult& r) {
    return {{"data", r.data}, {"num_vectors", r.num_vectors}, {"dim", r.dim}};
}
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 4)
            throw std::invalid_argument("usage: colqwen2_e2e BUNDLE RUNTIME INPUTS");
        auto model = trtmc::load_task(argv[1], argv[2]);
        auto* t = dynamic_cast<trtmc::IMultiVectorRetrieval*>(model.get());
        if (!t)
            throw std::runtime_error("colqwen2 missing retrieval Task");
        std::ifstream f(argv[3]);
        const auto inputs = nlohmann::json::parse(f);
        auto results = nlohmann::json::array();
        std::vector<float> first_image;
        for (const auto& item : inputs) {
            if (item.contains("query"))
                results.push_back(json(t->embed_query(item.at("query"))));
            else {
                std::vector<float> pixels(224 * 224 * 3);
                std::ifstream input(item.at("file").get<std::string>(), std::ios::binary);
                input.read(reinterpret_cast<char*>(pixels.data()), pixels.size() * sizeof(float));
                if (!input)
                    throw std::runtime_error("cannot read RGB fixture");
                if (first_image.empty())
                    first_image = pixels;
                results.push_back(
                    json(t->embed_document({pixels.data(), pixels.size()}, 224, 224)));
            }
        }
        const auto query = inputs.at(0).at("query").get<std::string>();
        for (int mode = 0; mode < 9; ++mode) {
            auto p = first_image;
            bool rejected = false;
            if (mode == 5)
                p[0] = std::numeric_limits<float>::quiet_NaN();
            if (mode == 6)
                p[0] = std::numeric_limits<float>::infinity();
            if (mode == 7)
                p[0] = -0.01F;
            if (mode == 8)
                p[0] = 1.01F;
            try {
                if (mode == 0)
                    t->embed_query("");
                else if (mode == 1)
                    t->embed_query(std::string(20000, 'x'));
                else if (mode == 2)
                    t->embed_query("<|image_pad|>");
                else
                    t->embed_document({p.data(), mode == 3 ? p.size() - 1 : p.size()},
                                      mode == 4 ? 223 : 224, 224);
            } catch (const std::exception&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("colqwen2 accepted invalid input");
            if (json(t->embed_query(query)) != results.at(0))
                throw std::runtime_error("colqwen2 state leaked after rejection");
        }
        std::cout << results.dump() << '\n';
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
