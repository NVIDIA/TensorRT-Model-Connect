/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cli/cli.h"

#include <filesystem>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
class Fake final : public trtmc::IMultiVectorRetrieval {
  public:
    int bad{0};
    trtmc::MultiVectorEmbeddingResult result() {
        trtmc::MultiVectorEmbeddingResult r{{1, 2, 3, 4}, 2, 2};
        if (bad == 1)
            r.dim = 3;
        if (bad == 2)
            r.data[0] = std::numeric_limits<float>::infinity();
        return r;
    }
    trtmc::MultiVectorEmbeddingResult embed_query(const std::string& q) override {
        if (q != "find this")
            throw std::runtime_error("query changed");
        return result();
    }
    trtmc::MultiVectorEmbeddingResult embed_document(trtmc::Span<const float> p, int h,
                                                     int w) override {
        if (h != 1 || w != 2 || p.size() != 6 || p[0] != 1 || p[1] != 0 || p[5] != 1)
            throw std::runtime_error("image changed");
        return result();
    }
};
int main() {
    try {
        Fake task;
        trtmc::cli::Command c;
        c.kind = trtmc::cli::CommandKind::kRetrieveEmbeddings;
        c.name = "retrieve-embeddings";
        c.options["--query"] = "find this";
        std::ostringstream out;
        trtmc::cli::dispatch(c, task, out);
        const auto j = nlohmann::json::parse(out.str());
        if (j.at("num_vectors") != 2 || j.at("dim") != 2 ||
            j.at("data") != nlohmann::json({1, 2, 3, 4}))
            throw std::runtime_error("result shape changed");
        for (int bad = 1; bad <= 2; ++bad) {
            task.bad = bad;
            bool rejected = false;
            try {
                std::ostringstream o;
                trtmc::cli::dispatch(c, task, o);
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            if (!rejected)
                throw std::runtime_error("bad result accepted");
        }
        task.bad = 0;
        const auto p = std::filesystem::temp_directory_path() / "trtmc-retrieval-cli.ppm";
        {
            std::ofstream f(p, std::ios::binary);
            f << "P6\n2 1\n255\n";
            const unsigned char bytes[] = {255, 0, 0, 0, 0, 255};
            f.write(reinterpret_cast<const char*>(bytes), 6);
        }
        c.options["--image"] = p.string();
        bool rejected = false;
        try {
            std::ostringstream o;
            trtmc::cli::dispatch(c, task, o);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("ambiguous input accepted");
        c.options.erase("--query");
        std::ostringstream image;
        trtmc::cli::dispatch(c, task, image);
        std::filesystem::remove(p);
        c.options.clear();
        rejected = false;
        try {
            std::ostringstream o;
            trtmc::cli::dispatch(c, task, o);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("missing input accepted");
        return 0;
    } catch (...) {
        return 1;
    }
}
