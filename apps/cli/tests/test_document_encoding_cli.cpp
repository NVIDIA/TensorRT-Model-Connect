/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cli/cli.h"
#include "task_runtime.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
#include <type_traits>
static_assert(std::is_abstract_v<trtmc::IDocumentEncoding>);
namespace {
void check(bool x, const char* message) {
    if (!x)
        throw std::runtime_error(message);
}
class Document final : public trtmc::IDocumentEncoding {
  public:
    int calls{0};
    trtmc::DocumentEncodingResult encode(const trtmc::DocumentEncodingRequest& r) override {
        ++calls;
        check(r.token_ids == std::vector<std::int32_t>{7, 11} &&
                  r.attention_mask == std::vector<std::int32_t>{1, 0} &&
                  r.token_type_ids == std::vector<std::int32_t>{0, 1},
              "token metadata changed");
        check(r.boxes == std::vector<std::array<float, 4>>{{0, 0, 0.5F, 1}, {0.5F, 0, 1, 1}},
              "page rectangles changed");
        return {{1, 2, 3, 4}, {5, 6}, 2, 2};
    }
};
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 2)
            throw std::invalid_argument("usage: test_document_encoding_cli TEMP_DIR");
        const std::filesystem::path root(argv[1]);
        std::filesystem::create_directories(root);
        const auto path = root / "input.json";
        nlohmann::json input = {{"token_ids", {7, 11}},
                                {"attention_mask", {1, 0}},
                                {"token_type_ids", {0, 1}},
                                {"boxes", {{0, 0, 0.5, 1}, {0.5, 0, 1, 1}}}};
        {
            std::ofstream file(path);
            file << input.dump();
        }
        std::vector<std::string> args = {"trtmc", "encode-document", "fixture.bundle", "--input",
                                         path.string()};
        std::vector<char*> pointers;
        for (auto& a : args)
            pointers.push_back(a.data());
        const auto command =
            trtmc::cli::parse_args(static_cast<int>(pointers.size()), pointers.data());
        check(command.kind == trtmc::cli::CommandKind::kEncodeDocument, "document command missing");
        Document task;
        check(trtmc::app::uses_existing_task_runtime(task.task()),
              "document Task loader selection missing");
        std::ostringstream output;
        check(trtmc::cli::dispatch(command, task, output) == 0, "document dispatch failed");
        const auto result = nlohmann::json::parse(output.str());
        check(result.at("tokens") == 2 && result.at("dim") == 2 &&
                  result.at("token_features") == std::vector<float>{1, 2, 3, 4},
              "feature dimensions changed");
        for (int mode = 0; mode < 5; ++mode) {
            auto invalid = input;
            if (mode == 0)
                invalid["token_ids"][0] = 4294967303ULL;
            if (mode == 1)
                invalid["attention_mask"][0] = 1.5;
            if (mode == 2)
                invalid["token_type_ids"][0] = -2147483649LL;
            if (mode == 3)
                invalid["boxes"][0] = {0, 0, 0.5, 1, 0.5, 0, 0, 1};
            if (mode == 4)
                invalid["boxes"][0][0] = false;
            {
                std::ofstream file(path);
                file << invalid.dump();
            }
            bool rejected = false;
            try {
                std::ostringstream ignored;
                (void)trtmc::cli::dispatch(command, task, ignored);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            check(rejected && task.calls == 1, "invalid metadata reached document family");
        }
        std::cout << "Document token metadata, boxes, feature geometry and strict integer parsing "
                     "passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
