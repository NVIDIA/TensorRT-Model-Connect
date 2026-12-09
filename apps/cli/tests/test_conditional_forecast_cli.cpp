/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "cli/cli.h"

#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <stdexcept>
namespace {
using nlohmann::json;
void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
struct Result {
    int code;
    std::string out, error;
};
Result run(std::vector<std::string> args) {
    std::vector<char*> argv;
    for (auto& a : args)
        argv.push_back(a.data());
    std::ostringstream out, error;
    const auto code = trtmc::cli::run(argv.size(), argv.data(), out, error);
    return {code, out.str(), error.str()};
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    try {
        const std::filesystem::path root(argv[1]);
        const auto bundle = root / "conditional-forecast.bundle",
                   input = root / "conditional-forecast.json";
        const auto header = json{
            {"format", 1},
            {"family", "conditional_forecast_fixture"},
            {"task", "conditional_time_series_forecast"},
            {"backend", "fake"},
            {"sections",
             json::object()}}.dump();
        {
            std::ofstream file(bundle, std::ios::binary);
            file.write("BUNDLE\x01\x00", 8);
            for (unsigned shift = 0; shift < 64; shift += 8)
                file.put(static_cast<char>((std::uint64_t(header.size()) >> shift) & 255U));
            file.write(header.data(), header.size());
        }
        const json request{{"past_values", {1, 2, 3}},
                           {"observed_mask", {1, 0, 1}},
                           {"past_time_features", {{1, 10}, {2, 20}, {3, 30}}},
                           {"future_time_features", {{4, 40}, {5, 50}}},
                           {"static_categorical_features", {7, -2}},
                           {"static_real_features", {.5}}};
        auto invoke = [&](const json& value) {
            {
                std::ofstream file(input);
                file << value.dump();
            }
            return run({"trtmc", "forecast-conditioned", bundle.string(), "--runtime-root",
                        root.string(), "--input", input.string()});
        };
        const auto good = invoke(request);
        check(good.code == 0, good.error.c_str());
        const auto result = json::parse(good.out);
        check(result.at("values") == json::array({3, 2,  2, 2,  1, 2,  3, 1,  0,  1, 1, 10,
                                                  2, 20, 3, 30, 4, 40, 5, 50, .5, 7, -2}),
              "conditioned forecast values or dimensions changed");
        check(result.at("shape") == json::array({23}), "conditioned forecast shape changed");
        for (int mode = 0; mode < 9; ++mode) {
            auto bad = request;
            if (mode == 0)
                bad.erase("future_time_features");
            if (mode == 1)
                bad["past_time_features"] = json::array({{1, 2}, {3}});
            if (mode == 2)
                bad["past_time_features"] = json::array({{1, 2}});
            if (mode == 3)
                bad["future_time_features"] = json::array({{1}});
            if (mode == 4)
                bad["observed_mask"] = json::array({1});
            if (mode == 5)
                bad["static_categorical_features"] = json::array({.5});
            if (mode == 6)
                bad["past_values"] = json::array();
            if (mode == 7)
                bad["typo"] = true;
            if (mode == 8)
                bad["static_categorical_features"] = json{{"x", 1}};
            const auto invalid = invoke(bad);
            check(invalid.code != 0 && invalid.out.empty(), "invalid forecast input accepted");
        }
        for (const auto* entry : {"/past_values/0", "/observed_mask/0", "/static_real_features/0",
                                  "/past_time_features/0/0", "/future_time_features/0/0"}) {
            auto bad = request;
            bad[json::json_pointer(entry)] = true;
            const auto invalid = invoke(bad);
            check(invalid.code != 0 && invalid.out.empty(), "boolean accepted as a forecast value");
        }
        auto minimal = request;
        minimal.erase("observed_mask");
        minimal.erase("static_real_features");
        minimal.erase("static_categorical_features");
        check(invoke(minimal).code == 0, "optional static features or mask rejected");
        std::filesystem::remove(bundle);
        std::filesystem::remove(input);
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
