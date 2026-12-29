/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <trtmc/trtmc.hpp>
#include <vector>

namespace {

struct CliOptions {
    std::string bundle_path;
    std::string input_path;
    std::string output_path;
    std::string runtime_root;
};

bool parse_args(int argc, char** argv, CliOptions& opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg(argv[i]);
        auto next_value = [&](const char* flag) -> std::string {
            if (i + 1 >= argc)
                throw std::invalid_argument(std::string("missing value for ") + flag);
            return argv[++i];
        };
        if (arg == "--bundle")
            opts.bundle_path = next_value("--bundle");
        else if (arg == "--input")
            opts.input_path = next_value("--input");
        else if (arg == "--output")
            opts.output_path = next_value("--output");
        else if (arg == "--runtime-root")
            opts.runtime_root = next_value("--runtime-root");
        else if (arg == "-h" || arg == "--help") {
            std::cerr << "Usage: forecast_app --bundle PATH --input PATH [--output PATH] "
                         "[--runtime-root DIR]\n";
            return false;
        } else {
            throw std::invalid_argument("unknown argument: " + arg);
        }
    }
    if (opts.bundle_path.empty() || opts.input_path.empty())
        throw std::invalid_argument("--bundle and --input are required");
    return true;
}

std::vector<float> read_f32(const std::string& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input)
        throw std::runtime_error("failed to open input file: " + path);
    const std::streampos end_pos = input.tellg();
    if (end_pos < 0 || (static_cast<std::uint64_t>(end_pos) % sizeof(float)) != 0U)
        throw std::runtime_error("input file size must be a multiple of 4 bytes: " + path);
    std::vector<float> values(static_cast<std::size_t>(end_pos) / sizeof(float));
    input.seekg(0, std::ios::beg);
    if (!values.empty() && !input.read(reinterpret_cast<char*>(values.data()), end_pos))
        throw std::runtime_error("failed to read input file: " + path);
    return values;
}

std::string format_json(const trtmc_point_forecast_view_v1& view) {
    std::ostringstream out;
    out << std::setprecision(17) << "{\"shape\":[" << view.values.rows << "," << view.values.columns
        << "],\"values\":[";
    for (std::uint64_t i = 0; i < view.values.count; ++i)
        out << (i > 0 ? "," : "") << static_cast<double>(view.values.data[i]);
    out << "],\"horizon_steps\":[";
    for (std::uint64_t i = 0; i < view.axes.horizon_steps.size; ++i)
        out << (i > 0 ? "," : "") << view.axes.horizon_steps.data[i];
    out << "]}\n";
    return out.str();
}

} // namespace

int main(int argc, char** argv) {
    try {
        CliOptions opts{};
        if (!parse_args(argc, argv, opts))
            return 0;

        trtmc::LoadOptions load_options{};
        load_options.runtime_root = opts.runtime_root;
        auto model = trtmc::Model::load(opts.bundle_path, load_options);

        const auto values = read_f32(opts.input_path);
        auto task = model.task<trtmc::SeriesToPointForecast>();
        auto result = task.run({trtmc::SeriesHistory::from_flat({values.data(), values.size()})},
                               trtmc::Config{});
        const std::string payload = format_json(result.view());

        if (opts.output_path.empty()) {
            if (!(std::cout << payload << std::flush))
                throw std::runtime_error("failed to write forecast JSON to stdout");
        } else {
            std::ofstream out(opts.output_path, std::ios::binary | std::ios::trunc);
            if (!(out << payload) || !out.flush())
                throw std::runtime_error("failed to write output file: " + opts.output_path);
        }
        return 0;
    } catch (const trtmc::Error& error) {
        std::cerr << "trtmc_status=" << static_cast<int>(error.code())
                  << " message=" << error.what() << '\n';
        return 1;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 2;
    }
}
