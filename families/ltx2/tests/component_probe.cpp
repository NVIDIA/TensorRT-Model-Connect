/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Diagnostic only: execute one existing bundle section with externally
// recorded host inputs through IBackend/ITrtModule. No model math or CUDA
// allocation/copy/kernel calls are implemented by this probe.

#include "trtmc/bundle.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

struct LibraryCloser {
    void operator()(void* handle) const noexcept {
        if (handle)
            dlclose(handle);
    }
};

struct Input {
    std::vector<char> bytes;
    std::vector<std::int64_t> shape;
    trtmc::DType dtype;
};

std::size_t count(const std::vector<std::int64_t>& shape) {
    if (shape.empty())
        throw std::invalid_argument("probe requires a ranked tensor");
    std::size_t result = 1;
    for (const auto dimension : shape) {
        if (dimension <= 0 || static_cast<std::uint64_t>(dimension) >
                                  std::numeric_limits<std::size_t>::max() / result)
            throw std::invalid_argument("probe tensor shape is invalid or overflows size_t");
        result *= static_cast<std::size_t>(dimension);
    }
    if (result > static_cast<std::size_t>(std::numeric_limits<std::streamsize>::max()) / 4)
        throw std::invalid_argument("probe tensor exceeds the raw file size limit");
    return result;
}

trtmc::DType dtype(const std::string& value) {
    if (value == "float32")
        return trtmc::DType::kFloat32;
    if (value == "int32")
        return trtmc::DType::kInt32;
    throw std::invalid_argument("probe host boundaries support float32/int32 only");
}

std::string dtype(trtmc::DType value) {
    if (value == trtmc::DType::kFloat32)
        return "float32";
    if (value == trtmc::DType::kInt32)
        return "int32";
    throw std::invalid_argument("probe output must be float32 or int32");
}

Input read_input(const nlohmann::json& entry, const std::filesystem::path& specification) {
    Input input;
    input.shape = entry.at("shape").get<std::vector<std::int64_t>>();
    input.dtype = dtype(entry.at("dtype").get<std::string>());
    const auto elements = count(input.shape);
    auto path = std::filesystem::path(entry.at("file").get<std::string>());
    if (path.is_relative())
        path = specification.parent_path() / path;
    if (std::filesystem::file_size(path) != elements * 4)
        throw std::invalid_argument("probe input file size does not match its tensor shape: " +
                                    path.string());
    input.bytes.resize(elements * 4);
    std::ifstream stream(path, std::ios::binary);
    stream.exceptions(std::ios::failbit | std::ios::badbit);
    stream.read(input.bytes.data(), static_cast<std::streamsize>(input.bytes.size()));
    return input;
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 5) {
        std::cerr
            << "usage: test_ltx2_component_probe BUNDLE RUNTIME_ROOT SPEC_JSON OUTPUT_PREFIX\n";
        return 2;
    }
    try {
        const auto specification = std::filesystem::absolute(argv[3]);
        std::ifstream stream(specification);
        stream.exceptions(std::ios::failbit | std::ios::badbit);
        nlohmann::json spec;
        stream >> spec;
        const auto section = spec.value("section", "diagnostic.plan");
        const auto backend_path = std::filesystem::path(argv[2]) / "libtrtmc_backend_trt.so";
        std::unique_ptr<void, LibraryCloser> library(
            dlopen(backend_path.c_str(), RTLD_NOW | RTLD_LOCAL));
        if (!library)
            throw std::runtime_error(std::string("probe cannot load backend: ") + dlerror());
        const auto create =
            reinterpret_cast<trtmc::IBackend* (*)()>(dlsym(library.get(), "trtmc_create_backend"));
        const auto destroy = reinterpret_cast<void (*)(trtmc::IBackend*)>(
            dlsym(library.get(), "trtmc_destroy_backend"));
        if (!create || !destroy)
            throw std::runtime_error("probe backend factory symbols are missing");
        std::unique_ptr<trtmc::IBackend, decltype(destroy)> backend(create(), destroy);
        if (!backend)
            throw std::runtime_error("probe backend creation failed");
        std::vector<char> plan;
        if (spec.contains("plan_file")) {
            auto path = std::filesystem::path(spec.at("plan_file").get<std::string>());
            if (path.is_relative())
                path = specification.parent_path() / path;
            const auto bytes = std::filesystem::file_size(path);
            if (bytes == 0 ||
                bytes > static_cast<std::uintmax_t>(std::numeric_limits<std::streamsize>::max()))
                throw std::invalid_argument("probe plan file size is invalid");
            plan.resize(static_cast<std::size_t>(bytes));
            std::ifstream plan_stream(path, std::ios::binary);
            plan_stream.exceptions(std::ios::failbit | std::ios::badbit);
            plan_stream.read(plan.data(), static_cast<std::streamsize>(plan.size()));
        } else {
            const trtmc::BundleReader bundle(argv[1]);
            plan = bundle.read_section(section);
        }
        auto module = backend->create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error("probe cannot load selected plan: " + section);
        // The backend owns the deserialized engine. Release the large serialized
        // section before allocating recorded host inputs and inference outputs.
        std::vector<char>().swap(plan);
        module->set_timing_label(section);
        const auto cases = spec.contains("cases")
                               ? spec.at("cases")
                               : nlohmann::json{{"", {{"inputs", spec.at("inputs")}}}};
        if (!cases.is_object() || cases.empty())
            throw std::invalid_argument("probe requires a nonempty cases object");
        for (auto case_it = cases.begin(); case_it != cases.end(); ++case_it) {
            if (case_it.key().find_first_not_of(
                    "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-") !=
                std::string::npos)
                throw std::invalid_argument("probe case name contains unsupported characters");
            const auto& case_inputs = case_it.value().at("inputs");
            std::map<std::string, Input> storage;
            trtmc::TensorMap inputs;
            for (auto it = case_inputs.begin(); it != case_inputs.end(); ++it) {
                auto& input =
                    storage.emplace(it.key(), read_input(it.value(), specification)).first->second;
                if (!module->has_input(it.key()) || module->tensor_dtype(it.key()) != input.dtype)
                    throw std::invalid_argument(
                        "probe input name or dtype differs from the plan: " + it.key());
                const auto expected = module->tensor_shape(it.key());
                if (expected.size() != input.shape.size())
                    throw std::invalid_argument("probe input rank differs from the plan: " +
                                                it.key());
                for (std::size_t axis = 0; axis < expected.size(); ++axis)
                    if (expected[axis] >= 0 && expected[axis] != input.shape[axis])
                        throw std::invalid_argument("probe input shape differs from the plan: " +
                                                    it.key());
                inputs.emplace(it.key(),
                               trtmc::Tensor{input.bytes.data(), input.shape, input.dtype});
            }
            if (inputs.size() != module->input_info().size())
                throw std::invalid_argument("probe specification must provide every plan input");
            const auto outputs = module->forward(inputs);
            const std::filesystem::path prefix = std::filesystem::absolute(
                std::string(argv[4]) + (case_it.key().empty() ? "" : "." + case_it.key()));
            std::filesystem::create_directories(prefix.parent_path());
            const std::uint32_t one = 1;
            nlohmann::json result{{"schema_version", 1},
                                  {"status", "complete"},
                                  {"section", section},
                                  {"bundle", std::filesystem::absolute(argv[1]).string()},
                                  {"specification", specification.string()},
                                  {"case", case_it.key()},
                                  {"inputs", case_inputs},
                                  {"endianness", *reinterpret_cast<const unsigned char*>(&one) == 1
                                                     ? "little"
                                                     : "big"},
                                  {"outputs", nlohmann::json::object()}};
            for (const auto& [name, value] : outputs) {
                const auto elements = count(value.shape);
                const auto type = dtype(value.dtype);
                if (!value.data ||
                    name.find_first_not_of(
                        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_.-") !=
                        std::string::npos)
                    throw std::runtime_error(
                        "probe output is null or has an unsupported file name");
                const auto filename =
                    prefix.string() + "." + name + (type == "float32" ? ".f32" : ".i32");
                std::ofstream output(filename, std::ios::binary | std::ios::trunc);
                output.exceptions(std::ios::failbit | std::ios::badbit);
                output.write(static_cast<const char*>(value.data),
                             static_cast<std::streamsize>(elements * 4));
                output.close();
                result["outputs"][name] = {{"file", filename},
                                           {"dtype", type},
                                           {"shape", value.shape},
                                           {"elements", elements},
                                           {"bytes", elements * 4}};
            }
            std::ofstream metadata(prefix.string() + ".json");
            metadata.exceptions(std::ios::failbit | std::ios::badbit);
            metadata << result.dump(2) << '\n';
            std::cout << result.dump() << '\n';
        }
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
