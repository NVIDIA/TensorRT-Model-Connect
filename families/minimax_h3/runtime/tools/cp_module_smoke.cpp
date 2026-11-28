/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// Launcher-agnostic multi-GPU smoke test of the real runtime path: initialize_parallel_group()
// (NCCL from nccl.dll / libnccl.so.2, rendezvous file) -> TensorRT-RTX backend DSO ->
// create_module(plan, communicator) -> ITrtModule::forward. One process per rank
// (TRTMC_RANK / TRTMC_WORLD_SIZE / TRTMC_LOCAL_RANK, TRTMC_NCCL_RENDEZVOUS).
//
//   cp_module_smoke CASE_DIR [ITERS]
//
// CASE_DIR holds manifest.json written by `cp_gpu_check.py --dump-case CASE_DIR`:
//   {"plan": "plan.bin", "world": 2, "inputs": [{"name","dtype","shape","file"}...],
//    "outputs": [{"name","dtype","shape","file"}...]}   (outputs = Python reference results)
// Each rank writes its outputs to CASE_DIR/out_<name>.rank<R>.bin and prints the comparison.

#include "families/minimax_h3/runtime/distributed_runtime.h"
#include "trtmc/runtime/dynlib.h"
#include "trtmc/runtime/trt_backend.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using Json = nlohmann::json;
using namespace trtmc;

namespace {

std::vector<char> read_file(const fs::path& path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    if (!input)
        throw std::runtime_error("cannot read " + path.string());
    std::vector<char> bytes(static_cast<std::size_t>(input.tellg()));
    input.seekg(0);
    input.read(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    return bytes;
}

DType parse_dtype(const std::string& name) {
    if (name == "float32") return DType::kFloat32;
    if (name == "float16") return DType::kFloat16;
    if (name == "bfloat16") return DType::kBFloat16;
    if (name == "int32") return DType::kInt32;
    if (name == "int8") return DType::kInt8;
    throw std::runtime_error("unsupported dtype " + name);
}

float bf16_to_f32(std::uint16_t value) {
    const std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float f16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = (h >> 15) & 1U, exponent = (h >> 10) & 0x1FU, mantissa = h & 0x3FFU;
    float value;
    if (exponent == 0)
        value = std::ldexp(static_cast<float>(mantissa), -24);
    else if (exponent == 31)
        value = mantissa ? NAN : INFINITY;
    else
        value = std::ldexp(static_cast<float>(mantissa | 0x400U), static_cast<int>(exponent) - 25);
    return sign ? -value : value;
}

std::vector<double> as_double(const void* data, std::size_t count, DType dtype) {
    std::vector<double> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        switch (dtype) {
        case DType::kFloat32: out[i] = static_cast<const float*>(data)[i]; break;
        case DType::kBFloat16: out[i] = bf16_to_f32(static_cast<const std::uint16_t*>(data)[i]); break;
        case DType::kFloat16: out[i] = f16_to_f32(static_cast<const std::uint16_t*>(data)[i]); break;
        case DType::kInt32: out[i] = static_cast<const std::int32_t*>(data)[i]; break;
        case DType::kInt8: out[i] = static_cast<const std::int8_t*>(data)[i]; break;
        }
    }
    return out;
}

int run(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: cp_module_smoke CASE_DIR [ITERS]\n";
        return 2;
    }
    const fs::path dir = argv[1];
    const int iters = argc > 2 ? std::atoi(argv[2]) : 3;
    const auto manifest = Json::parse(read_file(dir / "manifest.json"));
    const int world = manifest.at("world").get<int>();

    // 1. Communicator through the production code path.
    auto group = minimax_h3::initialize_parallel_group(world);
    std::cout << "[rank " << group.rank << "] parallel group ready: world=" << group.world_size
              << " communicator=" << group.communicator << std::endl;

    // 2. Backend DSO, resolved next to this executable like the runtime loader does.
    const fs::path backend_path = dynlib::executable_path().parent_path() / dynlib::file_name("trtmc_backend_trt_rtx");
    std::string error;
    void* library = dynlib::open(backend_path.string(), error);
    if (library == nullptr)
        throw std::runtime_error("cannot load " + backend_path.string() + ": " + error);
    auto create = reinterpret_cast<IBackend* (*)()>(dynlib::symbol(library, "trtmc_create_backend"));
    if (create == nullptr)
        throw std::runtime_error("trtmc_create_backend missing");
    std::unique_ptr<IBackend> backend(create());

    // 3. Module with the communicator.
    const auto plan = read_file(dir / manifest.at("plan").get<std::string>());
    ModuleCreateOptions options{};
    if (world > 1) {
        options.distributed_communicator = group.communicator;
        options.distributed_owner = group.owner;
    }
    auto module = backend->create_module(plan.data(), plan.size(), options);
    if (!module || !module->ok())
        throw std::runtime_error("create_module failed");
    std::cout << "[rank " << group.rank << "] module loaded (" << plan.size() / 1000000 << " MB plan)" << std::endl;

    // 4. Inputs.
    std::vector<std::vector<char>> storage;
    TensorMap inputs;
    for (const auto& item : manifest.at("inputs")) {
        storage.push_back(read_file(dir / item.at("file").get<std::string>()));
        Tensor tensor;
        tensor.data = storage.back().data();
        tensor.shape = item.at("shape").get<std::vector<int64_t>>();
        tensor.dtype = parse_dtype(item.at("dtype").get<std::string>());
        if (tensor.nbytes() != storage.back().size())
            throw std::runtime_error("input size mismatch for " + item.at("name").get<std::string>());
        inputs[item.at("name").get<std::string>()] = tensor;
    }

    // 5. Run (all ranks execute the collectives together).
    TensorMap outputs;
    std::vector<double> times;
    for (int i = 0; i < iters + 1; ++i) {
        const auto start = std::chrono::steady_clock::now();
        outputs = module->forward(inputs);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        (i == 0 ? std::cout << "[rank " << group.rank << "] first forward " << ms << " ms\n" : std::cout << "");
        if (i > 0)
            times.push_back(ms);
    }
    std::sort(times.begin(), times.end());
    if (!times.empty())
        std::cout << "[rank " << group.rank << "] median forward " << times[times.size() / 2] << " ms (min " << times.front()
                  << ")" << std::endl;

    // 6. Compare with the Python reference, write outputs.
    int bad = 0;
    for (const auto& item : manifest.at("outputs")) {
        const auto name = item.at("name").get<std::string>();
        const auto found = outputs.find(name);
        if (found == outputs.end())
            throw std::runtime_error("missing output " + name);
        const Tensor& out = found->second;
        const DType dtype = out.dtype;
        std::ofstream(dir / ("out_" + name + ".rank" + std::to_string(group.rank) + ".bin"), std::ios::binary)
            .write(static_cast<const char*>(out.data), static_cast<std::streamsize>(out.nbytes()));
        const auto reference = read_file(dir / item.at("file").get<std::string>());
        if (reference.size() != out.nbytes()) {
            std::cout << "[rank " << group.rank << "] " << name << ": SIZE MISMATCH " << reference.size() << " vs "
                      << out.nbytes() << std::endl;
            ++bad;
            continue;
        }
        const auto a = as_double(reference.data(), out.numel(), parse_dtype(item.at("dtype").get<std::string>()));
        const auto b = as_double(out.data, out.numel(), dtype);
        double dot = 0, na = 0, nb = 0, diff = 0, maxd = 0;
        std::size_t nonfinite = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            if (!std::isfinite(b[i])) ++nonfinite;
            dot += a[i] * b[i]; na += a[i] * a[i]; nb += b[i] * b[i];
            diff += (a[i] - b[i]) * (a[i] - b[i]);
            maxd = std::max(maxd, std::abs(a[i] - b[i]));
        }
        const bool identical = std::memcmp(reference.data(), out.data, reference.size()) == 0;
        std::cout << "[rank " << group.rank << "] " << name << ": cosine=" << dot / std::sqrt(na * nb)
                  << " relL2=" << std::sqrt(diff / na) << " max_abs_diff=" << maxd << " nonfinite=" << nonfinite
                  << " bit_identical_to_python=" << (identical ? "yes" : "no") << std::endl;
        if (nonfinite != 0 || dot / std::sqrt(na * nb) < 0.999)
            ++bad;
    }
    module.reset();
    backend.reset();
    std::cout << "[rank " << group.rank << "] " << (bad ? "FAIL" : "PASS") << std::endl;
    return bad ? 1 : 0;
}

} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << std::endl;
        return 1;
    }
}
