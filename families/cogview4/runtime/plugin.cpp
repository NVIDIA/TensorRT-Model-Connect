/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cogview4/runtime/pipeline.h"
#include "families/cogview4/runtime/runtime_config.h"
#include "families/cogview4/runtime/tokenizer.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <chrono>
#include <cuda_runtime_api.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::cogview4 {
namespace {

void validate_bundle_envelope(const BundleInfo& info) {
    if (info.family != "cogview4")
        throw std::runtime_error("cogview4 plugin received bundle for family: " + info.family);
    if (info.backend != "trt")
        throw std::runtime_error("cogview4 plugin requires backend 'trt', got: " + info.backend);
    if (info.task != trtmc::internal::ITextToImage::kTask)
        throw std::runtime_error("cogview4 bundle declares unsupported task: " + info.task);

    const std::unordered_set<std::string> expected{
        "runtime.json",      "tokenizer.json", "text_embeddings.bin",
        "text_encoder.plan", "denoiser.plan",  "vae_decoder.plan",
    };
    if (info.sections.size() != expected.size())
        throw std::runtime_error("cogview4 bundle has unexpected section count");
    std::unordered_set<std::string> seen;
    for (const auto& sec : info.sections) {
        if (sec.length == 0 || expected.count(sec.name) == 0 || !seen.insert(sec.name).second)
            throw std::runtime_error("cogview4 bundle has unexpected or empty section: " +
                                     sec.name);
    }
}

std::vector<char> require_section(const BundleReader& bundle, const char* name,
                                  std::uint64_t maximum_bytes) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0 || section->length > maximum_bytes) {
        throw std::runtime_error("cogview4 bundle section is missing, empty, or oversized: " +
                                 std::string(name));
    }
    return bundle.read_section(name);
}

std::unique_ptr<ITrtModule> load_engine(IBackend& backend, const BundleReader& bundle,
                                        const char* name, cudaStream_t stream) {
    const auto plan = require_section(bundle, name, 64ULL << 30);
    const auto begin = std::chrono::steady_clock::now();
    ModuleCreateOptions options{};
    options.stream = stream;
    auto module = backend.create_module(plan.data(), plan.size(), options);
    const auto elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    std::cerr << "[trtmc.load_timing] label=\"" << name << "\" load_deserialize_ms=" << elapsed
              << " plan_bytes=" << plan.size() << '\n';
    if (!module || !module->ok())
        throw std::runtime_error(std::string("cogview4 failed to load ") + name);
    module->set_timing_label(name);
    return module;
}

} // namespace
} // namespace trtmc::cogview4

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("cogview4 does not support --kv-cache-size");

    using namespace trtmc::cogview4;
    validate_bundle_envelope(context.reader.info());
    const auto runtime_bytes = require_section(context.reader, "runtime.json", 1ULL << 20);
    auto config = parse_runtime_config(std::string(runtime_bytes.begin(), runtime_bytes.end()));

    const auto tok_bytes = require_section(context.reader, "tokenizer.json", 64ULL << 20);
    auto tokenizer = std::make_unique<GlmBpeTokenizer>(tok_bytes.data(), tok_bytes.size(),
                                                       config.text_encoder.vocab_size);
    auto text_embeddings = require_section(context.reader, "text_embeddings.bin", 16ULL << 30);

    cudaStream_t raw_stream = nullptr;
    if (cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking) != cudaSuccess)
        throw std::runtime_error("cogview4 failed to create CUDA stream");
    Pipeline::Engines engines;
    engines.stream.reset(raw_stream);
    engines.text_encoder =
        load_engine(context.backend, context.reader, "text_encoder.plan", engines.stream.get());
    engines.denoiser =
        load_engine(context.backend, context.reader, "denoiser.plan", engines.stream.get());
    engines.vae_decoder =
        load_engine(context.backend, context.reader, "vae_decoder.plan", engines.stream.get());

    return new Pipeline(std::move(engines), std::move(tokenizer), std::move(text_embeddings),
                        std::move(config));
}
