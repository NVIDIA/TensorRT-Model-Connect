/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/glm_image/runtime/pipeline.h"
#include "families/glm_image/runtime/runtime_config.h"
#include "families/glm_image/runtime/tokenizer.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <chrono>
#include <cuda_runtime_api.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::glm_image {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("glm_image bundle section is missing or empty: " +
                                 std::string(name));
    return bundle.read_section(name);
}

std::unique_ptr<ITrtModule> load_engine(IBackend& backend, const BundleReader& bundle,
                                        const char* name, cudaStream_t stream) {
    const auto plan = require_section(bundle, name);
    const auto begin = std::chrono::steady_clock::now();
    ModuleCreateOptions options{};
    options.stream = stream;
    auto module = backend.create_module(plan.data(), plan.size(), options);
    const auto elapsed =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - begin).count();
    std::cerr << "[trtmc.load_timing] label=\"" << name << "\" load_deserialize_ms=" << elapsed
              << " plan_bytes=" << plan.size() << '\n';
    if (!module || !module->ok())
        throw std::runtime_error(std::string("glm_image failed to load ") + name);
    module->set_timing_label(name);
    return module;
}

} // namespace
} // namespace trtmc::glm_image

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("glm_image does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::ITextToImage::kTask) {
        throw std::runtime_error("glm_image bundle declares unsupported task: " +
                                 context.reader.info().task);
    }

    using namespace trtmc::glm_image;
    const auto runtime_bytes = require_section(context.reader, "runtime.json");
    auto config = parse_runtime_config(std::string(runtime_bytes.begin(), runtime_bytes.end()));

    const auto tok_bytes = require_section(context.reader, "tokenizer.json");
    auto tokenizer =
        std::make_unique<GlmBpeTokenizer>(tok_bytes.data(), tok_bytes.size(), config.ar.vocab_size);
    auto ar_embeddings = require_section(context.reader, "ar_embeddings.bin");

    cudaStream_t raw_stream = nullptr;
    if (cudaStreamCreateWithFlags(&raw_stream, cudaStreamNonBlocking) != cudaSuccess)
        throw std::runtime_error("glm_image failed to create CUDA stream");
    Pipeline::Engines engines;
    engines.stream.reset(raw_stream);
    engines.ar_decoder =
        load_engine(context.backend, context.reader, "ar_decoder.plan", engines.stream.get());
    engines.text_encoder =
        load_engine(context.backend, context.reader, "text_encoder.plan", engines.stream.get());
    engines.denoiser =
        load_engine(context.backend, context.reader, "denoiser.plan", engines.stream.get());
    engines.vae_decoder =
        load_engine(context.backend, context.reader, "vae_decoder.plan", engines.stream.get());

    return new Pipeline(std::move(engines), std::move(tokenizer), std::move(ar_embeddings),
                        std::move(config));
}
