/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/model.h"
#include "trtmc/internal/video.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <iostream>
#include <stdexcept>

// Model load creates a stream before lazily loading an engine. Invalid public
// requests must return before inference, so no device is needed for this test.
extern "C" cudaError_t CUDARTAPI cudaStreamCreate(cudaStream_t* stream) {
    static int token = 0;
    *stream = reinterpret_cast<cudaStream_t>(&token);
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaStreamDestroy(cudaStream_t) {
    return cudaSuccess;
}
extern "C" cudaError_t CUDARTAPI cudaStreamSynchronize(cudaStream_t) {
    return cudaSuccess;
}

namespace {
using namespace trtmc;

class Backend final : public IBackend {
  public:
    std::unique_ptr<ITrtModule> create_module(const void*, std::size_t,
                                              const ModuleCreateOptions&) override {
        throw std::logic_error("rejected Cosmos3 request reached the denoiser");
    }
    std::unique_ptr<ITrtModule>
    create_module_prebound(const void*, std::size_t, const ModuleCreateOptions&,
                           const std::vector<ModuleExternalBinding>&) override {
        throw std::logic_error("rejected Cosmos3 request reached the VAE");
    }
    BackendDualProfileModules create_dual_profile_modules(const void*, std::size_t,
                                                          const ModuleCreateOptions&) override {
        throw std::logic_error("unexpected Cosmos3 dual profile");
    }
    const char* name() const override { return "trt"; }
};
template <class Expected, class Function>
void rejects(Function call) {
    try {
        call();
    } catch (const Expected&) {
        return;
    }
    throw std::runtime_error("Cosmos3 accepted invalid input");
}

void check_binding(const char* path) {
    BundleReader bundle(path);
    Backend backend;
    std::unique_ptr<ITask> owned(trtmc_create_family({bundle, backend}));
    auto& model = dynamic_cast<internal::IModel&>(*owned);
    const auto bindings = model.task_bindings();
    if (bindings.size() != 1 || bindings[0].key.id != internal::ITextToVideo::kTask ||
        bindings[0].key.major != 1 || bindings[0].key.minor != 0 ||
        bindings[0].implementation != dynamic_cast<internal::ITextToVideo*>(&model) ||
        bindings[0].fields.size() != 7)
        throw std::runtime_error("invalid Cosmos3 text_to_video binding");
    auto& task = *static_cast<internal::ITextToVideo*>(bindings[0].implementation);
    const float replay = 0.0F;
    rejects<std::invalid_argument>([&] { task.run({"prompt", {&replay, 1}}, {}); });
    const internal::ConfigEntry invalid{"num_steps", int64_t{1}};
    rejects<internal::ConfigError>([&] { task.run({"prompt", {}}, {&invalid, 1}); });
    // Over-capacity text must fail before conditioning tensors are allocated.
    std::string too_long;
    for (int i = 0; i < 4097; ++i)
        too_long += "<|im_start|>";
    rejects<internal::ConfigError>([&] { task.run({too_long, {}}, {}); });
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 2)
        return 1;
    try {
        check_binding(argv[1]);
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 1;
    }
}
