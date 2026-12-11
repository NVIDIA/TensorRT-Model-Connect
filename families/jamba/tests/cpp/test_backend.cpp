/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "test_decoder.h"
#include "trtmc/runtime/trt_backend.h"

namespace {
class Backend final : public trtmc::IBackend {
  public:
    const char* name() const override { return "jamba_test"; }
    std::unique_ptr<trtmc::ITrtModule> create_module(const void* plan, std::size_t size,
                                                     const trtmc::ModuleCreateOptions&) override {
        if (size != 1)
            throw std::invalid_argument("expected a single-byte test decoder capacity");
        auto decoder =
            std::make_unique<trtmc::jamba::test::Decoder>(*static_cast<const std::uint8_t*>(plan));
        decoder->repeat = true;
        return decoder;
    }
    std::unique_ptr<trtmc::ITrtModule>
    create_module_prebound(const void*, std::size_t, const trtmc::ModuleCreateOptions&,
                           const std::vector<trtmc::ModuleExternalBinding>&) override {
        return {};
    }
    trtmc::BackendDualProfileModules
    create_dual_profile_modules(const void*, std::size_t,
                                const trtmc::ModuleCreateOptions&) override {
        return {};
    }
};
} // namespace

extern "C" trtmc::IBackend* trtmc_create_backend() {
    return new Backend;
}
extern "C" void trtmc_destroy_backend(trtmc::IBackend* backend) {
    delete backend;
}
