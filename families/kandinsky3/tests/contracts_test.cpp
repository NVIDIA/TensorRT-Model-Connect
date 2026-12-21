/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky3/runtime/contracts.h"

#include <stdexcept>

using namespace trtmc::kandinsky3;

namespace {
template <typename Exception, typename Check>
void rejects(Check&& check) {
    try {
        check();
    } catch (const Exception&) {
        return;
    }
    throw std::runtime_error("Kandinsky 3 accepted malformed metadata");
}
} // namespace

int main() {
    const nlohmann::json valid{
        {"image_size", 512},
        {"alphas_cumprod", std::vector<float>(1000, 0.5F)},
    };
    if (parse_runtime(valid.dump()).size != 512)
        throw std::runtime_error("Valid Kandinsky 3 runtime configuration rejected");
    auto bad = valid;
    bad["image_size"] = 512.75;
    rejects<std::invalid_argument>([&] { (void)parse_runtime(bad.dump()); });
    bad = valid;
    bad["alphas_cumprod"][100] = true;
    rejects<std::invalid_argument>([&] { (void)parse_runtime(bad.dump()); });
    rejects<std::invalid_argument>(
        [&] { (void)parse_runtime("{\"image_size\":512," + valid.dump().substr(1)); });

    bad = valid;
    bad["alphas_cumprod"][0] = 1e300;
    rejects<std::invalid_argument>([&] { (void)parse_runtime(bad.dump()); });
    bad = valid;
    bad["alphas_cumprod"][0] = 0.99999999999;
    rejects<std::invalid_argument>([&] { (void)parse_runtime(bad.dump()); });
    bad = valid;
    bad["alphas_cumprod"][100] = 0.50000000001;
    rejects<std::invalid_argument>([&] { (void)parse_runtime(bad.dump()); });
    const auto with_nul = valid.dump() + '\0' + "{}";
    rejects<std::invalid_argument>([&] { (void)parse_runtime(with_nul); });

    const trtmc::TensorInfo expected{"latent", {1, 4, 64, 64}, trtmc::DType::kFloat32};
    check_bindings({expected}, {expected}, "fixture");
    auto binding = expected;
    binding.shape[1] = 1;
    rejects<std::runtime_error>([&] { check_bindings({binding}, {expected}, "fixture"); });
    binding = expected;
    binding.dtype = trtmc::DType::kFloat16;
    rejects<std::runtime_error>([&] { check_bindings({binding}, {expected}, "fixture"); });
    binding = expected;
    binding.name = "wrong";
    rejects<std::runtime_error>([&] { check_bindings({binding}, {expected}, "fixture"); });
    rejects<std::runtime_error>([&] { check_bindings({}, {expected}, "fixture"); });
    return 0;
}
