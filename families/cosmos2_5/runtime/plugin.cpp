/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "blocklist.h"
#include "edge_video.h"
#include "face_guard.h"
#include "pipeline.h"
#include "prompt_guard.h"
#include "tokenizer.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <cmath>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <utility>

namespace trtmc::cosmos2_5 {
namespace {

using Json = nlohmann::json;
constexpr std::array kPlanSections{"prompt.plan",     "velocity.plan",     "vae_encode.plan",
                                   "vae_decode.plan", "prompt_guard.plan", "face_guard.plan"};

void require_section(const BundleReader& reader, std::string_view name) {
    const auto* info = reader.find_section(name);
    if (info == nullptr || info->length == 0) {
        throw std::invalid_argument("Missing Cosmos Transfer2.5 bundle section: " +
                                    std::string(name));
    }
}

Json require_json(const BundleReader& reader, const char* name) {
    require_section(reader, name);
    const auto bytes = reader.read_section(name);
    const auto parsed = Json::parse(bytes.begin(), bytes.end());
    if (!parsed.is_object()) {
        throw std::invalid_argument(std::string("Expected bundle JSON object: ") + name);
    }
    return parsed;
}

std::shared_ptr<Tokenizer> read_tokenizer(const BundleReader& reader, const char* name) {
    require_section(reader, name);
    const auto bytes = reader.read_section(name);
    return std::make_shared<Tokenizer>(std::string_view(bytes.data(), bytes.size()));
}

Geometry geometry_from(const Json& root) {
    const auto dimension = [&root](const char* name, std::int32_t upper) {
        const auto& value = root.at(name);
        if (!value.is_number_integer() || value < 1 || value > upper) {
            throw std::invalid_argument(std::string("Invalid Cosmos geometry: ") + name);
        }
        return value.get<std::int32_t>();
    };
    const auto statistics = [&root](const char* name) {
        const auto& encoded = root.at(name);
        if (!encoded.is_array() || encoded.size() != 16) {
            throw std::invalid_argument(std::string("Invalid Wan VAE configuration: ") + name);
        }
        std::array<float, 16> decoded;
        for (std::size_t i = 0; i < decoded.size(); ++i) {
            if (!encoded[i].is_number()) {
                throw std::invalid_argument(std::string("Invalid Wan VAE configuration: ") + name);
            }
            decoded[i] = encoded[i].get<float>();
            if (!std::isfinite(decoded[i])) {
                throw std::invalid_argument(std::string("Non-finite Wan VAE configuration: ") +
                                            name);
            }
        }
        return decoded;
    };
    Geometry geometry{dimension("frames", 93), dimension("height", 1920), dimension("width", 1920),
                      statistics("latents_mean"), statistics("latents_std")};
    if (root.contains("model_height") || root.contains("model_width")) {
        geometry.model_height = dimension("model_height", 1920);
        geometry.model_width = dimension("model_width", 1920);
    }
    if (root.contains("fp32_compute")) {
        const auto& precision = root.at("fp32_compute");
        if (!precision.is_boolean()) {
            throw std::invalid_argument("Invalid Cosmos fp32_compute setting");
        }
        geometry.fp32_compute = precision.get<bool>();
    }
    return geometry;
}

ModuleLoader make_loader(const FamilyContext& context) {
    for (const auto* section : kPlanSections) {
        require_section(context.reader, section);
    }
    return [reader = context.reader, &backend = context.backend](const char* section) {
        const auto plan = reader.read_section(section);
        auto module = backend.create_module(plan.data(), plan.size(), ModuleCreateOptions{});
        if (!module || !module->ok()) {
            throw std::runtime_error(std::string("Unable to load Cosmos Transfer2.5 plan: ") +
                                     section);
        }
        return module;
    };
}

class NativeGuardrails final : public Guardrails {
  public:
    NativeGuardrails(ModuleLoader load, std::shared_ptr<Tokenizer> tokenizer, const Json& config)
        : load_(std::move(load)), tokenizer_(std::move(tokenizer)),
          prefix_(config.at("prefix").get<std::string>()),
          suffix_(config.at("suffix").get<std::string>()),
          blocklist_(config.at("custom_rules").get<std::vector<std::string>>(),
                     config.at("exact_rules").get<std::vector<std::string>>(),
                     config.at("whitelist").get<std::vector<std::string>>()) {
        if (prefix_.empty() || suffix_.empty()) {
            throw std::invalid_argument(
                "Cosmos Transfer2.5 safety checker requires a framed prompt");
        }
    }

    void check_prompt(std::string_view text) override {
        blocklist_.check(text);
        const auto prompt = load_("prompt_guard.plan");
        check_guard_prompt(*prompt, *tokenizer_, prefix_, suffix_, text);
    }

    void check_video(ImageResult& frames) override {
        const auto detector = load_("face_guard.plan");
        check_guard_video(*detector, frames);
    }

  private:
    ModuleLoader load_;
    std::shared_ptr<Tokenizer> tokenizer_;
    std::string prefix_;
    std::string suffix_;
    Blocklist blocklist_;
};

} // namespace
} // namespace trtmc::cosmos2_5

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::cosmos2_5;
    if (context.kv_cache_size_bytes != 0) {
        throw std::invalid_argument("cosmos2_5 does not support --kv-cache-size");
    }
    const auto config = require_json(context.reader, "runtime.json");
    const auto geometry = geometry_from(config);
    auto negative = config.value("negative_prompt", std::string{});
    if (geometry.frames > 9) {
        require_section(context.reader, "vae_encode_first.plan");
        require_section(context.reader, "vae_decode_first.plan");
    }
    auto load = make_loader(context);
    auto tokenizer = read_tokenizer(context.reader, "tokenizer.json");
    auto guardrails = std::make_unique<NativeGuardrails>(
        load, read_tokenizer(context.reader, "guard_tokenizer.json"),
        require_json(context.reader, "guard.json"));
    auto encode = [tokenizer = std::move(tokenizer)](std::string_view text) {
        return tokenizer->encode_prompt(text);
    };
    return new Pipeline(geometry, std::move(load), std::move(encode), canny_video,
                        std::move(guardrails), std::move(negative));
}
