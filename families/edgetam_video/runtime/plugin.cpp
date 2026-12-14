/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/edgetam_video/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cstdint>
#include <cstring>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::edgetam_video {
namespace {

constexpr std::uint64_t kMaxRuntimeJsonBytes = 1ULL << 20;
constexpr std::uint64_t kMaxProvenanceJsonBytes = 1ULL << 20;
constexpr std::uint64_t kMaxConstantsBinBytes = 64ULL << 20;
constexpr std::uint64_t kMaxPlanBytes = 512ULL << 20;

std::vector<char> require_bounded_section(const BundleReader& reader, const char* name,
                                          std::uint64_t max_bytes) {
    const auto* section = reader.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("edgetam_video bundle section is missing or empty: " +
                                 std::string(name));
    if (section->length > max_bytes)
        throw std::runtime_error("edgetam_video bundle section exceeds size bound: " +
                                 std::string(name));
    return reader.read_section(name);
}

nlohmann::json parse_strict_json(const std::vector<char>& raw, const char* label) {
    if (std::memchr(raw.data(), '\0', raw.size()) != nullptr)
        throw std::runtime_error(std::string("edgetam_video ") + label + " contains raw NUL byte");
    std::vector<std::set<std::string>> keys;
    return nlohmann::json::parse(
        raw.begin(), raw.end(),
        [&keys, label](int, nlohmann::json::parse_event_t ev, nlohmann::json& parsed) {
            if (ev == nlohmann::json::parse_event_t::object_start) {
                keys.emplace_back();
            } else if (ev == nlohmann::json::parse_event_t::object_end) {
                keys.pop_back();
            } else if (ev == nlohmann::json::parse_event_t::key &&
                       !keys.back().insert(parsed.get<std::string>()).second) {
                throw std::runtime_error(std::string("edgetam_video ") + label +
                                         " contains duplicate key");
            }
            return true;
        });
}

void validate_bundle_provenance_and_envelope(const BundleReader& reader) {
    const auto& info = reader.info();
    if (info.family != "edgetam_video")
        throw std::invalid_argument("edgetam_video plugin received bundle for family: " +
                                    info.family);
    if (info.backend != "trt")
        throw std::invalid_argument("edgetam_video plugin requires backend 'trt', got: " +
                                    info.backend);

    const std::unordered_set<std::string> required{
        "runtime.json",          "constants.bin",     "vision_encoder.plan",
        "memory_attention.plan", "mask_decoder.plan", "memory_encoder.plan",
        "trtmc.provenance.json",
    };
    std::unordered_set<std::string> seen;
    std::size_t required_seen = 0U;
    for (const auto& sec : info.sections) {
        if (sec.length == 0 || !seen.insert(sec.name).second)
            throw std::runtime_error("edgetam_video bundle has duplicate or empty section: " +
                                     sec.name);
        if (required.count(sec.name) == 0U)
            throw std::runtime_error("edgetam_video bundle has unexpected section: " + sec.name);
        ++required_seen;
    }
    if (required_seen != required.size())
        throw std::runtime_error("edgetam_video bundle is missing required provenance or sections");

    const auto prov_raw =
        require_bounded_section(reader, "trtmc.provenance.json", kMaxProvenanceJsonBytes);
    const auto prov = parse_strict_json(prov_raw, "trtmc.provenance.json");
    if (!prov.is_object() || !prov.contains("version") || !prov.at("version").is_number_integer() ||
        prov.at("version").get<std::int64_t>() != 1 || !prov.contains("producer") ||
        !prov.at("producer").is_object() || !prov.contains("toolchain") ||
        !prov.at("toolchain").is_object())
        throw std::runtime_error("edgetam_video bundle provenance record is invalid");
}

std::unique_ptr<ITrtModule> load_plan(IBackend& backend, const BundleReader& reader,
                                      const char* section_name) {
    const auto plan = require_bounded_section(reader, section_name, kMaxPlanBytes);
    ModuleCreateOptions options{};
    auto module = backend.create_module(plan.data(), plan.size(), options);
    if (!module || !module->ok())
        throw std::runtime_error("edgetam_video failed to load TensorRT engine: " +
                                 std::string(section_name));
    module->set_timing_label(section_name);
    return module;
}

} // namespace
} // namespace trtmc::edgetam_video

// Bundles loaded through trtmc_create_family rely on the caller-established TRTMC trust boundary
// (https://nvidia.github.io/TensorRT-Model-Connect/getting-started/project-overview/#trust-boundary;
// repository architecture test `test_family_production_does_not_hash_sources_plans_or_bundle_data`
// forbids family-level plan hashing).
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("edgetam_video does not support --kv-cache-size");
    if (std::string_view(context.backend.name()) != "trt")
        throw std::invalid_argument("edgetam_video unsupported runtime backend");

    trtmc::edgetam_video::validate_bundle_provenance_and_envelope(context.reader);

    const auto raw_meta = trtmc::edgetam_video::require_bounded_section(
        context.reader, "runtime.json", trtmc::edgetam_video::kMaxRuntimeJsonBytes);
    const auto raw_cst = trtmc::edgetam_video::require_bounded_section(
        context.reader, "constants.bin", trtmc::edgetam_video::kMaxConstantsBinBytes);

    auto parsed = trtmc::edgetam_video::parse_bundle_metadata(raw_meta, raw_cst);
    if (context.reader.info().task != parsed.metadata.primary_task)
        throw std::runtime_error("edgetam_video bundle header task does not match runtime.json");

    trtmc::edgetam_video::EngineSuite engines;
    engines.vision_encoder =
        trtmc::edgetam_video::load_plan(context.backend, context.reader, "vision_encoder.plan");
    engines.memory_attention =
        trtmc::edgetam_video::load_plan(context.backend, context.reader, "memory_attention.plan");
    engines.mask_decoder =
        trtmc::edgetam_video::load_plan(context.backend, context.reader, "mask_decoder.plan");
    engines.memory_encoder =
        trtmc::edgetam_video::load_plan(context.backend, context.reader, "memory_encoder.plan");

    return new trtmc::edgetam_video::EdgeTamVideoRuntime(
        std::move(engines), std::move(parsed.metadata), std::move(parsed.constants));
}
