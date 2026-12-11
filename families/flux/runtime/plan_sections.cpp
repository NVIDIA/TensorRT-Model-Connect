/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/flux/runtime/plan_sections.h"

#include "families/flux/runtime/profile_int.h"
#include "trtmc/internal/image.h"

#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_set>

namespace trtmc::flux {
namespace {
constexpr std::size_t kMaxPartBytes = 64U * 1024U * 1024U;
// Each public BundleReader section lookup searches its validated table. Limit
// metadata work for chunked plans; a larger plan can always remain monolithic.
constexpr std::size_t kMaxPartsPerPlan = 4096;
constexpr std::size_t kMaxBundleSections = 3 * kMaxPartsPerPlan + 32;
constexpr std::array<std::string_view, 3> kRoles{"denoiser.plan", "vae.plan",
                                                 "text_encoder.0.plan"};

bool is_role(std::string_view name) {
    return std::find(kRoles.begin(), kRoles.end(), name) != kRoles.end();
}

std::size_t positive_size(const nlohmann::json& value, std::uint64_t limit) {
    if (!value.is_number_integer() ||
        (!value.is_number_unsigned() && value.get<std::int64_t>() <= 0))
        throw std::runtime_error("FLUX plan length must be a positive integer");
    const auto n = value.get<std::uint64_t>();
    if (n == 0 || n > limit)
        throw std::runtime_error("FLUX plan length exceeds the supported range");
    return static_cast<std::size_t>(n);
}
} // namespace

nlohmann::json parse_plan_runtime(const std::string& text) {
    // json objects otherwise keep the last occurrence of duplicate keys. A
    // chunked layout must not silently select one of two length declarations.
    using Event = nlohmann::json::parse_event_t;
    std::vector<std::unordered_set<std::string>> keys;
    bool duplicate = false;
    auto document = nlohmann::json::parse(text, [&](int, Event event, nlohmann::json& value) {
        if (event == Event::object_start)
            keys.emplace_back();
        else if (event == Event::key)
            duplicate |= !keys.back().insert(value.get_ref<const std::string&>()).second;
        else if (event == Event::object_end)
            keys.pop_back();
        return true;
    });
    if (duplicate && document.contains("plan_chunks_v1"))
        throw std::runtime_error("FLUX chunked runtime contains a duplicate JSON key");
    return document;
}

PlanSections::PlanSections(const BundleReader& bundle, const nlohmann::json& runtime)
    : bundle_(bundle) {
    const auto& sections = bundle.info().sections;
    const auto descriptor = runtime.find("plan_chunks_v1");
    if (descriptor == runtime.end()) {
        for (const auto& section : sections)
            if (section.name.find(".plan.part.") != std::string::npos)
                throw std::runtime_error("FLUX plan parts require plan_chunks_v1");
        return;
    }
    if (sections.size() > kMaxBundleSections)
        throw std::runtime_error("FLUX chunked bundle section count exceeds its limit");
    if (bundle.info().family != "flux" || bundle.info().task != internal::ITextToImage::kTask ||
        runtime.at("parallel_mode") != "single" ||
        profile_int(runtime.at("parallel_size"), "parallel_size") != 1 ||
        profile_int(runtime.at("num_text_encoders"), "num_text_encoders") != 1 ||
        profile_int(runtime.at("flux2_global_modulation"), "flux2_global_modulation") != 1 ||
        bundle.find_section("clip_tokenizer.json"))
        throw std::runtime_error(
            "FLUX plan chunks require a single-device FLUX.2 text_to_image bundle");

    if (!descriptor->is_object() || descriptor->size() != 2 ||
        !descriptor->contains("part_bytes") || !descriptor->contains("lengths"))
        throw std::runtime_error("FLUX invalid plan_chunks_v1 descriptor");
    const auto part_bytes = positive_size(descriptor->at("part_bytes"), kMaxPartBytes);
    const auto& lengths = descriptor->at("lengths");
    if (!lengths.is_object() || lengths.empty() || lengths.size() > kRoles.size())
        throw std::runtime_error("FLUX plan_chunks_v1 requires known plan roles");
    const auto length_limit = std::min<std::uint64_t>(std::vector<char>{}.max_size(),
                                                      std::numeric_limits<std::streamsize>::max());
    for (const auto& [role, value] : lengths.items()) {
        if (!is_role(role))
            throw std::runtime_error("FLUX unrecognized chunked plan role");
        const auto length = positive_size(value, length_limit);
        if (1 + (length - 1) / part_bytes > std::min(kMaxPartsPerPlan, sections.size()))
            throw std::runtime_error(
                "FLUX plan length requires more parts than the bundle contains");
        plans_[role].length = length;
    }

    // JSON object order is immaterial. Check canonical numeric part order
    // against offsets in the serialized payload, including part 10 and later.
    std::vector<const BundleSectionInfo*> ordered;
    ordered.reserve(sections.size());
    for (const auto& section : sections) {
        const auto& name = section.name;
        if (name.find(".plan.part") != std::string::npos &&
            name.find(".plan.part.") == std::string::npos)
            throw std::runtime_error("FLUX malformed plan part name");
        const bool plan = name.size() >= 5 && name.compare(name.size() - 5, 5, ".plan") == 0;
        if (plan && !is_role(name))
            throw std::runtime_error("FLUX unexpected plan in a chunked bundle");
        if (section.length)
            ordered.push_back(&section);
        else if (plan || name.find(".part.") != std::string::npos)
            throw std::runtime_error("FLUX empty plan or part");
    }
    std::sort(ordered.begin(), ordered.end(),
              [](auto* a, auto* b) { return a->offset < b->offset; });
    std::uint64_t end = 0;
    for (const auto* section : ordered) {
        if (section->offset < end)
            throw std::runtime_error("FLUX overlapping bundle sections");
        end = section->offset + section->length; // BundleReader already validated this extent.
        const std::string& name = section->name;
        const auto marker = name.find(".part.");
        if (marker == std::string::npos) {
            if (plans_.count(name))
                throw std::runtime_error("FLUX mixed monolithic and chunked plan");
            continue;
        }
        auto it = plans_.find(name.substr(0, marker));
        if (it == plans_.end())
            throw std::runtime_error("FLUX orphan plan part");
        auto& plan = it->second;
        if (name != it->first + ".part." + std::to_string(plan.parts.size()) ||
            section->length != std::min(part_bytes, plan.length - plan.seen) ||
            (!plan.parts.empty() &&
             section->offset - plan.parts.back()->offset != plan.parts.back()->length))
            throw std::runtime_error("FLUX invalid plan part order, length or extent");
        plan.seen += static_cast<std::size_t>(section->length);
        plan.parts.push_back(section);
    }
    for (const auto role : kRoles) {
        const auto it = plans_.find(std::string(role));
        if (it == plans_.end()) {
            const auto* entry = bundle_.find_section(role);
            if (!entry || !entry->length)
                throw std::runtime_error("FLUX missing monolithic plan");
        } else if (it->second.seen != it->second.length)
            throw std::runtime_error("FLUX missing plan parts");
    }
}

std::vector<char> PlanSections::read(const std::string& role) const {
    const auto it = plans_.find(role);
    if (it == plans_.end())
        return bundle_.read_section(role);
    const auto& plan = it->second;
    std::vector<char> bytes;
    bytes.reserve(plan.length);
    for (const auto* part : plan.parts) {
        const auto data = bundle_.read_section_range(part->name, 0, part->length);
        bytes.insert(bytes.end(), data.begin(), data.end());
    }
    return bytes;
}
LoadedModule PlanSections::load(IBackend* backend, const std::string& role,
                                const ModuleCreateOptions& options) const {
    const auto bytes = read(role);
    return load_trt_module_from_plan(backend, &bytes, role.c_str(), options);
}
} // namespace trtmc::flux
