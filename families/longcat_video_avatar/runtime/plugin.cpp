/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/longcat_video_avatar/runtime/json_utils.h"
#include "families/longcat_video_avatar/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::longcat_video_avatar {
namespace {

constexpr std::uint64_t kMaxRuntimeJsonBytes = 1ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxTokenizerSectionBytes = 32ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxMelFilterBytes = 4ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxSinglePlanBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxCumulativeBundleBytes = 64ULL * 1024ULL * 1024ULL * 1024ULL;

void validate_bundle_section_table(const BundleInfo& info) {
    if (info.sections.empty() || info.sections.size() > 64U) {
        throw std::runtime_error("Invalid longcat_video_avatar bundle section count");
    }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    spans.reserve(info.sections.size());
    std::unordered_set<std::string> names;
    std::uint64_t total_len = 0;
    for (const auto& sec : info.sections) {
        if (sec.name.empty() || sec.length == 0 ||
            sec.offset > std::numeric_limits<std::uint64_t>::max() - sec.length) {
            throw std::runtime_error("Invalid or overflowing bundle section: " + sec.name);
        }
        if (!names.insert(sec.name).second) {
            throw std::runtime_error("Duplicate bundle section: " + sec.name);
        }
        if (sec.length > kMaxCumulativeBundleBytes ||
            total_len > kMaxCumulativeBundleBytes - sec.length) {
            throw std::runtime_error("Bundle exceeds cumulative section byte limit");
        }
        total_len += sec.length;
        spans.emplace_back(sec.offset, sec.offset + sec.length);
    }
    std::sort(spans.begin(), spans.end());
    for (std::size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1U].second) {
            throw std::runtime_error("Overlapping byte ranges in bundle sections");
        }
    }
}

std::vector<char> read_bounded_section(const BundleReader& reader, const std::string& name,
                                       std::uint64_t max_bytes) {
    const auto* info = reader.find_section(name);
    if (info == nullptr || info->length == 0 || info->length > max_bytes) {
        throw std::runtime_error("Missing, empty, or oversized bundle section: " + name);
    }
    return reader.read_section_range(name, 0, info->length);
}

std::unordered_set<std::string> expected_plan_names(const RuntimeConfig& cfg) {
    std::unordered_set<std::string> names{
        "whisper.encoder.plan",  "vae.encoder.plan", "vae.decoder.first.plan",
        "vae.decoder.step.plan", "dit.cond.plan",    "dit.in.plan",
        "dit.out.plan",
    };
    for (std::int32_t i = 0; i < cfg.umt5_chunks; ++i) {
        names.insert("umt5.chunk." + std::to_string(i) + ".plan");
    }
    for (std::int32_t i = 0; i < cfg.dit_chunks; ++i) {
        names.insert("dit.chunk." + std::to_string(i) + ".plan");
    }
    return names;
}

void validate_bundle_provenance(const BundleReader& reader, const RuntimeConfig& cfg) {
    const auto prov_raw =
        read_bounded_section(reader, "trtmc.provenance.json", kMaxRuntimeJsonBytes);
    const auto prov = parse_strict_json(std::string_view(prov_raw.data(), prov_raw.size()),
                                        "trtmc.provenance.json");
    if (!prov.is_object() || require_i32(prov, "version", 1, 1) != 1 ||
        !prov.contains("producer") || !prov.at("producer").is_object() ||
        prov.at("producer").value("name", "") != "tensorrt-model-connect" ||
        !prov.contains("build") || !prov.at("build").is_object()) {
        throw std::runtime_error(
            "Missing or invalid trtmc.provenance.json in longcat_video_avatar bundle");
    }
    const auto& bld = prov.at("build");
    if (bld.value("precision", "") != "bf16") {
        throw std::runtime_error("trtmc.provenance.json precision disagrees with bf16");
    }
    if (bld.contains("image_height") && !bld.at("image_height").is_null() &&
        require_i32(bld, "image_height", 16, 2048) != cfg.height) {
        throw std::runtime_error("trtmc.provenance.json image_height disagrees with runtime.json");
    }
    if (bld.contains("image_width") && !bld.at("image_width").is_null() &&
        require_i32(bld, "image_width", 16, 2048) != cfg.width) {
        throw std::runtime_error("trtmc.provenance.json image_width disagrees with runtime.json");
    }
    if (bld.contains("video_num_frames") && !bld.at("video_num_frames").is_null() &&
        require_i32(bld, "video_num_frames", 5, 481) != cfg.num_frames) {
        throw std::runtime_error(
            "trtmc.provenance.json video_num_frames disagrees with runtime.json");
    }
}

} // namespace
} // namespace trtmc::longcat_video_avatar

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::longcat_video_avatar;

    if (context.kv_cache_size_bytes != 0) {
        throw std::invalid_argument("longcat_video_avatar does not support --kv-cache-size");
    }
    const auto& hdr = context.reader.info();
    if (hdr.family != "longcat_video_avatar") {
        throw std::invalid_argument("Expected family='longcat_video_avatar' in bundle header");
    }
    if (hdr.task != "audio_image_text_to_video") {
        throw std::invalid_argument("Unsupported longcat_video_avatar bundle task: " + hdr.task);
    }
    validate_bundle_section_table(hdr);

    const auto rt_raw = read_bounded_section(context.reader, "runtime.json", kMaxRuntimeJsonBytes);
    auto cfg = parse_runtime_config(std::string_view(rt_raw.data(), rt_raw.size()));
    if (cfg.task != hdr.task) {
        throw std::runtime_error("runtime.json task disagrees with bundle header");
    }
    validate_bundle_provenance(context.reader, cfg);

    const auto tok_raw =
        read_bounded_section(context.reader, "tokenizer.json", kMaxTokenizerSectionBytes);
    Umt5UnigramTokenizer tokenizer(std::string_view(tok_raw.data(), tok_raw.size()),
                                   cfg.umt5_eos_id, cfg.umt5_pad_id, cfg.umt5_vocab_size);

    const auto mel_raw =
        read_bounded_section(context.reader, "whisper_mel_filters.bin", kMaxMelFilterBytes);
    const std::size_t expected_mel_floats = static_cast<std::size_t>(cfg.whisper_n_fft / 2 + 1) *
                                            static_cast<std::size_t>(cfg.whisper_num_mel_bins);
    if (mel_raw.size() != expected_mel_floats * sizeof(float)) {
        throw std::runtime_error("whisper_mel_filters.bin byte size disagrees with runtime.json");
    }
    std::vector<float> mel_filters(expected_mel_floats);
    std::memcpy(mel_filters.data(), mel_raw.data(), mel_raw.size());

    const auto* embed_sec = context.reader.find_section("umt5.embed.bf16");
    const std::uint64_t expected_embed_bytes = static_cast<std::uint64_t>(cfg.umt5_vocab_size) *
                                               static_cast<std::uint64_t>(cfg.umt5_d_model) *
                                               sizeof(std::uint16_t);
    if (embed_sec == nullptr || embed_sec->length != expected_embed_bytes) {
        throw std::runtime_error("Missing or malformed umt5.embed.bf16 section");
    }

    auto allowed_plans = expected_plan_names(cfg);
    for (const auto& plan_name : allowed_plans) {
        const auto* sec = context.reader.find_section(plan_name);
        if (sec == nullptr || sec->length == 0 || sec->length > kMaxSinglePlanBytes) {
            throw std::runtime_error("Invalid or missing plan section: " + plan_name);
        }
    }

    BundleReader loader_reader = context.reader;
    IBackend* backend_ptr = &context.backend;
    ModuleLoader loader = [backend_ptr, reader = std::move(loader_reader),
                           allowed = std::move(allowed_plans)](const std::string& name) {
        if (allowed.count(name) == 0) {
            throw std::runtime_error("longcat_video_avatar requested undeclared plan: " + name);
        }
        const auto plan_bytes = read_bounded_section(reader, name, kMaxSinglePlanBytes);
        ModuleCreateOptions opts{};
        return backend_ptr->create_module(plan_bytes.data(), plan_bytes.size(), opts);
    };

    auto pipeline = std::make_unique<LongCatVideoAvatarPipeline>(
        std::move(loader), context.reader, std::move(tokenizer), std::move(mel_filters),
        std::move(cfg));
    pipeline->validate_all_plans();
    return pipeline.release();
}
