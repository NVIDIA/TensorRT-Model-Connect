/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky6/runtime/json_utils.h"
#include "families/kandinsky6/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::kandinsky6 {
namespace {

constexpr std::uint64_t kMaxRuntimeJsonBytes = 1ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxTokenizerSectionBytes = 32ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxSinglePlanBytes = 8ULL * 1024ULL * 1024ULL * 1024ULL;
constexpr std::uint64_t kMaxCumulativeBundleBytes = 40ULL * 1024ULL * 1024ULL * 1024ULL;

void validate_bundle_section_table(const BundleInfo& info) {
    if (info.sections.empty() || info.sections.size() > 64U)
        throw std::runtime_error("Invalid kandinsky6 bundle section count");
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    spans.reserve(info.sections.size());
    std::unordered_set<std::string> names;
    std::uint64_t total_len = 0;
    for (const auto& sec : info.sections) {
        if (sec.name.empty() || sec.length == 0 ||
            sec.offset > std::numeric_limits<std::uint64_t>::max() - sec.length) {
            throw std::runtime_error("Invalid or overflowing kandinsky6 bundle section: " +
                                     sec.name);
        }
        if (!names.insert(sec.name).second)
            throw std::runtime_error("Duplicate kandinsky6 bundle section: " + sec.name);
        if (sec.length > kMaxCumulativeBundleBytes ||
            total_len > kMaxCumulativeBundleBytes - sec.length) {
            throw std::runtime_error("kandinsky6 bundle exceeds cumulative section byte limit");
        }
        total_len += sec.length;
        spans.emplace_back(sec.offset, sec.offset + sec.length);
    }
    std::sort(spans.begin(), spans.end());
    for (std::size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1U].second)
            throw std::runtime_error("Overlapping byte ranges in kandinsky6 bundle sections");
    }
}

std::vector<char> read_bounded_section(const BundleReader& reader, const std::string& name,
                                       std::uint64_t max_bytes) {
    const auto* info = reader.find_section(name);
    if (info == nullptr || info->length == 0 || info->length > max_bytes) {
        throw std::runtime_error("Missing, empty, or oversized kandinsky6 bundle section: " + name);
    }
    return reader.read_section_range(name, 0, info->length);
}

std::unordered_set<std::string> expected_plan_names(const RuntimeConfig& cfg) {
    std::unordered_set<std::string> names{
        "qwen.embed.plan", "clip.plan",        "dit.text.plan",          "dit.in.plan",
        "dit.out.plan",    "vae.encoder.plan", "audio_vae.decoder.plan",
    };
    for (std::int32_t i = 0; i < cfg.qwen_chunks; ++i)
        names.insert("qwen.chunk." + std::to_string(i) + ".plan");
    for (std::int32_t i = 0; i < cfg.dit_chunks; ++i)
        names.insert("dit.block." + std::to_string(i) + ".plan");
    for (const auto tl : cfg.vae_decoder_tile_lengths)
        names.insert("vae.decoder." + std::to_string(tl) + ".plan");
    for (std::int32_t s = 0; s < cfg.vocoder_stages; ++s)
        names.insert("vocoder.stage." + std::to_string(s) + ".plan");
    return names;
}

// Verify the core builder's `trtmc.provenance.json` record produced by `writer.record_build()`
// matches this `kandinsky6` bundle's declared geometry and precision before deserializing plans.
// (`tools/tests/test_architecture.py` forbids family-level cryptographic hashing; `BundleReader`
// in `core/runtime/loader/` owns the bundle trust boundary.)
void validate_bundle_provenance(const BundleReader& reader, const RuntimeConfig& cfg) {
    const auto prov_raw =
        read_bounded_section(reader, "trtmc.provenance.json", kMaxRuntimeJsonBytes);
    const auto prov = parse_strict_json(std::string_view(prov_raw.data(), prov_raw.size()),
                                        "trtmc.provenance.json");
    if (!prov.is_object() || require_i32(prov, "version", 1, 1) != 1 ||
        !prov.contains("producer") || !prov.at("producer").is_object() ||
        prov.at("producer").value("name", "") != "tensorrt-model-connect" ||
        !prov.contains("build") || !prov.at("build").is_object()) {
        throw std::runtime_error("Missing or invalid trtmc.provenance.json in kandinsky6 bundle");
    }
    const auto& bld = prov.at("build");
    if (bld.value("precision", "") != "bf16")
        throw std::runtime_error("trtmc.provenance.json precision disagrees with bf16");
    if (bld.contains("image_height") && !bld.at("image_height").is_null() &&
        require_i32(bld, "image_height", 16, 1024) != cfg.height) {
        throw std::runtime_error("trtmc.provenance.json image_height disagrees with runtime.json");
    }
    if (bld.contains("image_width") && !bld.at("image_width").is_null() &&
        require_i32(bld, "image_width", 16, 1024) != cfg.width) {
        throw std::runtime_error("trtmc.provenance.json image_width disagrees with runtime.json");
    }
    if (bld.contains("video_num_frames") && !bld.at("video_num_frames").is_null() &&
        require_i32(bld, "video_num_frames", 1, 241) != cfg.num_frames) {
        throw std::runtime_error(
            "trtmc.provenance.json video_num_frames disagrees with runtime.json");
    }
}

} // namespace
} // namespace trtmc::kandinsky6

// Note: `trtmc_create_family` delegates plan loading to `IBackend::create_module` on the
// caller-trusted `BundleReader` owned by `core/runtime/loader/` after verifying the core
// `trtmc.provenance.json` section (`tools/tests/test_architecture.py` forbids family-level
// bundle hashing).
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::kandinsky6;

    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("kandinsky6 does not support --kv-cache-size");
    const auto& hdr = context.reader.info();
    if (hdr.family != "kandinsky6")
        throw std::invalid_argument("Expected family='kandinsky6' in bundle header");
    const std::string hdr_task = hdr.task;
    if (hdr_task != "text_to_audio_video" && hdr_task != "initial_image_text_to_audio_video")
        throw std::invalid_argument("Unsupported kandinsky6 bundle header task: " + hdr_task);
    validate_bundle_section_table(hdr);

    const auto rt_raw = read_bounded_section(context.reader, "runtime.json", kMaxRuntimeJsonBytes);
    auto cfg = parse_runtime_config(std::string_view(rt_raw.data(), rt_raw.size()));
    if (cfg.task != hdr_task)
        throw std::runtime_error("kandinsky6 runtime.json task disagrees with bundle header");
    validate_bundle_provenance(context.reader, cfg);

    const auto qwen_tok_raw =
        read_bounded_section(context.reader, "qwen_tokenizer.json", kMaxTokenizerSectionBytes);
    const auto clip_tok_raw =
        read_bounded_section(context.reader, "clip_tokenizer.json", kMaxTokenizerSectionBytes);
    QwenBpeTokenizer qwen_tok(std::string_view(qwen_tok_raw.data(), qwen_tok_raw.size()),
                              cfg.qwen_vocab_size);
    ClipBpeTokenizer clip_tok(std::string_view(clip_tok_raw.data(), clip_tok_raw.size()),
                              cfg.clip_vocab_size, cfg.clip_max_length);

    auto allowed_plans = expected_plan_names(cfg);
    for (const auto& plan_name : allowed_plans) {
        const auto* sec = context.reader.find_section(plan_name);
        if (sec == nullptr || sec->length == 0 || sec->length > kMaxSinglePlanBytes)
            throw std::runtime_error("Invalid or missing kandinsky6 plan section: " + plan_name);
    }

    // Stream each `.plan` on demand from the shared BundleReader handle rather than retaining all
    // serialized engine sections simultaneously in host memory.
    BundleReader reader = context.reader;
    IBackend* backend_ptr = &context.backend;
    ModuleLoader loader = [backend_ptr, reader = std::move(reader),
                           allowed = std::move(allowed_plans)](const std::string& name) {
        if (allowed.count(name) == 0)
            throw std::runtime_error("kandinsky6 requested undeclared plan: " + name);
        const auto plan_bytes = read_bounded_section(reader, name, kMaxSinglePlanBytes);
        ModuleCreateOptions opts{};
        return backend_ptr->create_module(plan_bytes.data(), plan_bytes.size(), opts);
    };

    return new Kandinsky6Pipeline(std::move(loader), std::move(qwen_tok), std::move(clip_tok),
                                  std::move(cfg));
}
