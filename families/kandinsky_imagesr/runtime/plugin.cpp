/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky_imagesr/runtime/config.h"
#include "families/kandinsky_imagesr/runtime/pipeline.h"
#include "trtmc/internal/image.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::kandinsky_imagesr {
namespace {

constexpr std::size_t kMaxRuntimeJsonBytes = 1U << 20;
constexpr std::size_t kMaxSinglePlanBytes = 4ULL << 30;
constexpr std::size_t kMaxTotalSectionBytes = 16ULL << 30;
constexpr std::size_t kMaxSectionCount = 128;

void validate_bundle_section_table(const BundleInfo& info) {
    if (info.sections.empty() || info.sections.size() > kMaxSectionCount)
        throw std::runtime_error("kandinsky_imagesr invalid bundle section count");
    std::vector<std::pair<std::uint64_t, std::uint64_t>> spans;
    spans.reserve(info.sections.size());
    std::unordered_set<std::string> names;
    std::uint64_t total_len = 0;
    for (const auto& sec : info.sections) {
        if (sec.name.empty() || sec.length == 0 ||
            sec.offset > std::numeric_limits<std::uint64_t>::max() - sec.length) {
            throw std::runtime_error("kandinsky_imagesr invalid bundle section: " + sec.name);
        }
        if (!names.insert(sec.name).second)
            throw std::runtime_error("kandinsky_imagesr duplicate bundle section: " + sec.name);
        if (sec.length > kMaxTotalSectionBytes || total_len > kMaxTotalSectionBytes - sec.length) {
            throw std::runtime_error("kandinsky_imagesr bundle exceeds cumulative section limit");
        }
        total_len += sec.length;
        spans.emplace_back(sec.offset, sec.offset + sec.length);
    }
    std::sort(spans.begin(), spans.end());
    for (std::size_t i = 1; i < spans.size(); ++i) {
        if (spans[i].first < spans[i - 1U].second)
            throw std::runtime_error("kandinsky_imagesr overlapping bundle section ranges");
    }
}

std::vector<char> require_section(const BundleReader& bundle, const std::string& name,
                                  std::size_t max_bytes, std::size_t& total_bytes) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("kandinsky_imagesr bundle requires section " + name);
    if (section->length > max_bytes)
        throw std::runtime_error("kandinsky_imagesr section exceeds size limit: " + name);
    if (total_bytes > kMaxTotalSectionBytes - section->length)
        throw std::runtime_error("kandinsky_imagesr bundle exceeds cumulative section limit");
    total_bytes += section->length;
    return bundle.read_section(name);
}

std::unique_ptr<ITrtModule> load_plan(IBackend& backend, const BundleReader& bundle,
                                      const std::string& name, cudaStream_t shared_stream,
                                      std::size_t& total_bytes) {
    const auto plan = require_section(bundle, name, kMaxSinglePlanBytes, total_bytes);
    ModuleCreateOptions opts;
    opts.stream = shared_stream;
    auto mod = backend.create_module(plan.data(), plan.size(), opts);
    if (!mod || !mod->ok())
        throw std::runtime_error("kandinsky_imagesr failed to load engine " + name);
    mod->set_timing_label(name);
    return mod;
}

} // namespace
} // namespace trtmc::kandinsky_imagesr

// `core/runtime/loader/` owns the `BundleReader` trust boundary; this plugin verifies the bundle
// header, section table, `runtime.json`, and core `trtmc.provenance.json` before delegating plan
// loading to `IBackend::create_module` (`tools/tests/test_architecture.py` forbids family-level
// bundle hashing).
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::kandinsky_imagesr;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("kandinsky_imagesr does not support --kv-cache-size");
    const auto& hdr = context.reader.info();
    if (hdr.family != "kandinsky_imagesr")
        throw std::invalid_argument("kandinsky_imagesr requires family kandinsky_imagesr");
    if (hdr.task != internal::IImagesTextToImageEdit::kTask)
        throw std::invalid_argument("kandinsky_imagesr requires task images_text_to_image_edit");
    validate_bundle_section_table(hdr);

    std::size_t total_bytes = 0;
    const auto raw_cfg =
        require_section(context.reader, "runtime.json", kMaxRuntimeJsonBytes, total_bytes);
    const auto cfg = parse_runtime_config(std::string_view(raw_cfg.data(), raw_cfg.size()));
    const auto raw_prov =
        require_section(context.reader, "trtmc.provenance.json", kMaxRuntimeJsonBytes, total_bytes);
    validate_provenance_json(std::string_view(raw_prov.data(), raw_prov.size()), cfg);

    auto vae_encoder =
        load_plan(context.backend, context.reader, "vae_encoder.plan", nullptr, total_bytes);
    cudaStream_t shared_stream = vae_encoder->stream();

    std::vector<std::unique_ptr<ITrtModule>> dit_chunks;
    dit_chunks.reserve(static_cast<std::size_t>(cfg.num_dit_chunks));
    for (std::int32_t i = 0; i < cfg.num_dit_chunks; ++i) {
        dit_chunks.push_back(load_plan(context.backend, context.reader,
                                       "dit_chunk_" + std::to_string(i) + ".plan", shared_stream,
                                       total_bytes));
    }

    auto vae_decoder =
        load_plan(context.backend, context.reader, "vae_decoder.plan", shared_stream, total_bytes);

    return new Pipeline(cfg, std::move(vae_encoder), std::move(dit_chunks), std::move(vae_decoder));
}
