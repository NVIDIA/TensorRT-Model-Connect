/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/pocket_tts/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>

namespace trtmc::pocket_tts {
namespace {

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* info = reader.find_section(name);
    if (!info || info->length == 0)
        throw std::runtime_error(std::string("Pocket TTS missing bundle section: ") + name);
    return reader.read_section(name);
}

std::vector<float> floats(const BundleReader& reader, const char* name, std::size_t count) {
    const std::uint32_t endian_marker = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian_marker) != 1)
        throw std::runtime_error("Pocket TTS bundles require a little-endian host");
    const auto* info = reader.find_section(name);
    if (!info || info->length != count * sizeof(float))
        throw std::runtime_error(std::string("Pocket TTS invalid bundle asset: ") + name);
    const auto bytes = reader.read_section(name);
    std::vector<float> values(count);
    std::memcpy(values.data(), bytes.data(), bytes.size());
    if (!std::all_of(values.begin(), values.end(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error(std::string("Pocket TTS nonfinite bundle asset: ") + name);
    return values;
}

using Shape = std::vector<std::int64_t>;
using Binding = std::pair<std::string, Shape>;

void check_bindings(const std::vector<TensorInfo>& actual,
                    std::initializer_list<Binding> expected) {
    if (actual.size() != expected.size())
        throw std::runtime_error("Pocket TTS unexpected number of engine bindings");
    for (const auto& [name, shape] : expected) {
        const auto found =
            std::find_if(actual.begin(), actual.end(),
                         [&](const TensorInfo& tensor) { return tensor.name == name; });
        if (found == actual.end() || found->dtype != DType::kFloat32 ||
            !std::equal(found->shape.begin(), found->shape.end(), shape.begin(), shape.end(),
                        [](auto actual, auto expected) {
                            return expected == -1 ? actual == -1 || actual > 0 : actual == expected;
                        }))
            throw std::runtime_error("Pocket TTS invalid engine binding: " + name);
    }
}

void check_profile(const ITrtModule& module, const char* name, const Shape& minimum,
                   const Shape& maximum) {
    if (!module.input_is_dynamic(name) || module.optimization_profile_count() != 1 ||
        module.input_profile_shape(name, 0, ProfileShapeSelector::kMin) != minimum ||
        module.input_profile_shape(name, 0, ProfileShapeSelector::kMax) != maximum)
        throw std::runtime_error(std::string("Pocket TTS invalid engine profile: ") + name);
}

} // namespace
} // namespace trtmc::pocket_tts

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::pocket_tts;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("pocket_tts does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_speech")
        throw std::invalid_argument("Pocket TTS requires text_to_speech");
    const auto data = section(context.reader, "runtime.json");
    const auto [maximum, frames] = parse_geometry(std::string_view(data.data(), data.size()));

    Assets assets{
        floats(context.reader, "text.embed", (kVocabulary + 1) * kWidth),
        floats(context.reader, "voice.embed", kVoiceFrames * kWidth),
        floats(context.reader, "bos.embed", kWidth),
        maximum,
        frames,
    };
    const auto load = [&](const char* name) {
        const auto plan = section(context.reader, name);
        auto module = context.backend.create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error(std::string("Pocket TTS could not load engine: ") + name);
        module->set_timing_label(name);
        return module;
    };

    auto backbone = load("backbone.plan");
    check_bindings(backbone->input_info(), {{"embeddings", {1, -1, kWidth}}});
    check_bindings(backbone->output_info(), {{"condition", {1, kWidth}}, {"eos", {1, 1}}});
    check_profile(*backbone, "embeddings", {1, 127, kWidth}, {1, maximum, kWidth});
    auto flow = load("flow.plan");
    check_bindings(flow->input_info(), {{"noise", {1, kLatentWidth}}, {"condition", {1, kWidth}}});
    check_bindings(flow->output_info(),
                   {{"latent", {1, kLatentWidth}}, {"next_embedding", {1, kWidth}}});
    auto codec = load("codec.plan");
    check_bindings(codec->input_info(), {{"latents", {1, -1, kLatentWidth}}});
    check_bindings(codec->output_info(), {{"pcm", {1, 1, -1}}});
    check_profile(*codec, "latents", {1, 1, kLatentWidth}, {1, frames, kLatentWidth});
    const auto tokenizer = section(context.reader, "tokenizer.model");
    return new Pipeline(std::move(backbone), std::move(flow), std::move(codec), std::move(assets),
                        std::string(tokenizer.begin(), tokenizer.end()));
}
