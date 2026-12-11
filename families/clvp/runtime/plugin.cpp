/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/clvp/runtime/bundle_json.h"
#include "families/clvp/runtime/engine_shape.h"
#include "families/clvp/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::clvp {
namespace {
std::vector<char> section(const BundleReader& reader, const char* name, std::uint64_t maximum) {
    const auto* info = reader.find_section(name);
    if (!info || info->length == 0 || info->length > maximum)
        throw std::runtime_error(std::string("CLVP invalid bundle section size: ") + name);
    return reader.read_section(name);
}

std::vector<float> voice(const BundleReader& reader, const char* name, std::size_t count) {
    const auto bytes = section(reader, name, count * sizeof(float));
    if (bytes.size() != count * sizeof(float))
        throw std::runtime_error(std::string("CLVP invalid voice section: ") + name);
    std::vector<float> data(count);
    std::memcpy(data.data(), bytes.data(), bytes.size());
    if (!std::all_of(data.begin(), data.end(), [](float sample) { return std::isfinite(sample); }))
        throw std::runtime_error("CLVP invalid voice asset");
    return data;
}

std::vector<DdimStep> load_schedule(const nlohmann::json& entries) {
    if (!entries.is_array() || entries.size() != 32)
        throw std::runtime_error("CLVP invalid DDIM schedule size");
    std::vector<DdimStep> schedule;
    std::int32_t last_step = 4000;
    double next_alpha = 0;
    for (const auto& entry : entries) {
        if (!entry.is_array() || entry.size() != 3)
            throw std::runtime_error("CLVP invalid DDIM schedule entry");
        auto step = static_cast<std::int32_t>(bundle_integer(entry[0], 3999));
        const auto alpha = bundle_alpha(entry[1]);
        const auto previous_alpha = bundle_alpha(entry[2]);
        if (step < 0 || step >= last_step ||
            !(0 < alpha && alpha < previous_alpha && previous_alpha <= 1) ||
            (!schedule.empty() && alpha != next_alpha))
            throw std::runtime_error("CLVP invalid DDIM schedule progression");
        last_step = step;
        next_alpha = previous_alpha;
        schedule.push_back({step, alpha, previous_alpha});
    }
    if (last_step != 0 || next_alpha != 1)
        throw std::runtime_error("CLVP invalid DDIM schedule endpoint");
    return schedule;
}

struct Input {
    std::string name;
    DType dtype;
    std::vector<std::int64_t> minimum, maximum;
};

struct Output {
    std::string name;
    std::vector<std::int64_t> shape;
};

void validate_engine(const ITrtModule& module, std::initializer_list<Input> inputs,
                     std::initializer_list<Output> outputs) {
    if (module.optimization_profile_count() != 1 || module.input_info().size() != inputs.size() ||
        module.output_info().size() != outputs.size())
        throw std::runtime_error("CLVP engine has an unexpected profile or tensor count");
    for (const auto& input : inputs) {
        if (!module.has_input(input.name) || module.tensor_dtype(input.name) != input.dtype)
            throw std::runtime_error("CLVP unexpected engine input: " + input.name);
        if (input.minimum == input.maximum) {
            if (module.tensor_shape(input.name) != input.minimum)
                throw std::runtime_error("CLVP unexpected static input shape: " + input.name);
        } else if (module.input_profile_shape(input.name, 0, ProfileShapeSelector::kMin) !=
                       input.minimum ||
                   module.input_profile_shape(input.name, 0, ProfileShapeSelector::kMax) !=
                       input.maximum) {
            throw std::runtime_error("CLVP unexpected input profile: " + input.name);
        }
    }
    for (const auto& output : outputs) {
        if (!module.has_output(output.name) || !module.device_ptr(output.name) ||
            module.tensor_dtype(output.name) != DType::kFloat32 ||
            !matches_engine_shape(module.tensor_shape(output.name), output.shape))
            throw std::runtime_error("CLVP unexpected engine output: " + output.name);
    }
}

void validate_decoder_sequence_axis(ITrtModule& decoder) {
    std::int32_t text[] = {255, 14, 0, 0};
    std::int32_t start[] = {8192, 83};
    float voice[1024] = {};
    for (std::int64_t length : {1, 2}) {
        const auto result = decoder.forward({
            {"text", {text, {1, 4}, DType::kInt32}},
            {"speech", {start, {1, length}, DType::kInt32}},
            {"voice", {voice, {1, 1, 1024}, DType::kFloat32}},
        });
        const auto found = result.find("latents");
        if (found == result.end() || !found->second.data ||
            found->second.shape != std::vector<std::int64_t>{1, length, 1024})
            throw std::runtime_error("CLVP decoder latents do not follow speech length");
    }
}
} // namespace
} // namespace trtmc::clvp

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::clvp;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("clvp does not support --kv-cache-size");
    if (context.reader.info().task != "text_to_speech")
        throw std::invalid_argument("CLVP requires text_to_speech");
    const auto metadata = section(context.reader, "runtime.json", 8192);
    const auto config = parse_bundle_json(std::string_view(metadata.data(), metadata.size()));
    const auto max_text = bundle_integer(config.at("max_text"), 160);
    const auto max_codes = bundle_integer(config.at("max_codes"), 256);
    if (max_text < 8 || max_codes != 256)
        throw std::runtime_error("CLVP invalid runtime geometry");
    const auto tokenizer = section(context.reader, "tokenizer.json", 65536);
    Assets assets{
        Tokenizer(std::string_view(tokenizer.data(), tokenizer.size())),
        voice(context.reader, "voice.bin", 1024),
        voice(context.reader, "diffusion_voice.bin", 2048),
        load_schedule(config.at("ddim")),
        static_cast<std::size_t>(max_text),
        static_cast<std::size_t>(max_codes),
    };
    auto load = [&](const char* name, std::initializer_list<Input> inputs,
                    std::initializer_list<Output> outputs) {
        const auto plan = section(context.reader, name, 3ULL << 30);
        auto module = context.backend.create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error(std::string("CLVP cannot load engine: ") + name);
        validate_engine(*module, inputs, outputs);
        module->set_timing_label(name);
        return module;
    };
    const auto text = static_cast<std::int64_t>(max_text);
    const auto codes = static_cast<std::int64_t>(max_codes);
    const auto mel_size = (codes * 4 * 24000) / 22050;
    constexpr auto f32 = DType::kFloat32;
    constexpr auto i32 = DType::kInt32;
    const Input speech{"speech", i32, {1, 1}, {1, codes + 1}};
    const Input mel{"mel", f32, {1, 100, 4}, {1, 100, mel_size}};
    Engines engines{
        load("decoder.plan",
             {{"text", i32, {1, 4}, {1, text + 3}},
              speech,
              {"voice", f32, {1, 1, 1024}, {1, 1, 1024}}},
             {{"logits", {1, 8194}}, {"latents", {1, -1, 1024}}}),
        load("scorer.plan", {{"text", i32, {1, 2}, {1, text + 1}}, speech}, {{"score", {1}}}),
        load("conditioner.plan",
             {{"latents", f32, {1, 1, 1024}, {1, codes, 1024}},
              {"voice", f32, {1, 2048}, {1, 2048}},
              mel},
             {{"aligned", {1, 1024, -1}}, {"unconditional", {1, 1024, -1}}}),
        load("denoiser.plan",
             {mel, {"step", i32, {1}, {1}}, {"aligned", f32, {1, 1024, 4}, {1, 1024, mel_size}}},
             {{"epsilon", {1, 100, -1}}}),
        load("vocoder.plan", {mel, {"noise", f32, {1, 64, 14}, {1, 64, mel_size + 10}}},
             {{"pcm", {1, 1, -1}}}),
    };
    validate_decoder_sequence_axis(*engines.decoder);
    return new Pipeline(std::move(engines), std::move(assets));
}
