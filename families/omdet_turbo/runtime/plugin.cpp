/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/omdet_turbo/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::omdet_turbo {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("omdet_turbo bundle section missing or empty: ") +
                                 name);
    return bundle.read_section(name);
}

std::int32_t positive_i32(const nlohmann::json& obj, const char* name) {
    const auto& value = obj.at(name);
    if (!value.is_number_unsigned())
        throw std::runtime_error(std::string("Invalid OmDet-Turbo integer field: ") + name);
    const auto raw = value.get<std::uint64_t>();
    if (raw == 0 || raw > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max()))
        throw std::runtime_error(std::string("OmDet-Turbo integer field out of range: ") + name);
    return static_cast<std::int32_t>(raw);
}

float finite_f32(const nlohmann::json& value, const char* name) {
    if (!value.is_number())
        throw std::runtime_error(std::string("Invalid OmDet-Turbo number field: ") + name);
    const double number = value.get<double>();
    if (!std::isfinite(number) ||
        std::abs(number) > static_cast<double>(std::numeric_limits<float>::max()))
        throw std::runtime_error(std::string("OmDet-Turbo float field out of FP32 range: ") + name);
    return static_cast<float>(number);
}

std::array<float, 3> f32_triple(const nlohmann::json& obj, const char* name) {
    const auto& arr = obj.at(name);
    if (!arr.is_array() || arr.size() != 3)
        throw std::runtime_error(std::string("Invalid OmDet-Turbo RGB array: ") + name);
    return {finite_f32(arr[0], name), finite_f32(arr[1], name), finite_f32(arr[2], name)};
}

struct UniqueKeySax : nlohmann::json::json_sax_t {
    std::vector<std::unordered_set<std::string>> scopes;
    bool has_duplicate{false};
    bool has_parse_error{false};

    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t, const string_t&) override { return true; }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_object(std::size_t) override {
        scopes.emplace_back();
        return true;
    }
    bool key(string_t& val) override {
        if (!scopes.empty() && !scopes.back().insert(val).second) {
            has_duplicate = true;
            return false;
        }
        return true;
    }
    bool end_object() override {
        if (!scopes.empty())
            scopes.pop_back();
        return true;
    }
    bool start_array(std::size_t) override { return true; }
    bool end_array() override { return true; }
    bool parse_error(std::size_t, const std::string&, const nlohmann::json::exception&) override {
        has_parse_error = true;
        return false;
    }
};

RuntimeConfig parse_config(const std::vector<char>& data) {
    UniqueKeySax sax;
    nlohmann::json::sax_parse(data.begin(), data.end(), &sax);
    if (sax.has_duplicate)
        throw std::runtime_error("Duplicate JSON key in omdet_turbo runtime.json");
    if (sax.has_parse_error)
        throw std::runtime_error("Malformed JSON in omdet_turbo runtime.json");
    const auto json = nlohmann::json::parse(data.begin(), data.end());
    if (!json.is_object())
        throw std::runtime_error("omdet_turbo runtime.json must be a JSON object");
    RuntimeConfig cfg;
    cfg.preprocess.input_image_h = positive_i32(json, "input_image_h");
    cfg.preprocess.input_image_w = positive_i32(json, "input_image_w");
    cfg.preprocess.image_mean = f32_triple(json, "image_mean");
    cfg.preprocess.image_std = f32_triple(json, "image_std");
    cfg.preprocess.pixel_scale = finite_f32(json.at("pixel_scale"), "pixel_scale");
    cfg.vocab_size = positive_i32(json, "vocab_size");
    cfg.max_text_len = positive_i32(json, "max_text_len");
    cfg.text_hidden_size = positive_i32(json, "text_hidden_size");
    cfg.class_embed_dim = positive_i32(json, "class_embed_dim");
    cfg.num_queries = positive_i32(json, "num_queries");
    cfg.max_classes = positive_i32(json, "max_classes");
    cfg.max_text_batch = positive_i32(json, "max_text_batch");
    cfg.score_threshold = finite_f32(json.at("score_threshold"), "score_threshold");
    cfg.nms_threshold = finite_f32(json.at("nms_threshold"), "nms_threshold");

    if (cfg.preprocess.input_image_h != cfg.preprocess.input_image_w ||
        cfg.preprocess.input_image_h % 32 != 0 || cfg.preprocess.pixel_scale <= 0.0F ||
        cfg.vocab_size > (1 << 20) || cfg.max_text_len < 2 || cfg.max_text_len > 4096 ||
        cfg.num_queries > 3840 || cfg.text_hidden_size != cfg.class_embed_dim ||
        cfg.score_threshold < 0.0F || cfg.score_threshold > 1.0F || cfg.nms_threshold < 0.0F ||
        cfg.nms_threshold > 1.0F) {
        throw std::runtime_error("omdet_turbo runtime.json violates runtime contract");
    }
    for (std::size_t c = 0; c < 3; ++c) {
        const float std_val = cfg.preprocess.image_std[c];
        const float mean_val = cfg.preprocess.image_mean[c];
        const float lo = (0.0F * cfg.preprocess.pixel_scale - mean_val) / std_val;
        const float hi = (1.0F * cfg.preprocess.pixel_scale - mean_val) / std_val;
        if (std_val <= 0.0F || !std::isfinite(lo) || !std::isfinite(hi))
            throw std::runtime_error("omdet_turbo image normalization is not finite in FP32");
    }
    return cfg;
}

void validate_text_engine(const ITrtModule& engine, const RuntimeConfig& cfg) {
    if (engine.input_info().size() != 2 || engine.output_info().size() != 2)
        throw std::runtime_error("Invalid omdet_turbo text_encoder binding count");
    if (engine.optimization_profile_count() < 1)
        throw std::runtime_error("omdet_turbo text_encoder requires an optimization profile");
    const auto check_dyn_input = [&](const char* name, DType dtype,
                                     const std::vector<std::int64_t>& min_shape,
                                     const std::vector<std::int64_t>& max_shape) {
        if (!engine.has_input(name) || !engine.input_is_dynamic(name) ||
            engine.tensor_dtype(name) != dtype ||
            engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin) != min_shape ||
            engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax) != max_shape) {
            throw std::runtime_error(std::string("Invalid omdet_turbo text_encoder input: ") +
                                     name);
        }
    };
    const auto check_output = [&](const char* name, DType dtype,
                                  const std::vector<std::int64_t>& max_shape) {
        if (!engine.has_output(name) || engine.tensor_dtype(name) != dtype ||
            engine.tensor_shape(name) != max_shape) {
            throw std::runtime_error(std::string("Invalid omdet_turbo text_encoder output: ") +
                                     name);
        }
    };
    check_dyn_input("input_ids", DType::kInt32, {1, cfg.max_text_len},
                    {cfg.max_text_batch, cfg.max_text_len});
    check_dyn_input("eos_flat_indices", DType::kInt32, {1}, {cfg.max_text_batch});
    check_output("last_hidden_state", DType::kFloat32,
                 {cfg.max_text_batch, cfg.max_text_len, cfg.text_hidden_size});
    check_output("class_embeddings", DType::kFloat32, {cfg.max_text_batch, cfg.class_embed_dim});
}

void validate_detector_engine(const ITrtModule& engine, const RuntimeConfig& cfg) {
    if (engine.input_info().size() != 4 || engine.output_info().size() != 2)
        throw std::runtime_error("Invalid omdet_turbo detector binding count");
    if (engine.optimization_profile_count() < 1)
        throw std::runtime_error("omdet_turbo detector requires an optimization profile");
    const auto check_static_input = [&](const char* name, DType dtype,
                                        const std::vector<std::int64_t>& shape) {
        if (!engine.has_input(name) || engine.input_is_dynamic(name) ||
            engine.tensor_dtype(name) != dtype || engine.tensor_shape(name) != shape) {
            throw std::runtime_error(std::string("Invalid omdet_turbo detector input: ") + name);
        }
    };
    const auto check_output = [&](const char* name, DType dtype,
                                  const std::vector<std::int64_t>& max_shape) {
        if (!engine.has_output(name) || engine.tensor_dtype(name) != dtype ||
            engine.tensor_shape(name) != max_shape) {
            throw std::runtime_error(std::string("Invalid omdet_turbo detector output: ") + name);
        }
    };
    const std::int64_t fusion_len =
        static_cast<std::int64_t>(cfg.num_queries) + static_cast<std::int64_t>(cfg.max_text_len);
    check_static_input("pixel_values", DType::kFloat32,
                       {1, 3, cfg.preprocess.input_image_h, cfg.preprocess.input_image_w});
    check_static_input("task_features", DType::kFloat32,
                       {1, cfg.max_text_len, cfg.text_hidden_size});
    check_static_input("task_attn_bias", DType::kFloat32, {1, 1, 1, fusion_len});
    if (!engine.has_input("class_features") || !engine.input_is_dynamic("class_features") ||
        engine.tensor_dtype("class_features") != DType::kFloat32 ||
        engine.input_profile_shape("class_features", 0, ProfileShapeSelector::kMin) !=
            std::vector<std::int64_t>({1, 1, cfg.class_embed_dim}) ||
        engine.input_profile_shape("class_features", 0, ProfileShapeSelector::kMax) !=
            std::vector<std::int64_t>({1, cfg.max_classes, cfg.class_embed_dim})) {
        throw std::runtime_error("Invalid omdet_turbo detector class_features binding");
    }
    check_output("decoder_class_logits", DType::kFloat32, {1, cfg.num_queries, cfg.max_classes});
    check_output("decoder_coord_logits", DType::kFloat32, {1, cfg.num_queries, 4});
}

std::unique_ptr<ITrtModule> load_engine(IBackend& backend, const std::vector<char>& plan,
                                        const char* name) {
    ModuleCreateOptions options{};
    auto engine = backend.create_module(plan.data(), plan.size(), options);
    if (!engine || !engine->ok())
        throw std::runtime_error(std::string("omdet_turbo engine failed to load: ") + name);
    return engine;
}

} // namespace
} // namespace trtmc::omdet_turbo

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("omdet_turbo does not support --kv-cache-size");
    const auto cfg_bytes = trtmc::omdet_turbo::require_section(context.reader, "runtime.json");
    const auto tok_bytes = trtmc::omdet_turbo::require_section(context.reader, "tokenizer.json");
    const auto text_plan = trtmc::omdet_turbo::require_section(context.reader, "text_encoder.plan");
    const auto det_plan = trtmc::omdet_turbo::require_section(context.reader, "detector.plan");

    auto cfg = trtmc::omdet_turbo::parse_config(cfg_bytes);
    auto tokenizer = std::make_unique<trtmc::omdet_turbo::ClipBpeTokenizer>(
        std::string_view(tok_bytes.data(), tok_bytes.size()));
    if (tokenizer->max_length() != cfg.max_text_len)
        throw std::runtime_error("omdet_turbo tokenizer max_length disagrees with runtime.json");
    if (tokenizer->vocab_size() != cfg.vocab_size)
        throw std::runtime_error("omdet_turbo tokenizer vocab_size disagrees with runtime.json");

    auto text_engine = trtmc::omdet_turbo::load_engine(context.backend, text_plan, "text_encoder");
    trtmc::omdet_turbo::validate_text_engine(*text_engine, cfg);

    auto det_engine = trtmc::omdet_turbo::load_engine(context.backend, det_plan, "detector");
    trtmc::omdet_turbo::validate_detector_engine(*det_engine, cfg);

    return new trtmc::omdet_turbo::OmDetTurboPipeline(std::move(text_engine), std::move(det_engine),
                                                      std::move(tokenizer), std::move(cfg));
}
