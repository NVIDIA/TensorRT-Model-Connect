/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/bridgetower/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::bridgetower {
namespace {

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0) {
        throw std::runtime_error("bridgetower bundle section is missing or empty: " +
                                 std::string(name));
    }
    return bundle.read_section(name);
}

std::int32_t positive_int(const nlohmann::json& json, const char* name) {
    const auto& value = json.at(name);
    if (!value.is_number_unsigned()) {
        throw std::runtime_error(std::string("bridgetower runtime.json ") + name +
                                 " must be a non-negative integer");
    }
    const auto raw = value.get<std::uint64_t>();
    if (raw == 0 || raw > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::runtime_error(std::string("bridgetower runtime.json ") + name +
                                 " is out of range");
    }
    return static_cast<std::int32_t>(raw);
}

std::int32_t non_negative_int(const nlohmann::json& json, const char* name) {
    const auto& value = json.at(name);
    if (!value.is_number_unsigned()) {
        throw std::runtime_error(std::string("bridgetower runtime.json ") + name +
                                 " must be a non-negative integer");
    }
    const auto raw = value.get<std::uint64_t>();
    if (raw > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::runtime_error(std::string("bridgetower runtime.json ") + name +
                                 " is out of range");
    }
    return static_cast<std::int32_t>(raw);
}

bool require_bool(const nlohmann::json& json, const char* name) {
    const auto& value = json.at(name);
    if (!value.is_boolean()) {
        throw std::runtime_error(std::string("bridgetower runtime.json ") + name +
                                 " must be a boolean");
    }
    return value.get<bool>();
}

float require_float(const nlohmann::json& json, const char* name, bool positive) {
    const auto& value = json.at(name);
    if (!value.is_number() || value.is_boolean()) {
        throw std::runtime_error(std::string("bridgetower runtime.json ") + name +
                                 " must be a number");
    }
    const double raw = value.get<double>();
    if (!std::isfinite(raw) || (positive && raw <= 0.0) ||
        std::abs(raw) > static_cast<double>(std::numeric_limits<float>::max())) {
        throw std::runtime_error(std::string("bridgetower runtime.json ") + name +
                                 " is invalid in float32");
    }
    return static_cast<float>(raw);
}

std::array<float, 3> require_rgb(const nlohmann::json& json, const char* name, bool positive) {
    const auto& arr = json.at(name);
    if (!arr.is_array() || arr.size() != 3) {
        throw std::runtime_error(std::string("bridgetower runtime.json ") + name +
                                 " must be a 3-element array");
    }
    std::array<float, 3> out{};
    for (std::size_t i = 0; i < 3; ++i) {
        if (!arr[i].is_number() || arr[i].is_boolean()) {
            throw std::runtime_error(std::string("bridgetower runtime.json ") + name +
                                     " element must be a number");
        }
        const double raw = arr[i].get<double>();
        if (!std::isfinite(raw) || (positive && raw <= 0.0) ||
            std::abs(raw) > static_cast<double>(std::numeric_limits<float>::max())) {
            throw std::runtime_error(std::string("bridgetower runtime.json ") + name +
                                     " element is invalid in float32");
        }
        out[i] = static_cast<float>(raw);
    }
    return out;
}

nlohmann::json parse_without_duplicates(const std::vector<char>& data) {
    std::vector<std::set<std::string>> keys_by_depth;
    const auto callback = [&keys_by_depth](int depth, nlohmann::json::parse_event_t event,
                                           nlohmann::json& parsed) {
        const auto level = static_cast<std::size_t>(depth);
        if (event == nlohmann::json::parse_event_t::object_start) {
            if (keys_by_depth.size() <= level) {
                keys_by_depth.resize(level + 1);
            }
            keys_by_depth[level].clear();
        } else if (event == nlohmann::json::parse_event_t::key) {
            const std::size_t owner = level == 0 ? 0 : level - 1;
            if (keys_by_depth.size() <= owner) {
                keys_by_depth.resize(owner + 1);
            }
            if (!keys_by_depth[owner].insert(parsed.get<std::string>()).second) {
                throw std::runtime_error("bridgetower runtime.json duplicates key " +
                                         parsed.get<std::string>());
            }
        }
        return true;
    };
    return nlohmann::json::parse(data.begin(), data.end(), callback);
}

RuntimeConfig parse_config(const std::vector<char>& data) {
    const auto json = parse_without_duplicates(data);
    RuntimeConfig cfg;
    cfg.hidden_size = positive_int(json, "hidden_size");
    cfg.num_cross_layers = positive_int(json, "num_cross_layers");
    cfg.num_image_tokens = positive_int(json, "num_image_tokens");
    cfg.contrastive_hidden_size = positive_int(json, "contrastive_hidden_size");
    cfg.max_sequence_length = positive_int(json, "max_sequence_length");
    cfg.vocab_size = positive_int(json, "vocab_size");
    cfg.pad_token_id = non_negative_int(json, "pad_token_id");
    cfg.bos_token_id = non_negative_int(json, "bos_token_id");
    cfg.eos_token_id = non_negative_int(json, "eos_token_id");
    cfg.has_itc_heads = require_bool(json, "has_itc_heads");
    cfg.has_itm_head = require_bool(json, "has_itm_head");
    cfg.preprocess.shortest_edge = positive_int(json, "shortest_edge");
    cfg.preprocess.crop_size = positive_int(json, "crop_size");
    cfg.preprocess.size_divisor = positive_int(json, "size_divisor");
    cfg.preprocess.resample = positive_int(json, "resample");
    cfg.preprocess.rescale_factor = require_float(json, "rescale_factor", true);
    cfg.preprocess.image_mean = require_rgb(json, "image_mean", false);
    cfg.preprocess.image_std = require_rgb(json, "image_std", true);

    if (cfg.max_sequence_length < 2) {
        throw std::runtime_error("bridgetower runtime.json max_sequence_length must be >= 2");
    }
    if (!cfg.has_itc_heads && !cfg.has_itm_head) {
        throw std::runtime_error("bridgetower bundle declares neither ITC nor ITM heads");
    }
    if (cfg.preprocess.resample != 3) {
        throw std::runtime_error("bridgetower runtime.json requires bicubic resample (3)");
    }
    if (cfg.preprocess.shortest_edge < cfg.preprocess.size_divisor) {
        throw std::runtime_error("bridgetower runtime.json shortest_edge < size_divisor");
    }
    if (cfg.pad_token_id >= cfg.vocab_size || cfg.bos_token_id >= cfg.vocab_size ||
        cfg.eos_token_id >= cfg.vocab_size) {
        throw std::runtime_error("bridgetower runtime.json token ID exceeds vocab_size");
    }
    const float brightest = 255.0F * cfg.preprocess.rescale_factor;
    if (!std::isfinite(brightest) || brightest <= 0.0F) {
        throw std::runtime_error("bridgetower runtime.json rescale_factor is invalid");
    }
    for (std::size_t c = 0; c < 3; ++c) {
        if (!std::isfinite(1.0F / cfg.preprocess.image_std[c]) ||
            !std::isfinite((0.0F - cfg.preprocess.image_mean[c]) / cfg.preprocess.image_std[c]) ||
            !std::isfinite((brightest - cfg.preprocess.image_mean[c]) /
                           cfg.preprocess.image_std[c])) {
            throw std::runtime_error("bridgetower runtime.json normalization overflows float32");
        }
    }
    return cfg;
}

struct BindingContract {
    const char* name;
    DType dtype;
    std::vector<std::int64_t> shape;
};

void require_bindings(const ITrtModule& engine, const char* what,
                      const std::vector<BindingContract>& inputs,
                      const std::vector<BindingContract>& outputs, std::int64_t max_seq_len,
                      const char* dynamic_ref_input = nullptr) {
    std::int64_t ref_opt_seq = -1;
    std::int64_t ref_max_seq = -1;
    if (dynamic_ref_input != nullptr) {
        if (engine.optimization_profile_count() < 1) {
            throw std::runtime_error(std::string("bridgetower ") + what +
                                     " engine lacks an optimization profile");
        }
        const auto ref_opt =
            engine.input_profile_shape(dynamic_ref_input, 0, ProfileShapeSelector::kOpt);
        const auto ref_max =
            engine.input_profile_shape(dynamic_ref_input, 0, ProfileShapeSelector::kMax);
        if (ref_opt.size() < 2 || ref_opt[1] < 1 || ref_max.size() < 2 ||
            ref_max[1] < max_seq_len) {
            throw std::runtime_error(std::string("bridgetower ") + what +
                                     " engine has invalid dynamic profile shapes");
        }
        ref_opt_seq = ref_opt[1];
        ref_max_seq = ref_max[1];
    }
    const auto check = [what, &engine, max_seq_len, ref_opt_seq,
                        ref_max_seq](const std::vector<TensorInfo>& actual,
                                     const std::vector<BindingContract>& expected, const char* side,
                                     bool is_input) {
        if (actual.size() != expected.size()) {
            throw std::runtime_error(std::string("bridgetower ") + what + " engine declares " +
                                     std::to_string(actual.size()) + " " + side + "s, expected " +
                                     std::to_string(expected.size()));
        }
        for (const auto& contract : expected) {
            const auto found =
                std::find_if(actual.begin(), actual.end(), [&contract](const TensorInfo& info) {
                    return info.name == contract.name;
                });
            if (found == actual.end()) {
                throw std::runtime_error(std::string("bridgetower ") + what + " engine lacks " +
                                         side + " " + contract.name);
            }
            if (found->dtype != contract.dtype) {
                throw std::runtime_error(std::string("bridgetower ") + what + " engine " + side +
                                         " " + contract.name + " has wrong dtype");
            }
            if (found->shape.size() != contract.shape.size()) {
                throw std::runtime_error(std::string("bridgetower ") + what + " engine " + side +
                                         " " + contract.name + " has wrong rank");
            }
            bool has_dynamic = false;
            for (std::size_t i = 0; i < contract.shape.size(); ++i) {
                if (contract.shape[i] < 0) {
                    has_dynamic = true;
                    const std::int64_t expected_dyn = is_input ? ref_opt_seq : ref_max_seq;
                    const bool valid_dyn = found->shape[i] == -1 ||
                                           (expected_dyn > 0 && found->shape[i] == expected_dyn);
                    if (!valid_dyn) {
                        throw std::runtime_error(
                            std::string("bridgetower ") + what + " engine " + side + " " +
                            contract.name + " dynamic dim does not match optimization profile");
                    }
                } else if (found->shape[i] != contract.shape[i]) {
                    throw std::runtime_error(std::string("bridgetower ") + what + " engine " +
                                             side + " " + contract.name + " has wrong shape");
                }
            }
            if (is_input && has_dynamic) {
                if (engine.optimization_profile_count() < 1) {
                    throw std::runtime_error(std::string("bridgetower ") + what +
                                             " engine lacks an optimization profile");
                }
                const auto min_s =
                    engine.input_profile_shape(contract.name, 0, ProfileShapeSelector::kMin);
                const auto opt_s =
                    engine.input_profile_shape(contract.name, 0, ProfileShapeSelector::kOpt);
                const auto max_s =
                    engine.input_profile_shape(contract.name, 0, ProfileShapeSelector::kMax);
                if (min_s.size() != contract.shape.size() ||
                    opt_s.size() != contract.shape.size() ||
                    max_s.size() != contract.shape.size()) {
                    throw std::runtime_error(std::string("bridgetower ") + what + " engine " +
                                             contract.name + " profile rank mismatch");
                }
                for (std::size_t i = 0; i < contract.shape.size(); ++i) {
                    if (contract.shape[i] < 0 && (min_s[i] > 1 || max_s[i] < max_seq_len ||
                                                  (ref_opt_seq > 0 && opt_s[i] != ref_opt_seq))) {
                        throw std::runtime_error(
                            std::string("bridgetower ") + what + " engine " + contract.name +
                            " profile does not cover [1, max_sequence_length]");
                    }
                }
            }
        }
    };
    check(engine.input_info(), inputs, "input", true);
    check(engine.output_info(), outputs, "output", false);
}

std::unique_ptr<ITrtModule>
load_engine(IBackend& backend, const std::vector<char>& plan, const char* what,
            const std::vector<BindingContract>& inputs, const std::vector<BindingContract>& outputs,
            std::int64_t max_seq_len, const char* dynamic_ref_input = nullptr) {
    ModuleCreateOptions options{};
    auto engine = backend.create_module(plan.data(), plan.size(), options);
    if (!engine || !engine->ok()) {
        throw std::runtime_error(std::string("bridgetower ") + what + " engine failed to load");
    }
    require_bindings(*engine, what, inputs, outputs, max_seq_len, dynamic_ref_input);
    return engine;
}

std::string require_task(const BundleReader& bundle, const RuntimeConfig& cfg) {
    const auto& task = bundle.info().task;
    if (task == internal::ITextImageToRelevance::kTask) {
        if (!cfg.has_itm_head) {
            throw std::runtime_error("bridgetower bundle task requires ITM head");
        }
        return task;
    }
    if (task == internal::IImageTextToEmbedding::kTask ||
        task == internal::IImageToEmbedding::kTask || task == internal::ITextToEmbedding::kTask) {
        if (!cfg.has_itc_heads) {
            throw std::runtime_error("bridgetower bundle task requires ITC heads");
        }
        return task;
    }
    throw std::runtime_error("bridgetower bundle declares unsupported task: " + task);
}

} // namespace
} // namespace trtmc::bridgetower

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0) {
        throw std::invalid_argument("bridgetower does not support --kv-cache-size");
    }
    const auto config_data = trtmc::bridgetower::require_section(context.reader, "runtime.json");
    const auto tokenizer_data =
        trtmc::bridgetower::require_section(context.reader, "tokenizer.json");
    const auto vision_plan = trtmc::bridgetower::require_section(context.reader, "vision.plan");
    const auto text_plan = trtmc::bridgetower::require_section(context.reader, "text.plan");
    const auto cm_plan = trtmc::bridgetower::require_section(context.reader, "cross_modal.plan");

    auto config = trtmc::bridgetower::parse_config(config_data);
    auto primary_task = trtmc::bridgetower::require_task(context.reader, config);
    auto tokenizer = std::make_shared<trtmc::bridgetower::Tokenizer>(
        std::string_view(tokenizer_data.data(), tokenizer_data.size()));

    const std::int64_t img_size = config.preprocess.crop_size;
    const std::int64_t k_layers = config.num_cross_layers;
    const std::int64_t n_img = config.num_image_tokens;
    const std::int64_t d = config.hidden_size;
    const std::int64_t c_dim = config.contrastive_hidden_size;

    std::vector<trtmc::bridgetower::BindingContract> vision_outputs = {
        {"image_bridge", trtmc::DType::kFloat32, {1, k_layers, n_img, d}},
    };
    if (config.has_itc_heads) {
        vision_outputs.push_back({"image_embed_raw", trtmc::DType::kFloat32, {1, c_dim}});
    }
    auto vision = trtmc::bridgetower::load_engine(
        context.backend, vision_plan, "vision",
        {{"pixel_values", trtmc::DType::kFloat32, {1, 3, img_size, img_size}}}, vision_outputs,
        config.max_sequence_length);

    std::vector<trtmc::bridgetower::BindingContract> text_outputs = {
        {"text_bridge", trtmc::DType::kFloat32, {1, k_layers, -1, d}},
    };
    if (config.has_itc_heads) {
        text_outputs.push_back({"text_embed_raw", trtmc::DType::kFloat32, {1, c_dim}});
    }
    auto text =
        trtmc::bridgetower::load_engine(context.backend, text_plan, "text",
                                        {{"input_ids", trtmc::DType::kInt32, {1, -1}},
                                         {"position_ids", trtmc::DType::kInt32, {1, -1}},
                                         {"attention_mask", trtmc::DType::kInt32, {1, -1}}},
                                        text_outputs, config.max_sequence_length, "input_ids");

    std::vector<trtmc::bridgetower::BindingContract> cm_outputs = {
        {"pooler_output", trtmc::DType::kFloat32, {1, 2 * d}},
    };
    if (config.has_itc_heads) {
        cm_outputs.push_back({"cross_embed_raw", trtmc::DType::kFloat32, {1, c_dim}});
    }
    if (config.has_itm_head) {
        cm_outputs.push_back({"itm_logits", trtmc::DType::kFloat32, {1, 2}});
    }
    auto cross_modal = trtmc::bridgetower::load_engine(
        context.backend, cm_plan, "cross_modal",
        {{"image_bridge", trtmc::DType::kFloat32, {1, k_layers, n_img, d}},
         {"text_bridge", trtmc::DType::kFloat32, {1, k_layers, -1, d}},
         {"attention_mask", trtmc::DType::kInt32, {1, -1}}},
        cm_outputs, config.max_sequence_length, "attention_mask");

    return new trtmc::bridgetower::Pipeline(std::move(vision), std::move(text),
                                            std::move(cross_modal), std::move(tokenizer),
                                            std::move(config), std::move(primary_task));
}
