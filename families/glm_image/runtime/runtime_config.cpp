/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/glm_image/runtime/runtime_config.h"

#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::glm_image {
namespace {

using nlohmann::json;

struct DuplicateKeyChecker : json::json_sax_t {
    std::vector<std::unordered_set<std::string>> scopes;
    std::string duplicate;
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
    bool key(string_t& k) override {
        if (!scopes.empty() && !scopes.back().insert(k).second) {
            duplicate = k;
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
    bool parse_error(std::size_t, const std::string&, const json::exception&) override {
        return false;
    }
};

json parse_json_no_duplicates(const std::string& text, const char* ctx) {
    DuplicateKeyChecker checker;
    if (!json::sax_parse(text, &checker)) {
        if (!checker.duplicate.empty()) {
            throw std::runtime_error(std::string(ctx) +
                                     " contains duplicate JSON key: " + checker.duplicate);
        }
        throw std::runtime_error(std::string(ctx) + " is not valid JSON");
    }
    return json::parse(text);
}

const json& require_object(const json& parent, const char* key, const char* ctx) {
    if (!parent.contains(key) || !parent.at(key).is_object())
        throw std::runtime_error(std::string(ctx) + " missing object field: " + key);
    return parent.at(key);
}

std::int32_t require_i32(const json& obj, const char* key, const char* ctx, std::int32_t min_val,
                         std::int32_t max_val = std::numeric_limits<std::int32_t>::max()) {
    if (!obj.contains(key))
        throw std::runtime_error(std::string(ctx) + " missing integer field: " + key);
    const auto& v = obj.at(key);
    if (v.is_boolean() || !(v.is_number_integer() || v.is_number_unsigned()))
        throw std::runtime_error(std::string(ctx) + "." + key + " must be an integer");
    if (v.is_number_unsigned()) {
        const auto u = v.get<std::uint64_t>();
        if (u > static_cast<std::uint64_t>(max_val) ||
            (min_val > 0 && u < static_cast<std::uint64_t>(min_val)))
            throw std::runtime_error(std::string(ctx) + "." + key + " out of range");
        return static_cast<std::int32_t>(u);
    }
    const auto s = v.get<std::int64_t>();
    if (s < static_cast<std::int64_t>(min_val) || s > static_cast<std::int64_t>(max_val))
        throw std::runtime_error(std::string(ctx) + "." + key + " out of range");
    return static_cast<std::int32_t>(s);
}

bool require_bool(const json& obj, const char* key, const char* ctx) {
    if (!obj.contains(key) || !obj.at(key).is_boolean())
        throw std::runtime_error(std::string(ctx) + "." + key + " must be a boolean");
    return obj.at(key).get<bool>();
}

double require_f64(const json& obj, const char* key, const char* ctx, double min_val,
                   double max_val, bool strict_min = false) {
    if (!obj.contains(key))
        throw std::runtime_error(std::string(ctx) + " missing number field: " + key);
    const auto& v = obj.at(key);
    if (v.is_boolean() || !v.is_number())
        throw std::runtime_error(std::string(ctx) + "." + key + " must be a number");
    const double val = v.get<double>();
    if (!std::isfinite(val))
        throw std::runtime_error(std::string(ctx) + "." + key + " must be finite");
    if (strict_min ? (val <= min_val) : (val < min_val))
        throw std::runtime_error(std::string(ctx) + "." + key + " below allowed minimum");
    if (val > max_val)
        throw std::runtime_error(std::string(ctx) + "." + key + " above allowed maximum");
    return val;
}

std::string require_str(const json& obj, const char* key, const char* ctx) {
    if (!obj.contains(key) || !obj.at(key).is_string())
        throw std::runtime_error(std::string(ctx) + "." + key + " must be a string");
    const auto s = obj.at(key).get<std::string>();
    if (s.empty())
        throw std::runtime_error(std::string(ctx) + "." + key + " must be non-empty");
    return s;
}

DType parse_dtype(const std::string& name, const char* ctx) {
    if (name == "bf16")
        return DType::kBFloat16;
    if (name == "fp32")
        return DType::kFloat32;
    throw std::runtime_error(std::string(ctx) + " has unsupported precision: " + name);
}

} // namespace

RuntimeConfig parse_runtime_config(const std::string& json_text) {
    const auto root = parse_json_no_duplicates(json_text, "glm_image runtime.json");
    if (!root.is_object())
        throw std::runtime_error("glm_image runtime.json must be a JSON object");
    if (require_i32(root, "format", "runtime.json", 1, 1) != 1)
        throw std::runtime_error("glm_image runtime.json format must be 1");
    if (require_i32(root, "tensor_parallel_size", "runtime.json", 1, 1) != 1)
        throw std::runtime_error("glm_image supports only tensor_parallel_size == 1");

    RuntimeConfig cfg;
    cfg.compute_dtype = parse_dtype(require_str(root, "precision", "runtime.json"), "runtime.json");
    cfg.image_height = require_i32(root, "image_height", "runtime.json", 32, 8192);
    cfg.image_width = require_i32(root, "image_width", "runtime.json", 32, 8192);
    cfg.image_channels = require_i32(root, "image_channels", "runtime.json", 3, 3);
    cfg.latent_channels = require_i32(root, "latent_channels", "runtime.json", 1, 1024);
    cfg.latent_height = require_i32(root, "latent_height", "runtime.json", 2, 4096);
    cfg.latent_width = require_i32(root, "latent_width", "runtime.json", 2, 4096);
    cfg.patch_size = require_i32(root, "patch_size", "runtime.json", 1, 16);
    cfg.vae_scale_factor = require_i32(root, "vae_scale_factor", "runtime.json", 1, 64);
    cfg.token_h = require_i32(root, "token_h", "runtime.json", 1, 256);
    cfg.token_w = require_i32(root, "token_w", "runtime.json", 1, 256);
    cfg.prev_token_h = require_i32(root, "prev_token_h", "runtime.json", 1, 256);
    cfg.prev_token_w = require_i32(root, "prev_token_w", "runtime.json", 1, 256);
    cfg.max_ar_seq_len = require_i32(root, "max_ar_seq_len", "runtime.json", 2, 131072);
    cfg.max_glyph_seq_len = require_i32(root, "max_glyph_seq_len", "runtime.json", 2, 32768);

    const std::int64_t factor =
        static_cast<std::int64_t>(cfg.vae_scale_factor) * cfg.patch_size * 2;
    if (cfg.image_height % factor != 0 || cfg.image_width % factor != 0 ||
        cfg.latent_height * cfg.vae_scale_factor != cfg.image_height ||
        cfg.latent_width * cfg.vae_scale_factor != cfg.image_width ||
        cfg.latent_height % cfg.patch_size != 0 || cfg.latent_width % cfg.patch_size != 0 ||
        cfg.token_h * factor != cfg.image_height || cfg.token_w * factor != cfg.image_width) {
        throw std::runtime_error("glm_image runtime.json spatial dimensions are inconsistent");
    }

    const auto& ar_obj = require_object(root, "ar", "runtime.json");
    cfg.ar.vocab_size = require_i32(ar_obj, "vocab_size", "runtime.json.ar", 1);
    cfg.ar.vision_vocab_size =
        require_i32(ar_obj, "vision_vocab_size", "runtime.json.ar", 1, cfg.ar.vocab_size);
    cfg.ar.codebook_size =
        require_i32(ar_obj, "codebook_size", "runtime.json.ar", 1, cfg.ar.vision_vocab_size);
    cfg.ar.hidden_size = require_i32(ar_obj, "hidden_size", "runtime.json.ar", 1);
    cfg.ar.num_layers = require_i32(ar_obj, "num_layers", "runtime.json.ar", 1, 256);
    cfg.ar.num_key_value_heads =
        require_i32(ar_obj, "num_key_value_heads", "runtime.json.ar", 1, 256);
    cfg.ar.head_dim = require_i32(ar_obj, "head_dim", "runtime.json.ar", 2, 1024);
    cfg.ar.rotary_dim = require_i32(ar_obj, "rotary_dim", "runtime.json.ar", 2, cfg.ar.head_dim);
    if (cfg.ar.rotary_dim % 2 != 0)
        throw std::runtime_error("glm_image runtime.json.ar.rotary_dim must be even");
    cfg.ar.rope_theta = static_cast<float>(
        require_f64(ar_obj, "rope_theta", "runtime.json.ar", 0.0,
                    static_cast<double>(std::numeric_limits<float>::max()), true));
    if (!std::isfinite(cfg.ar.rope_theta) || !(cfg.ar.rope_theta > 0.0F))
        throw std::runtime_error("glm_image runtime.json.ar.rope_theta underflows in float32");
    for (std::int32_t i = 0; i < cfg.ar.rotary_dim / 2; ++i) {
        const double inv_f =
            1.0 / std::pow(static_cast<double>(cfg.ar.rope_theta),
                           static_cast<double>(2 * i) / static_cast<double>(cfg.ar.rotary_dim));
        const double max_angle = static_cast<double>(cfg.max_ar_seq_len) * inv_f;
        if (!std::isfinite(inv_f) || !(inv_f > 0.0) || !std::isfinite(max_angle))
            throw std::runtime_error(
                "glm_image runtime.json.ar.rope_theta produces non-finite rotary frequencies");
    }
    if (!ar_obj.contains("mrope_section") || !ar_obj.at("mrope_section").is_array() ||
        ar_obj.at("mrope_section").size() != 3) {
        throw std::runtime_error("runtime.json.ar.mrope_section must be a 3-element array");
    }
    std::int64_t mrope_sum = 0;
    for (std::size_t i = 0; i < 3; ++i) {
        const auto& elem = ar_obj.at("mrope_section").at(i);
        if (elem.is_boolean() || !(elem.is_number_integer() || elem.is_number_unsigned()))
            throw std::runtime_error("runtime.json.ar.mrope_section elements must be integers");
        const auto val = elem.get<std::int64_t>();
        if (val <= 0 || val > cfg.ar.rotary_dim / 2)
            throw std::runtime_error("runtime.json.ar.mrope_section element out of range");
        cfg.ar.mrope_section[i] = static_cast<std::int32_t>(val);
        mrope_sum += val;
    }
    if (mrope_sum != cfg.ar.rotary_dim / 2)
        throw std::runtime_error("runtime.json.ar.mrope_section does not sum to rotary_dim / 2");

    cfg.ar.embed_dtype =
        parse_dtype(require_str(ar_obj, "embed_dtype", "runtime.json.ar"), "runtime.json.ar");
    cfg.ar.bos_token = require_str(ar_obj, "bos_token", "runtime.json.ar");
    cfg.ar.eos_token = require_str(ar_obj, "eos_token", "runtime.json.ar");
    cfg.ar.grid_bos_token = require_str(ar_obj, "grid_bos_token", "runtime.json.ar");
    cfg.ar.grid_eos_token = require_str(ar_obj, "grid_eos_token", "runtime.json.ar");
    cfg.ar.bos_token_id =
        require_i32(ar_obj, "bos_token_id", "runtime.json.ar", 0, cfg.ar.vocab_size - 1);
    cfg.ar.eos_token_id =
        require_i32(ar_obj, "eos_token_id", "runtime.json.ar", 0, cfg.ar.vision_vocab_size - 1);
    cfg.ar.grid_bos_token_id =
        require_i32(ar_obj, "grid_bos_token_id", "runtime.json.ar", 0, cfg.ar.vocab_size - 1);
    cfg.ar.grid_eos_token_id =
        require_i32(ar_obj, "grid_eos_token_id", "runtime.json.ar", 0, cfg.ar.vocab_size - 1);
    cfg.ar.default_do_sample = require_bool(ar_obj, "default_do_sample", "runtime.json.ar");
    cfg.ar.default_temperature =
        require_f64(ar_obj, "default_temperature", "runtime.json.ar", 0.0,
                    static_cast<double>(std::numeric_limits<float>::max()), false);
    cfg.ar.default_top_p = require_f64(ar_obj, "default_top_p", "runtime.json.ar", 0.0, 1.0, true);
    cfg.ar.default_top_k =
        require_i32(ar_obj, "default_top_k", "runtime.json.ar", 0, cfg.ar.vision_vocab_size);

    const auto& byt5_obj = require_object(root, "byt5", "runtime.json");
    cfg.byt5.vocab_size = require_i32(byt5_obj, "vocab_size", "runtime.json.byt5", 259);
    cfg.byt5.d_model = require_i32(byt5_obj, "d_model", "runtime.json.byt5", 1);
    cfg.byt5.pad_token_id = require_i32(byt5_obj, "pad_token_id", "runtime.json.byt5", 0, 0);
    cfg.byt5.eos_token_id = require_i32(byt5_obj, "eos_token_id", "runtime.json.byt5", 1, 1);
    cfg.byt5.relative_attention_num_buckets =
        require_i32(byt5_obj, "relative_attention_num_buckets", "runtime.json.byt5", 4, 1024);
    if (cfg.byt5.relative_attention_num_buckets % 4 != 0)
        throw std::runtime_error("runtime.json.byt5.relative_attention_num_buckets % 4 != 0");
    cfg.byt5.relative_attention_max_distance =
        require_i32(byt5_obj, "relative_attention_max_distance", "runtime.json.byt5",
                    cfg.byt5.relative_attention_num_buckets / 4 + 1, 65536);

    const auto& sched_obj = require_object(root, "scheduler", "runtime.json");
    cfg.scheduler.num_train_timesteps =
        require_i32(sched_obj, "num_train_timesteps", "runtime.json.scheduler", 2, 100000);
    cfg.scheduler.base_image_seq_len =
        require_i32(sched_obj, "base_image_seq_len", "runtime.json.scheduler", 1);
    cfg.scheduler.max_image_seq_len = require_i32(
        sched_obj, "max_image_seq_len", "runtime.json.scheduler", cfg.scheduler.base_image_seq_len);
    cfg.scheduler.base_shift =
        require_f64(sched_obj, "base_shift", "runtime.json.scheduler", 0.0,
                    static_cast<double>(std::numeric_limits<float>::max()), true);
    cfg.scheduler.max_shift =
        require_f64(sched_obj, "max_shift", "runtime.json.scheduler", 0.0,
                    static_cast<double>(std::numeric_limits<float>::max()), false);
    cfg.scheduler.default_num_steps =
        require_i32(sched_obj, "default_num_steps", "runtime.json.scheduler", 1,
                    cfg.scheduler.num_train_timesteps - 1);
    cfg.scheduler.default_cfg_scale =
        require_f64(sched_obj, "default_cfg_scale", "runtime.json.scheduler", 0.0,
                    static_cast<double>(std::numeric_limits<float>::max()), false);

    if (cfg.image_seq_len() > cfg.scheduler.max_image_seq_len)
        throw std::runtime_error("glm_image image_seq_len exceeds scheduler.max_image_seq_len");
    // Prompt suffix always emits at least 5 marker tokens (<sop>, grid_h, grid_w, <eop>, <bos>).
    // Exact tokenized suffix capacity is also verified against the loaded tokenizer in Pipeline.
    if (static_cast<std::int64_t>(cfg.ar_max_new_tokens()) + 5 > cfg.max_ar_seq_len)
        throw std::runtime_error(
            "glm_image max_ar_seq_len cannot fit AR generation tokens and suffix");

    return cfg;
}

} // namespace trtmc::glm_image
