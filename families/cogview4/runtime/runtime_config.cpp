/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cogview4/runtime/runtime_config.h"

#include "families/cogview4/runtime/scheduler.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::cogview4 {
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
    if (std::memchr(text.data(), '\0', text.size()) != nullptr)
        throw std::runtime_error(std::string(ctx) + " contains raw NUL byte");
    DuplicateKeyChecker checker;
    if (!json::sax_parse(text.begin(), text.end(), &checker)) {
        if (!checker.duplicate.empty()) {
            throw std::runtime_error(std::string(ctx) +
                                     " contains duplicate JSON key: " + checker.duplicate);
        }
        throw std::runtime_error(std::string(ctx) + " is not valid JSON");
    }
    return json::parse(text.begin(), text.end());
}

const json& require_object(const json& parent, const char* key, const char* ctx) {
    if (!parent.contains(key) || !parent.at(key).is_object())
        throw std::runtime_error(std::string(ctx) + " missing object field: " + key);
    return parent.at(key);
}

std::int32_t parse_strict_i32_val(const json& v, const std::string& label, std::int32_t min_val,
                                  std::int32_t max_val) {
    if (v.is_boolean() || !(v.is_number_integer() || v.is_number_unsigned()))
        throw std::runtime_error(label + " must be an integer");
    if (v.is_number_unsigned()) {
        const auto u = v.get<std::uint64_t>();
        if (u > static_cast<std::uint64_t>(max_val) ||
            (min_val > 0 && u < static_cast<std::uint64_t>(min_val)))
            throw std::runtime_error(label + " out of range");
        return static_cast<std::int32_t>(u);
    }
    const auto s = v.get<std::int64_t>();
    if (s < static_cast<std::int64_t>(min_val) || s > static_cast<std::int64_t>(max_val))
        throw std::runtime_error(label + " out of range");
    return static_cast<std::int32_t>(s);
}

std::int32_t require_i32(const json& obj, const char* key, const char* ctx, std::int32_t min_val,
                         std::int32_t max_val = std::numeric_limits<std::int32_t>::max()) {
    if (!obj.contains(key))
        throw std::runtime_error(std::string(ctx) + " missing integer field: " + key);
    return parse_strict_i32_val(obj.at(key), std::string(ctx) + "." + key, min_val, max_val);
}

std::vector<std::int32_t> require_i32_array(const json& obj, const char* key, const char* ctx,
                                            std::int32_t min_val, std::int32_t max_val,
                                            std::size_t max_len) {
    if (!obj.contains(key) || !obj.at(key).is_array())
        throw std::runtime_error(std::string(ctx) + "." + key + " must be an array");
    const auto& arr = obj.at(key);
    if (arr.size() > max_len)
        throw std::runtime_error(std::string(ctx) + "." + key + " exceeds maximum length");
    std::vector<std::int32_t> out;
    out.reserve(arr.size());
    for (std::size_t i = 0; i < arr.size(); ++i) {
        out.push_back(parse_strict_i32_val(
            arr.at(i), std::string(ctx) + "." + key + "[" + std::to_string(i) + "]", min_val,
            max_val));
    }
    return out;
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
        throw std::runtime_error(std::string(ctx) + "." + key + " above allowed float32 maximum");
    const float narrowed = static_cast<float>(val);
    if (!std::isfinite(narrowed))
        throw std::runtime_error(std::string(ctx) + "." + key + " above allowed float32 maximum");
    if (strict_min && !(narrowed > 0.0F))
        throw std::runtime_error(std::string(ctx) + "." + key + " below allowed minimum");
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
    const auto root = parse_json_no_duplicates(json_text, "cogview4 runtime.json");
    if (!root.is_object())
        throw std::runtime_error("cogview4 runtime.json must be a JSON object");
    if (require_i32(root, "format", "runtime.json", 1, 1) != 1)
        throw std::runtime_error("cogview4 runtime.json format must be 1");
    if (require_i32(root, "tensor_parallel_size", "runtime.json", 1, 1) != 1)
        throw std::runtime_error("cogview4 supports only tensor_parallel_size == 1");

    RuntimeConfig cfg;
    cfg.compute_dtype = parse_dtype(require_str(root, "precision", "runtime.json"), "runtime.json");
    cfg.image_height = require_i32(root, "image_height", "runtime.json", 16, 8192);
    cfg.image_width = require_i32(root, "image_width", "runtime.json", 16, 8192);
    cfg.image_channels = require_i32(root, "image_channels", "runtime.json", 3, 3);
    cfg.latent_channels = require_i32(root, "latent_channels", "runtime.json", 1, 256);
    cfg.latent_height = require_i32(root, "latent_height", "runtime.json", 1, 4096);
    cfg.latent_width = require_i32(root, "latent_width", "runtime.json", 1, 4096);
    cfg.patch_size = require_i32(root, "patch_size", "runtime.json", 1, 16);
    cfg.vae_scale_factor = require_i32(root, "vae_scale_factor", "runtime.json", 1, 64);
    cfg.prompt_pad_multiple = require_i32(root, "prompt_pad_multiple", "runtime.json", 16, 16);
    cfg.max_sequence_length = require_i32(root, "max_sequence_length", "runtime.json", 1, 32768);
    cfg.max_padded_seq_len = require_i32(root, "max_padded_seq_len", "runtime.json", 16, 32768);

    const std::int64_t stride = static_cast<std::int64_t>(cfg.vae_scale_factor) * cfg.patch_size;
    if (cfg.image_height % stride != 0 || cfg.image_width % stride != 0 ||
        static_cast<std::int64_t>(cfg.latent_height) * cfg.vae_scale_factor != cfg.image_height ||
        static_cast<std::int64_t>(cfg.latent_width) * cfg.vae_scale_factor != cfg.image_width ||
        cfg.latent_height % cfg.patch_size != 0 || cfg.latent_width % cfg.patch_size != 0 ||
        static_cast<std::int64_t>(cfg.patch_height()) * cfg.patch_width() > 65536) {
        throw std::runtime_error("cogview4 runtime.json spatial dimensions are inconsistent");
    }
    const std::int64_t expected_padded =
        ((static_cast<std::int64_t>(cfg.max_sequence_length) + cfg.prompt_pad_multiple - 1) /
         cfg.prompt_pad_multiple) *
        cfg.prompt_pad_multiple;
    if (cfg.max_padded_seq_len != expected_padded) {
        throw std::runtime_error(
            "cogview4 runtime.json max_padded_seq_len does not match max_sequence_length");
    }

    const auto& te_obj = require_object(root, "text_encoder", "runtime.json");
    cfg.text_encoder.vocab_size =
        require_i32(te_obj, "vocab_size", "runtime.json.text_encoder", 256, 2000000);
    cfg.text_encoder.hidden_size =
        require_i32(te_obj, "hidden_size", "runtime.json.text_encoder", 2, 32768);
    cfg.text_encoder.embed_dtype =
        parse_dtype(require_str(te_obj, "embed_dtype", "runtime.json.text_encoder"),
                    "runtime.json.text_encoder");
    cfg.text_encoder.pad_token_id = require_i32(te_obj, "pad_token_id", "runtime.json.text_encoder",
                                                0, cfg.text_encoder.vocab_size - 1);
    cfg.text_encoder.prefix_token_ids =
        require_i32_array(te_obj, "prefix_token_ids", "runtime.json.text_encoder", 0,
                          cfg.text_encoder.vocab_size - 1, 64);
    cfg.text_encoder.suffix_token_ids =
        require_i32_array(te_obj, "suffix_token_ids", "runtime.json.text_encoder", 0,
                          cfg.text_encoder.vocab_size - 1, 64);

    const std::size_t fixed_tokens =
        cfg.text_encoder.prefix_token_ids.size() + cfg.text_encoder.suffix_token_ids.size();
    if (static_cast<std::size_t>(cfg.max_sequence_length) < fixed_tokens) {
        throw std::runtime_error(
            "cogview4 max_sequence_length is smaller than template special token count");
    }

    const auto& sched_obj = require_object(root, "scheduler", "runtime.json");
    cfg.scheduler.num_train_timesteps =
        require_i32(sched_obj, "num_train_timesteps", "runtime.json.scheduler", 2, 100000);
    cfg.scheduler.base_image_seq_len =
        require_i32(sched_obj, "base_image_seq_len", "runtime.json.scheduler", 1, 1048576);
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
                    cfg.scheduler.num_train_timesteps);
    cfg.scheduler.default_cfg_scale =
        require_f64(sched_obj, "default_cfg_scale", "runtime.json.scheduler", 0.0,
                    static_cast<double>(std::numeric_limits<float>::max()), false);

    try {
        (void)build_flow_match_schedule(cfg.scheduler.default_num_steps, cfg.image_seq_len(),
                                        cfg.scheduler);
    } catch (const std::exception& err) {
        throw std::runtime_error(std::string("cogview4 runtime.json invalid default schedule: ") +
                                 err.what());
    }

    return cfg;
}

} // namespace trtmc::cogview4
