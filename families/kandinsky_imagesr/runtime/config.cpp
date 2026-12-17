/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/kandinsky_imagesr/runtime/config.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>

namespace trtmc::kandinsky_imagesr {
namespace {

constexpr std::array<double, 9> kCreativityX1 = {
    0.005, 0.015, 0.025, 0.035, 0.05, 0.07, 0.086, 0.10, 0.118,
};
constexpr std::array<double, 9> kLegacyCreativityX1 = {
    0.005, 0.01, 0.015, 0.02, 0.025, 0.035, 0.05, 0.07, 0.10,
};
constexpr std::array<double, 9> kCreativityX2 = {
    0.07, 0.086, 0.118, 0.134, 0.15, 0.18, 0.21, 0.27, 0.30,
};
constexpr std::array<double, 9> kCreativityX4 = {
    0.17, 0.1885, 0.207, 0.2255, 0.244, 0.278, 0.312, 0.346, 0.38,
};

struct DuplicateKeySax final : nlohmann::json_sax<nlohmann::json> {
    std::vector<std::set<std::string>> key_stack;

    bool null() override { return true; }
    bool boolean(bool) override { return true; }
    bool number_integer(number_integer_t) override { return true; }
    bool number_unsigned(number_unsigned_t) override { return true; }
    bool number_float(number_float_t val, const string_t&) override {
        if (!std::isfinite(val))
            throw std::invalid_argument("runtime.json contains non-finite number");
        return true;
    }
    bool string(string_t&) override { return true; }
    bool binary(binary_t&) override { return true; }
    bool start_object(std::size_t) override {
        key_stack.emplace_back();
        return true;
    }
    bool key(string_t& name) override {
        if (key_stack.empty() || !key_stack.back().insert(name).second)
            throw std::invalid_argument("duplicate JSON key in runtime.json: " + name);
        return true;
    }
    bool end_object() override {
        if (!key_stack.empty())
            key_stack.pop_back();
        return true;
    }
    bool start_array(std::size_t) override { return true; }
    bool end_array() override { return true; }
    bool parse_error(std::size_t, const std::string&,
                     const nlohmann::detail::exception& ex) override {
        throw std::invalid_argument(std::string("malformed runtime.json: ") + ex.what());
    }
};

nlohmann::json parse_strict_json_object(std::string_view text) {
    if (text.find('\0') != std::string_view::npos)
        throw std::invalid_argument("runtime.json contains NUL byte");
    DuplicateKeySax sax;
    if (!nlohmann::json::sax_parse(text.begin(), text.end(), &sax))
        throw std::invalid_argument("failed to parse runtime.json");
    auto doc = nlohmann::json::parse(text.begin(), text.end());
    if (!doc.is_object())
        throw std::invalid_argument("runtime.json must be a JSON object");
    return doc;
}

std::int32_t require_i32(const nlohmann::json& obj, const char* key, std::int32_t min_val,
                         std::int32_t max_val) {
    const auto it = obj.find(key);
    if (it == obj.end() || (!it->is_number_integer() && !it->is_number_unsigned()))
        throw std::invalid_argument(std::string("runtime.json requires integer key ") + key);
    if (it->is_number_unsigned()) {
        const auto uval = it->get<std::uint64_t>();
        if (uval > static_cast<std::uint64_t>(max_val))
            throw std::invalid_argument(std::string("runtime.json key out of range: ") + key);
        const auto ival = static_cast<std::int32_t>(uval);
        if (ival < min_val)
            throw std::invalid_argument(std::string("runtime.json key out of range: ") + key);
        return ival;
    }
    const auto ival = it->get<std::int64_t>();
    if (ival < min_val || ival > max_val)
        throw std::invalid_argument(std::string("runtime.json key out of range: ") + key);
    return static_cast<std::int32_t>(ival);
}

double require_finite_f64(const nlohmann::json& obj, const char* key) {
    const auto it = obj.find(key);
    if (it == obj.end() || !it->is_number())
        throw std::invalid_argument(std::string("runtime.json requires numeric key ") + key);
    const double val = it->get<double>();
    if (!std::isfinite(val))
        throw std::invalid_argument(std::string("runtime.json key must be finite: ") + key);
    return val;
}

std::int32_t parse_canonical_factor_key(const std::string& key) {
    if (key.empty() || (key.size() > 1 && key[0] == '0'))
        throw std::invalid_argument("invalid upscale factor key in runtime.json: " + key);
    std::int64_t val = 0;
    for (char ch : key) {
        if (ch < '0' || ch > '9')
            throw std::invalid_argument("invalid upscale factor key in runtime.json: " + key);
        val = val * 10 + (ch - '0');
        if (val > kMaxTileSize)
            throw std::invalid_argument("upscale factor key out of range: " + key);
    }
    if (val < 1)
        throw std::invalid_argument("upscale factor key must be positive: " + key);
    return static_cast<std::int32_t>(val);
}

std::int32_t find_baked_timestep_index(const std::vector<double>& baked, double target) {
    std::int32_t best_idx = -1;
    double best_dist = std::numeric_limits<double>::infinity();
    for (std::size_t i = 0; i < baked.size(); ++i) {
        const double dist = std::abs(baked[i] - target);
        if (dist < best_dist) {
            best_dist = dist;
            best_idx = static_cast<std::int32_t>(i);
        }
    }
    if (best_idx < 0 || best_dist > kTimestepMatchTol)
        throw internal::ConfigError("requested one_step_t is not in the bundle's baked_timesteps");
    return best_idx;
}

} // namespace

RuntimeConfig parse_runtime_config(std::string_view json_text) {
    const auto doc = parse_strict_json_object(json_text);

    static const std::set<std::string> kAllowedKeys = {
        "tile_size",
        "latent_size",
        "latent_channels",
        "seq_len",
        "model_dim",
        "num_dit_chunks",
        "default_overlap",
        "upscale_factors",
        "default_upscale_factor",
        "one_step_t_by_factor",
        "baked_timesteps",
    };
    for (const auto& [k, _] : doc.items()) {
        if (kAllowedKeys.find(k) == kAllowedKeys.end())
            throw std::invalid_argument("unknown key in runtime.json: " + k);
    }

    RuntimeConfig cfg;
    cfg.tile_size = require_i32(doc, "tile_size", 8, kMaxTileSize);
    cfg.latent_size = require_i32(doc, "latent_size", 2, kMaxTileSize);
    cfg.latent_channels = require_i32(doc, "latent_channels", 1, 256);
    cfg.seq_len = require_i32(doc, "seq_len", 1, 65536);
    cfg.model_dim = require_i32(doc, "model_dim", 1, 16384);
    cfg.num_dit_chunks = require_i32(doc, "num_dit_chunks", 1, kMaxDitChunks);
    cfg.default_overlap = require_finite_f64(doc, "default_overlap");
    if (!(cfg.default_overlap >= 0.0 && cfg.default_overlap < 1.0))
        throw std::invalid_argument("runtime.json default_overlap must lie in [0, 1)");
    if (cfg.tile_size % cfg.latent_size != 0)
        throw std::invalid_argument("runtime.json tile_size must be a multiple of latent_size");

    const auto bt_it = doc.find("baked_timesteps");
    if (bt_it == doc.end() || !bt_it->is_array() || bt_it->empty() || bt_it->size() > 1024)
        throw std::invalid_argument("runtime.json requires non-empty baked_timesteps array");
    for (const auto& item : *bt_it) {
        if (!item.is_number())
            throw std::invalid_argument("runtime.json baked_timesteps entries must be numeric");
        const double t_val = item.get<double>();
        if (!std::isfinite(t_val) || !(t_val > 0.0 && t_val < 1.0))
            throw std::invalid_argument("runtime.json baked_timesteps entries must lie in (0, 1)");
        for (double prev : cfg.baked_timesteps) {
            if (std::abs(prev - t_val) <= kTimestepMatchTol)
                throw std::invalid_argument("runtime.json contains duplicate baked_timesteps");
        }
        cfg.baked_timesteps.push_back(t_val);
    }

    const auto uf_it = doc.find("upscale_factors");
    if (uf_it == doc.end() || !uf_it->is_array() || uf_it->empty())
        throw std::invalid_argument("runtime.json requires non-empty upscale_factors array");
    for (const auto& item : *uf_it) {
        if (!item.is_number_integer() && !item.is_number_unsigned())
            throw std::invalid_argument("runtime.json upscale_factors entries must be integers");
        const auto factor_i64 = item.is_number_unsigned()
                                    ? static_cast<std::int64_t>(item.get<std::uint64_t>())
                                    : item.get<std::int64_t>();
        if (factor_i64 < 1 || factor_i64 > cfg.tile_size ||
            cfg.tile_size % static_cast<std::int32_t>(factor_i64) != 0) {
            throw std::invalid_argument("runtime.json upscale_factor must divide tile_size");
        }
        const auto factor = static_cast<std::int32_t>(factor_i64);
        if (std::find(cfg.upscale_factors.begin(), cfg.upscale_factors.end(), factor) !=
            cfg.upscale_factors.end()) {
            throw std::invalid_argument("runtime.json contains duplicate upscale_factors");
        }
        cfg.upscale_factors.push_back(factor);
    }

    cfg.default_upscale_factor = require_i32(doc, "default_upscale_factor", 1, cfg.tile_size);
    if (std::find(cfg.upscale_factors.begin(), cfg.upscale_factors.end(),
                  cfg.default_upscale_factor) == cfg.upscale_factors.end()) {
        throw std::invalid_argument(
            "runtime.json default_upscale_factor must appear in upscale_factors");
    }

    const auto map_it = doc.find("one_step_t_by_factor");
    if (map_it == doc.end() || !map_it->is_object() || map_it->empty())
        throw std::invalid_argument("runtime.json requires non-empty one_step_t_by_factor object");
    for (const auto& [k, v] : map_it->items()) {
        const auto factor = parse_canonical_factor_key(k);
        if (!v.is_number())
            throw std::invalid_argument("one_step_t_by_factor values must be numeric");
        const double t_val = v.get<double>();
        if (!std::isfinite(t_val) || !(t_val > 0.0 && t_val < 1.0))
            throw std::invalid_argument("one_step_t_by_factor values must lie in (0, 1)");
        (void)find_baked_timestep_index(cfg.baked_timesteps, t_val);
        cfg.one_step_t_by_factor[factor] = t_val;
    }
    for (std::int32_t factor : cfg.upscale_factors) {
        const auto default_it = cfg.one_step_t_by_factor.find(factor);
        if (default_it == cfg.one_step_t_by_factor.end())
            throw std::invalid_argument("missing default timestep for declared upscale_factor");
        const std::array<double, 9>* presets = nullptr;
        if (factor == 1) {
            const bool legacy = (default_it->second == kLegacyCreativityX1[4]);
            presets = legacy ? &kLegacyCreativityX1 : &kCreativityX1;
        } else if (factor == 2) {
            presets = &kCreativityX2;
        } else if (factor == 4) {
            presets = &kCreativityX4;
        }
        if (presets != nullptr) {
            for (double preset_t : *presets)
                (void)find_baked_timestep_index(cfg.baked_timesteps, preset_t);
        }
    }
    return cfg;
}

void validate_provenance_json(std::string_view json_text, const RuntimeConfig& cfg) {
    const auto doc = parse_strict_json_object(json_text);
    if (require_i32(doc, "version", 1, 1) != 1)
        throw std::invalid_argument("trtmc.provenance.json must have version=1");
    const auto prod_it = doc.find("producer");
    if (prod_it == doc.end() || !prod_it->is_object())
        throw std::invalid_argument("trtmc.provenance.json requires producer object");
    const auto name_it = prod_it->find("name");
    if (name_it == prod_it->end() || !name_it->is_string() ||
        name_it->get<std::string>() != "tensorrt-model-connect") {
        throw std::invalid_argument(
            "trtmc.provenance.json producer.name must be tensorrt-model-connect");
    }
    const auto build_it = doc.find("build");
    if (build_it == doc.end() || !build_it->is_object())
        throw std::invalid_argument("trtmc.provenance.json requires build object");
    const auto prec_it = build_it->find("precision");
    if (prec_it == build_it->end() || !prec_it->is_string() ||
        prec_it->get<std::string>() != "bf16") {
        throw std::invalid_argument("trtmc.provenance.json build.precision must be bf16");
    }
    for (const char* dim_key : {"image_height", "image_width"}) {
        const auto dim_it = build_it->find(dim_key);
        if (dim_it != build_it->end() && !dim_it->is_null()) {
            const auto dim = require_i32(*build_it, dim_key, 8, kMaxTileSize);
            if (dim != cfg.tile_size) {
                throw std::invalid_argument(std::string("trtmc.provenance.json build.") + dim_key +
                                            " disagrees with runtime.json tile_size");
            }
        }
    }
}

std::vector<internal::ConfigField> make_config_fields(const RuntimeConfig& config) {
    return {
        {
            "upscale_factor",
            internal::ConfigKind::I64,
            internal::ConfigValue{static_cast<std::int64_t>(config.default_upscale_factor)},
            "Output resolution multiplier declared by the bundle (1, 2, or 4).",
        },
        {
            "creativity",
            internal::ConfigKind::I64,
            std::nullopt,
            "Calibrated enhancement strength preset (0..8); mutually exclusive with one_step_t.",
        },
        {
            "one_step_t",
            internal::ConfigKind::F64,
            std::nullopt,
            "Explicit baked flow timestep in (0, 1); mutually exclusive with creativity.",
        },
        {
            "overlap",
            internal::ConfigKind::F64,
            internal::ConfigValue{config.default_overlap},
            "Low-resolution tile overlap fraction in [0, 1).",
        },
    };
}

ResolvedRequestConfig resolve_request_config(const RuntimeConfig& runtime_cfg,
                                             Span<const internal::ConfigField> fields,
                                             internal::ConfigView supplied) {
    internal::validate_config(fields, supplied);

    const auto factor_opt = internal::config_get<std::int64_t>(supplied, fields, "upscale_factor");
    const std::int64_t factor_i64 =
        factor_opt.value_or(static_cast<std::int64_t>(runtime_cfg.default_upscale_factor));
    if (factor_i64 < 1 || factor_i64 > runtime_cfg.tile_size)
        throw internal::ConfigError("upscale_factor out of supported range");
    const auto factor = static_cast<std::int32_t>(factor_i64);
    if (std::find(runtime_cfg.upscale_factors.begin(), runtime_cfg.upscale_factors.end(), factor) ==
        runtime_cfg.upscale_factors.end()) {
        throw internal::ConfigError("upscale_factor is not supported by this bundle");
    }

    const bool has_creativity = internal::config_provided(supplied, "creativity");
    const bool has_t = internal::config_provided(supplied, "one_step_t");
    if (has_creativity && has_t)
        throw internal::ConfigError("one_step_t and creativity are mutually exclusive");

    double timestep = 0.0;
    if (has_creativity) {
        const auto level = *internal::config_get<std::int64_t>(supplied, fields, "creativity");
        if (level < 0 || level > 8)
            throw internal::ConfigError("creativity must be an integer from 0 to 8");
        const auto idx = static_cast<std::size_t>(level);
        if (factor == 1) {
            const auto it = runtime_cfg.one_step_t_by_factor.find(1);
            const bool legacy = it != runtime_cfg.one_step_t_by_factor.end() &&
                                it->second == kLegacyCreativityX1[4];
            timestep = legacy ? kLegacyCreativityX1[idx] : kCreativityX1[idx];
        } else if (factor == 2) {
            timestep = kCreativityX2[idx];
        } else if (factor == 4) {
            timestep = kCreativityX4[idx];
        } else {
            throw internal::ConfigError("creativity presets are available only for x1, x2, and x4");
        }
    } else if (has_t) {
        timestep = *internal::config_get<double>(supplied, fields, "one_step_t");
        if (!std::isfinite(timestep) || !(timestep > 0.0 && timestep < 1.0))
            throw internal::ConfigError("one_step_t must be a finite value in (0, 1)");
    } else {
        timestep = runtime_cfg.one_step_t_by_factor.at(factor);
    }

    const auto t_idx = find_baked_timestep_index(runtime_cfg.baked_timesteps, timestep);
    const double overlap = internal::config_get<double>(supplied, fields, "overlap")
                               .value_or(runtime_cfg.default_overlap);
    if (!std::isfinite(overlap) || !(overlap >= 0.0 && overlap < 1.0))
        throw internal::ConfigError("overlap must be a finite value in [0, 1)");

    return ResolvedRequestConfig{
        factor,
        t_idx,
        runtime_cfg.baked_timesteps[static_cast<std::size_t>(t_idx)],
        overlap,
    };
}

} // namespace trtmc::kandinsky_imagesr
