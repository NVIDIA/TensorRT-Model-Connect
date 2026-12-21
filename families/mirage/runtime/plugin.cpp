/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mirage/runtime/pipeline.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cmath>
#include <cstring>
#include <cuda_runtime_api.h>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <vector>

namespace trtmc::mirage {
namespace {

constexpr std::size_t kMaxRuntimeJsonBytes = 1U << 20;
constexpr std::size_t kMaxTokenizerJsonBytes = 16U << 20;
constexpr std::size_t kMaxPlanBytes = std::size_t{2} << 30;

std::vector<char> require_section(const BundleReader& bundle, const char* name,
                                  std::size_t max_bytes = 0) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("mirage bundle section is missing or empty: " + std::string(name));
    if (max_bytes > 0 && section->length > max_bytes)
        throw std::runtime_error("mirage bundle section exceeds size limit: " + std::string(name));
    return bundle.read_section(name);
}

nlohmann::json parse_json_strict(const std::vector<char>& data, const char* section_name,
                                 std::size_t max_bytes) {
    if (data.empty())
        throw std::runtime_error(std::string("mirage ") + section_name + " is empty");
    if (data.size() > max_bytes)
        throw std::runtime_error(std::string("mirage ") + section_name + " exceeds size limit");
    if (std::memchr(data.data(), '\0', data.size()) != nullptr)
        throw std::runtime_error(std::string("mirage ") + section_name +
                                 " contains an embedded NUL byte");
    std::vector<std::unordered_set<std::string>> key_stack;
    nlohmann::json::parser_callback_t cb = [&](int, nlohmann::json::parse_event_t event,
                                               nlohmann::json& parsed) -> bool {
        if (event == nlohmann::json::parse_event_t::object_start) {
            key_stack.emplace_back();
        } else if (event == nlohmann::json::parse_event_t::key) {
            const auto& key = parsed.get_ref<const std::string&>();
            if (key_stack.empty() || !key_stack.back().insert(key).second)
                throw std::runtime_error(std::string("mirage ") + section_name +
                                         " contains duplicate JSON key: " + key);
        } else if (event == nlohmann::json::parse_event_t::object_end) {
            if (!key_stack.empty())
                key_stack.pop_back();
        }
        return true;
    };
    auto json = nlohmann::json::parse(data.begin(), data.end(), cb);
    if (!json.is_object())
        throw std::runtime_error(std::string("mirage ") + section_name + " must be a JSON object");
    return json;
}

std::int32_t require_int32_value(const nlohmann::json& value, const std::string& label,
                                 std::int64_t min_val, std::int64_t max_val) {
    if (value.is_boolean() || !value.is_number_integer())
        throw std::runtime_error("mirage " + label + " must be an integer");
    std::int64_t wide = 0;
    if (value.is_number_unsigned()) {
        const auto u = value.get<std::uint64_t>();
        if (u > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()))
            throw std::runtime_error("mirage " + label + " exceeds int64 range");
        wide = static_cast<std::int64_t>(u);
    } else {
        wide = value.get<std::int64_t>();
    }
    if (wide < min_val || wide > max_val)
        throw std::runtime_error("mirage " + label + " is out of supported range");
    return static_cast<std::int32_t>(wide);
}

std::int32_t require_int32(const nlohmann::json& json, const char* name, std::int64_t min_val,
                           std::int64_t max_val = std::numeric_limits<std::int32_t>::max()) {
    return require_int32_value(json.at(name), std::string("runtime.json.") + name, min_val,
                               max_val);
}

std::vector<std::int32_t> require_int32_array(const nlohmann::json& value, const std::string& label,
                                              std::int64_t min_val, std::int64_t max_val) {
    if (!value.is_array())
        throw std::runtime_error("mirage " + label + " must be an array of integers");
    std::vector<std::int32_t> out;
    out.reserve(value.size());
    for (std::size_t i = 0; i < value.size(); ++i)
        out.push_back(
            require_int32_value(value[i], label + "[" + std::to_string(i) + "]", min_val, max_val));
    return out;
}

float require_prob(const nlohmann::json& json, const char* name) {
    const auto& val = json.at(name);
    if (val.is_boolean() || !val.is_number())
        throw std::runtime_error(std::string("mirage runtime.json.") + name + " must be a number");
    const double d = val.get<double>();
    if (!std::isfinite(d) || d <= 0.0 || d >= 1.0)
        throw std::runtime_error(std::string("mirage runtime.json.") + name +
                                 " must be finite and in (0, 1)");
    const float f = static_cast<float>(d);
    if (!std::isfinite(f) || f <= 0.0F || f >= 1.0F)
        throw std::runtime_error(std::string("mirage runtime.json.") + name +
                                 " must be finite and in (0, 1)");
    return f;
}

bool parse_strict_byte_piece(const std::string& piece, unsigned char& out) {
    if (piece.size() != 6 || piece.compare(0, 3, "<0x") != 0 || piece[5] != '>')
        return false;
    auto hex = [](char c) -> int {
        if (c >= '0' && c <= '9')
            return c - '0';
        if (c >= 'A' && c <= 'F')
            return 10 + (c - 'A');
        if (c >= 'a' && c <= 'f')
            return 10 + (c - 'a');
        return -1;
    };
    const int hi = hex(piece[3]);
    const int lo = hex(piece[4]);
    if (hi < 0 || lo < 0)
        return false;
    out = static_cast<unsigned char>((hi << 4) | lo);
    return true;
}

struct ExpectedTensor {
    const char* name;
    std::vector<int64_t> shape;
    DType dtype;
};

void check_plan_io(const ITrtModule& module, const char* plan_name,
                   const std::vector<ExpectedTensor>& expected_inputs,
                   const std::vector<ExpectedTensor>& expected_outputs) {
    if (module.input_info().size() != expected_inputs.size() ||
        module.output_info().size() != expected_outputs.size()) {
        throw std::runtime_error(std::string("mirage ") + plan_name +
                                 " engine binding count does not match runtime.json");
    }
    for (const auto& t : expected_inputs) {
        if (!module.has_input(t.name) || module.has_output(t.name) ||
            module.tensor_shape(t.name) != t.shape || module.tensor_dtype(t.name) != t.dtype) {
            throw std::runtime_error(std::string("mirage ") + plan_name + " engine input " +
                                     t.name + " does not match runtime.json");
        }
    }
    for (const auto& t : expected_outputs) {
        if (!module.has_output(t.name) || module.has_input(t.name) ||
            module.tensor_shape(t.name) != t.shape || module.tensor_dtype(t.name) != t.dtype) {
            throw std::runtime_error(std::string("mirage ") + plan_name + " engine output " +
                                     t.name + " does not match runtime.json");
        }
    }
}

ModuleExternalBinding binding(const char* name, DeviceTensor& tensor) {
    return {name, tensor.data(), tensor.nbytes()};
}

std::unique_ptr<ITrtModule> load(IBackend& backend, const std::vector<char>& plan,
                                 const std::vector<ModuleExternalBinding>& bindings,
                                 const char* name) {
    auto module = bindings.empty()
                      ? backend.create_module(plan.data(), plan.size(), ModuleCreateOptions{})
                      : backend.create_module_prebound(plan.data(), plan.size(),
                                                       ModuleCreateOptions{}, bindings);
    if (!module || !module->ok())
        throw std::runtime_error(std::string("mirage ") + name + " engine failed to load");
    return module;
}

} // namespace

RuntimeConfig parse_runtime_config(const std::vector<char>& data) {
    const auto json = parse_json_strict(data, "runtime.json", kMaxRuntimeJsonBytes);
    RuntimeConfig cfg;
    const auto& prec = json.at("precision");
    if (!prec.is_string() || prec.get<std::string>() != "fp32")
        throw std::runtime_error("mirage runtime.json names an unsupported precision");

    cfg.canvas = require_int32(json, "canvas", 512, 512);
    cfg.dim = require_int32(json, "dim", 512, 512);
    cfg.dense_dim = require_int32(json, "dense_dim", 128, 128);
    cfg.coarse_grid = require_int32(json, "coarse_grid", 16, 16);
    cfg.max_objects = require_int32(json, "max_objects", 64, 64);
    cfg.max_text_lines = require_int32(json, "max_text_lines", 32, 32);
    cfg.max_memory_length = require_int32(json, "max_memory_length", 352, 352);
    cfg.dec_layers = require_int32(json, "dec_layers", 1, 256);
    cfg.dec_q_heads = require_int32(json, "dec_q_heads", 1, 512);
    cfg.dec_kv_heads = require_int32(json, "dec_kv_heads", 1, 512);
    cfg.dec_qk_dim = require_int32(json, "dec_qk_dim", 2, 512);
    cfg.dec_v_dim = require_int32(json, "dec_v_dim", 1, 512);
    cfg.dec_taps = require_int32(json, "dec_taps", 3, 3);
    cfg.engram_sites =
        require_int32_array(json.at("engram_sites"), "runtime.json.engram_sites", 0, 255);
    cfg.engram_orders =
        require_int32_array(json.at("engram_orders"), "runtime.json.engram_orders", 2, 16);
    cfg.engram_slots = require_int32(json, "engram_slots", 18432, 18432);
    cfg.engram_hashes = require_int32(json, "engram_hashes", 1, 64);
    cfg.engram_taps = require_int32(json, "engram_taps", 4, 4);
    cfg.engram_dilation = require_int32(json, "engram_dilation", 3, 3);
    cfg.vocab_size = require_int32(json, "vocab_size", 1, 1 << 20);
    cfg.ref_base = require_int32(json, "ref_base", 1, cfg.vocab_size);
    cfg.lang_tag_start = require_int32(json, "lang_tag_start", 1, cfg.ref_base);
    cfg.pad_id = require_int32(json, "pad_id", 0, cfg.ref_base - 1);
    cfg.eos_id = require_int32(json, "eos_id", 0, cfg.ref_base - 1);
    cfg.bos_id = require_int32(json, "bos_id", 0, cfg.ref_base - 1);
    cfg.unk_id = require_int32(json, "unk_id", 0, cfg.ref_base - 1);
    cfg.max_sequence_length = require_int32(json, "max_sequence_length", 2, 1 << 16);
    cfg.default_conf = require_prob(json, "default_conf");
    cfg.default_text_conf = require_prob(json, "default_text_conf");

    const auto& lp = json.at("language_prefixes");
    if (!lp.is_object())
        throw std::runtime_error("mirage runtime.json.language_prefixes must be an object");
    for (auto it = lp.begin(); it != lp.end(); ++it) {
        cfg.language_prefixes.emplace(
            it.key(), require_int32_array(it.value(), "runtime.json.language_prefixes." + it.key(),
                                          0, cfg.ref_base - 1));
    }

    if (cfg.dec_q_heads % cfg.dec_kv_heads != 0 || cfg.dec_q_heads * cfg.dec_v_dim != cfg.dim ||
        cfg.dec_qk_dim % 2 != 0)
        throw std::runtime_error("mirage runtime.json has invalid decoder head layout");
    if (cfg.engram_sites.empty() || cfg.engram_orders.empty() ||
        cfg.language_prefixes.find("en") == cfg.language_prefixes.end())
        throw std::runtime_error(
            "mirage runtime.json is missing required engram or language entries");
    for (std::size_t i = 0; i < cfg.engram_sites.size(); ++i) {
        if (cfg.engram_sites[i] >= cfg.dec_layers)
            throw std::runtime_error("mirage runtime.json engram_site exceeds dec_layers");
        if (i > 0 && cfg.engram_sites[i] <= cfg.engram_sites[i - 1])
            throw std::runtime_error(
                "mirage runtime.json engram_sites must be strictly increasing");
    }
    if (static_cast<std::int64_t>(cfg.engram_orders.size()) * cfg.engram_hashes * 128 != cfg.dim)
        throw std::runtime_error("mirage runtime.json engram table width does not match dim");
    if (cfg.max_memory_length !=
        cfg.coarse_grid * cfg.coarse_grid + cfg.max_objects + cfg.max_text_lines)
        throw std::runtime_error("mirage runtime.json memory length does not match grid + slots");
    if (cfg.vocab_size != cfg.ref_base + cfg.max_objects + cfg.max_text_lines)
        throw std::runtime_error("mirage runtime.json vocab_size does not match ref_base + slots");
    if (cfg.eos_id >= cfg.lang_tag_start || cfg.eos_id == cfg.pad_id || cfg.eos_id == cfg.bos_id ||
        cfg.eos_id == cfg.unk_id)
        throw std::runtime_error("mirage runtime.json eos_id must be selectable during decoding");
    for (const auto& [lang, prefix] : cfg.language_prefixes) {
        if (prefix.empty() || static_cast<std::int32_t>(prefix.size()) >= cfg.max_sequence_length)
            throw std::runtime_error("mirage runtime.json has invalid prefix for language " + lang);
        for (const std::int32_t tok : prefix) {
            if (tok == cfg.unk_id)
                throw std::runtime_error("mirage runtime.json prefix for language " + lang +
                                         " contains unknown token id");
        }
    }
    validate_buffer_geometry(cfg);
    return cfg;
}

TokenizerData parse_tokenizer_data(const std::vector<char>& data) {
    const auto json = parse_json_strict(data, "tokenizer.json", kMaxTokenizerJsonBytes);
    TokenizerData td;
    const auto& pieces = json.at("pieces");
    if (!pieces.is_array() || pieces.empty())
        throw std::runtime_error("mirage tokenizer.json.pieces must be a non-empty array");
    td.pieces.reserve(pieces.size());
    std::unordered_set<std::string> seen_pieces;
    for (const auto& item : pieces) {
        if (!item.is_string() || item.get_ref<const std::string&>().empty())
            throw std::runtime_error(
                "mirage tokenizer.json.pieces entries must be non-empty strings");
        const auto& piece = item.get_ref<const std::string&>();
        if (!seen_pieces.insert(piece).second)
            throw std::runtime_error("mirage tokenizer.json contains duplicate piece: " + piece);
        td.pieces.push_back(piece);
    }
    td.types = require_int32_array(json.at("types"), "tokenizer.json.types", 0, 16);
    if (td.types.size() != td.pieces.size())
        throw std::runtime_error("mirage tokenizer.json has mismatched pieces and types");
    const std::int64_t max_id = static_cast<std::int64_t>(td.pieces.size()) - 1;
    td.pad_id = require_int32_value(json.at("pad_id"), "tokenizer.json.pad_id", 0, max_id);
    td.eos_id = require_int32_value(json.at("eos_id"), "tokenizer.json.eos_id", 0, max_id);
    td.bos_id = require_int32_value(json.at("bos_id"), "tokenizer.json.bos_id", 0, max_id);
    td.unk_id = require_int32_value(json.at("unk_id"), "tokenizer.json.unk_id", 0, max_id);
    if (!json.at("add_dummy_prefix").is_boolean() || !json.at("byte_fallback").is_boolean())
        throw std::runtime_error("mirage tokenizer.json boolean flags are invalid");
    td.add_dummy_prefix = json.at("add_dummy_prefix").get<bool>();
    td.byte_fallback = json.at("byte_fallback").get<bool>();
    std::unordered_set<unsigned char> seen_bytes;
    for (std::size_t i = 0; i < td.pieces.size(); ++i) {
        if (td.types[i] == 4) {
            unsigned char byte = 0;
            if (!parse_strict_byte_piece(td.pieces[i], byte) || !seen_bytes.insert(byte).second)
                throw std::runtime_error(
                    "mirage tokenizer.json has invalid or duplicate byte piece: " + td.pieces[i]);
        }
    }
    if (td.byte_fallback && seen_bytes.size() != 256)
        throw std::runtime_error(
            "mirage tokenizer.json enables byte_fallback without all 256 byte pieces");
    return td;
}

void validate_engines(const ITrtModule& encoder, const ITrtModule& cross_kv,
                      const ITrtModule& decoder, const RuntimeConfig& c) {
    const std::int64_t coarse = static_cast<std::int64_t>(c.coarse_grid) * c.coarse_grid;
    const std::int64_t max_slots = static_cast<std::int64_t>(c.max_objects + c.max_text_lines);
    const std::int64_t layers = c.dec_layers;
    const std::int64_t qh = c.dec_q_heads, kvh = c.dec_kv_heads;
    const std::int64_t qkd = c.dec_qk_dim, vd = c.dec_v_dim;
    const std::int64_t cap = c.max_sequence_length;
    const std::int64_t htaps = c.dec_taps - 1;
    const std::int64_t sites = static_cast<std::int64_t>(c.engram_sites.size());
    const std::int64_t tables = static_cast<std::int64_t>(c.engram_orders.size()) * c.engram_hashes;
    const std::int64_t ev_hist = static_cast<std::int64_t>(c.engram_taps - 1) * c.engram_dilation;

    check_plan_io(encoder, "encoder",
                  {
                      {"canvas", {1, 3, c.canvas, c.canvas}, DType::kFloat32},
                      {"valid_grid", {2}, DType::kInt32},
                  },
                  {
                      {"encoder_memory", {coarse, c.dim}, DType::kFloat32},
                      {"dense_map", {64, 64, c.dense_dim}, DType::kFloat32},
                      {"det_map", {64, 64, 10}, DType::kFloat32},
                  });

    check_plan_io(cross_kv, "cross_kv",
                  {
                      {"encoder_memory", {coarse, c.dim}, DType::kFloat32},
                      {"slot_features", {max_slots, c.dense_dim + 64}, DType::kFloat32},
                      {"slot_pooled", {max_slots, c.dim}, DType::kFloat32},
                      {"slot_ref_ids", {max_slots}, DType::kInt32},
                  },
                  {
                      {"cross_key", {layers, qh, c.max_memory_length, qkd}, DType::kFloat32},
                      {"cross_value", {layers, qh, c.max_memory_length, vd}, DType::kFloat32},
                  });

    check_plan_io(decoder, "decoder",
                  {
                      {"token_id", {1}, DType::kInt32},
                      {"position", {1}, DType::kInt32},
                      {"engram_ids", {sites, tables}, DType::kInt32},
                      {"engram_valid", {sites, tables, 1}, DType::kFloat32},
                      {"cross_key", {layers, qh, c.max_memory_length, qkd}, DType::kFloat32},
                      {"cross_value", {layers, qh, c.max_memory_length, vd}, DType::kFloat32},
                      {"cross_valid", {1, 1, 1, c.max_memory_length}, DType::kInt32},
                      {"cache_key", {layers, kvh, cap, qkd}, DType::kFloat32},
                      {"cache_value", {layers, kvh, cap, vd}, DType::kFloat32},
                      {"prev_q", {layers, htaps, qh * qkd}, DType::kFloat32},
                      {"prev_k", {layers, htaps, kvh * qkd}, DType::kFloat32},
                      {"prev_v", {layers, htaps, kvh * vd}, DType::kFloat32},
                      {"prev_ev", {sites, ev_hist, c.dim}, DType::kFloat32},
                  },
                  {
                      {"logits", {1, c.vocab_size}, DType::kFloat32},
                      {"new_key", {layers, kvh, 1, qkd}, DType::kFloat32},
                      {"new_value", {layers, kvh, 1, vd}, DType::kFloat32},
                      {"next_prev_q", {layers, htaps, qh * qkd}, DType::kFloat32},
                      {"next_prev_k", {layers, htaps, kvh * qkd}, DType::kFloat32},
                      {"next_prev_v", {layers, htaps, kvh * vd}, DType::kFloat32},
                      {"next_prev_ev", {sites, ev_hist, c.dim}, DType::kFloat32},
                  });
}

void validate_runtime_and_tokenizer(const RuntimeConfig& config, const TokenizerData& tok_data) {
    if (tok_data.pad_id != config.pad_id || tok_data.eos_id != config.eos_id ||
        tok_data.bos_id != config.bos_id || tok_data.unk_id != config.unk_id)
        throw std::runtime_error("mirage tokenizer.json special IDs do not match runtime.json");
    if (static_cast<std::int32_t>(tok_data.pieces.size()) != config.ref_base)
        throw std::runtime_error("mirage tokenizer size does not match runtime.json ref_base");
    for (const auto& [lang, prefix] : config.language_prefixes) {
        if (lang.empty())
            throw std::runtime_error("mirage runtime.json language key must be non-empty");
        for (const unsigned char ch : lang) {
            if (ch < 'a' || ch > 'z')
                throw std::runtime_error(
                    "mirage runtime.json language key must be lowercase ASCII: " + lang);
        }
        if (prefix.empty() || prefix[0] < 0 ||
            static_cast<std::size_t>(prefix[0]) >= tok_data.pieces.size())
            throw std::runtime_error("mirage runtime.json prefix tag out of range for language " +
                                     lang);
        const std::string expected_tag = "<|" + lang + "|>";
        if (tok_data.pieces[static_cast<std::size_t>(prefix[0])] != expected_tag)
            throw std::runtime_error("mirage runtime.json prefix for language " + lang +
                                     " must start with " + expected_tag);
        if (lang == "en" && prefix[0] != config.lang_tag_start)
            throw std::runtime_error(
                "mirage runtime.json lang_tag_start must equal the English prefix tag id");
        if (prefix[0] < config.lang_tag_start)
            throw std::runtime_error("mirage runtime.json language tag for " + lang +
                                     " falls below lang_tag_start");
    }
}

} // namespace trtmc::mirage

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::mirage;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("mirage does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImagesTextToText::kTask)
        throw std::runtime_error("mirage bundle declares an unsupported task: " +
                                 context.reader.info().task);
    auto config =
        parse_runtime_config(require_section(context.reader, "runtime.json", kMaxRuntimeJsonBytes));
    auto tok_data = parse_tokenizer_data(
        require_section(context.reader, "tokenizer.json", kMaxTokenizerJsonBytes));
    validate_runtime_and_tokenizer(config, tok_data);
    MirageDetokenizer detokenizer(std::move(tok_data));

    int device_id = -1;
    const auto dev_status = cudaGetDevice(&device_id);
    if (dev_status != cudaSuccess)
        throw std::runtime_error(std::string("mirage querying CUDA device: ") +
                                 cudaGetErrorString(dev_status));

    auto buffers = std::make_unique<RuntimeBuffers>(allocate_buffers(config));
    std::unique_ptr<trtmc::ITrtModule> encoder;
    {
        const auto encoder_plan = require_section(context.reader, "encoder.plan", kMaxPlanBytes);
        encoder = load(context.backend, encoder_plan, {}, "encoder");
    }
    std::unique_ptr<trtmc::ITrtModule> cross_kv;
    {
        const auto cross_kv_plan = require_section(context.reader, "cross_kv.plan", kMaxPlanBytes);
        cross_kv = load(context.backend, cross_kv_plan,
                        {binding("cross_key", buffers->cross_key),
                         binding("cross_value", buffers->cross_value)},
                        "cross_kv");
    }
    std::unique_ptr<trtmc::ITrtModule> decoder;
    {
        const auto decoder_plan = require_section(context.reader, "decoder.plan", kMaxPlanBytes);
        decoder = load(
            context.backend, decoder_plan,
            {binding("cross_key", buffers->cross_key), binding("cross_value", buffers->cross_value),
             binding("cache_key", buffers->cache_key), binding("cache_value", buffers->cache_value),
             binding("prev_q", buffers->prev_q), binding("prev_k", buffers->prev_k),
             binding("prev_v", buffers->prev_v), binding("prev_ev", buffers->prev_ev),
             binding("new_key", buffers->new_key), binding("new_value", buffers->new_value),
             binding("next_prev_q", buffers->next_prev_q),
             binding("next_prev_k", buffers->next_prev_k),
             binding("next_prev_v", buffers->next_prev_v),
             binding("next_prev_ev", buffers->next_prev_ev)},
            "decoder");
    }
    validate_engines(*encoder, *cross_kv, *decoder, config);
    return new MiragePipeline(std::move(config), std::move(buffers), std::move(encoder),
                              std::move(cross_kv), std::move(decoder), std::move(detokenizer),
                              device_id);
}
