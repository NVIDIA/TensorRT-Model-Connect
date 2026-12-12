/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llama4/runtime/json.h"
#include "families/llama4/runtime/kv_cache.h"
#include "families/llama4/runtime/preprocess.h"
#include "families/llama4/runtime/prompt.h"
#include "families/llama4/runtime/tokenizer.h"
#include "trtmc/bundle.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <vector>

namespace trtmc::llama4 {
namespace {

using Id = std::int32_t;
using Json = nlohmann::json;

struct StageDescriptor {
    std::string plan;
    Id start_layer;
    Id end_layer;
};

struct RuntimeConfig {
    Id capacity{};
    Id chunk{};
    Id hidden_size{};
    Id vocab_size{};
    Id tokenizer_vocab_size{};
    Id num_layers{};
    Id kv_heads{};
    Id head_dim{};
    PreprocessConfig preprocess{};
    PromptSpecialIds specials{};
    std::unordered_set<Id> eos_ids;
    std::vector<StageDescriptor> stages;
};

const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::int64_t{64}, "Maximum generated tokens"},
    {"do_sample", internal::ConfigKind::Bool, false, "Greedy decoding only"},
};

Id read_int(const Json& obj, const char* key, Id min_v, Id max_v) {
    const auto& v = obj.at(key);
    if (!v.is_number_unsigned() || v.get<std::uint64_t>() < static_cast<std::uint64_t>(min_v) ||
        v.get<std::uint64_t>() > static_cast<std::uint64_t>(max_v))
        throw std::invalid_argument(std::string("Invalid Llama 4 runtime integer: ") + key);
    return v.get<Id>();
}

float read_finite_float(const Json& v, const char* name) {
    if (!v.is_number())
        throw std::invalid_argument(std::string("Invalid Llama 4 runtime float: ") + name);
    const double d = v.get<double>();
    if (!std::isfinite(d) || std::abs(d) > static_cast<double>(std::numeric_limits<float>::max()))
        throw std::invalid_argument(std::string("Non-finite Llama 4 runtime float: ") + name);
    return static_cast<float>(d);
}

std::array<float, 3> read_float3(const Json& obj, const char* key, bool positive) {
    const auto& arr = obj.at(key);
    if (!arr.is_array() || arr.size() != 3)
        throw std::invalid_argument(std::string("Invalid Llama 4 float[3]: ") + key);
    std::array<float, 3> out{};
    for (std::size_t i = 0; i < 3; ++i) {
        out[i] = read_finite_float(arr[i], key);
        if (positive && out[i] <= 0.0F)
            throw std::invalid_argument(std::string("Llama 4 field must be positive: ") + key);
    }
    return out;
}

RuntimeConfig read_runtime_config(const BundleReader& reader) {
    const auto* entry = reader.find_section("runtime.json");
    if (!entry || entry->length == 0 || entry->length > 65536)
        throw std::runtime_error("Invalid Llama 4 runtime.json section");
    const auto raw = reader.read_section("runtime.json");
    const auto j = parse_no_duplicates({raw.data(), raw.size()});
    if (!j.is_object() || read_int(j, "schema_version", 1, 1) != 1)
        throw std::runtime_error("Unsupported Llama 4 bundle schema_version");

    RuntimeConfig cfg;
    cfg.capacity = read_int(j, "capacity", 2, 32768);
    cfg.chunk = read_int(j, "chunk", 1, cfg.capacity);
    cfg.hidden_size = read_int(j, "hidden_size", 2, 16384);
    cfg.vocab_size = read_int(j, "vocab_size", 1, 524288);
    cfg.tokenizer_vocab_size = read_int(j, "tokenizer_vocab_size", 1, cfg.vocab_size);
    cfg.num_layers = read_int(j, "num_layers", 1, 128);
    cfg.kv_heads = read_int(j, "kv_heads", 1, 256);
    cfg.head_dim = read_int(j, "head_dim", 2, 512);
    if (cfg.head_dim % 2 != 0)
        throw std::invalid_argument("Llama 4 head_dim must be even");

    cfg.preprocess.tile_size = read_int(j, "tile_size", 14, 2048);
    cfg.preprocess.max_patches = read_int(j, "max_patches", 1, 64);
    if (!j.at("resize_to_max_canvas").is_boolean())
        throw std::invalid_argument("Llama 4 resize_to_max_canvas must be boolean");
    cfg.preprocess.resize_to_max_canvas = j.at("resize_to_max_canvas").get<bool>();
    cfg.preprocess.rescale_factor = read_finite_float(j.at("rescale_factor"), "rescale_factor");
    if (cfg.preprocess.rescale_factor <= 0.0F)
        throw std::invalid_argument("Llama 4 rescale_factor must be positive");
    cfg.preprocess.image_mean = read_float3(j, "image_mean", false);
    cfg.preprocess.image_std = read_float3(j, "image_std", true);
    validate_preprocess_config(cfg.preprocess);

    const Id tok_max = cfg.tokenizer_vocab_size - 1;
    cfg.specials.bos = read_int(j, "bos_token_id", 0, tok_max);
    cfg.specials.header_start = read_int(j, "header_start_id", 0, tok_max);
    cfg.specials.header_end = read_int(j, "header_end_id", 0, tok_max);
    cfg.specials.eot = read_int(j, "eot_token_id", 0, tok_max);
    cfg.specials.boi = read_int(j, "boi_token_id", 0, tok_max);
    cfg.specials.eoi = read_int(j, "eoi_token_id", 0, tok_max);
    cfg.specials.image_placeholder = read_int(j, "image_placeholder_id", 0, tok_max);
    cfg.specials.patch = read_int(j, "patch_token_id", 0, tok_max);
    cfg.specials.tile_x_sep = read_int(j, "tile_x_separator_id", 0, tok_max);
    cfg.specials.tile_y_sep = read_int(j, "tile_y_separator_id", 0, tok_max);
    cfg.specials.tokens_per_tile = read_int(j, "tokens_per_tile", 1, 16384);

    const auto& eos_arr = j.at("eos_token_ids");
    if (!eos_arr.is_array() || eos_arr.empty())
        throw std::invalid_argument("Llama 4 eos_token_ids must be a non-empty array");
    for (const auto& item : eos_arr) {
        if (!item.is_number_unsigned() ||
            item.get<std::uint64_t>() >= static_cast<std::uint64_t>(cfg.tokenizer_vocab_size))
            throw std::invalid_argument("Invalid Llama 4 eos_token_ids entry");
        if (!cfg.eos_ids.insert(item.get<Id>()).second)
            throw std::invalid_argument("Duplicate Llama 4 eos_token_ids entry");
    }

    const auto& stages = j.at("stages");
    if (!stages.is_array() || stages.empty() || stages.size() > 64)
        throw std::invalid_argument("Invalid Llama 4 decoder stages list");
    Id expected_start = 0;
    std::set<std::string> seen_plans;
    for (const auto& st : stages) {
        if (!st.is_object() || !st.at("plan").is_string())
            throw std::invalid_argument("Invalid Llama 4 stage descriptor");
        const auto plan = st.at("plan").get<std::string>();
        const Id start = read_int(st, "start_layer", 0, cfg.num_layers - 1);
        const Id end = read_int(st, "end_layer", 1, cfg.num_layers);
        if (plan.empty() || !seen_plans.insert(plan).second || start != expected_start ||
            end <= start)
            throw std::invalid_argument("Llama 4 decoder stages must partition [0, num_layers)");
        cfg.stages.push_back({plan, start, end});
        expected_start = end;
    }
    if (expected_start != cfg.num_layers)
        throw std::invalid_argument("Llama 4 decoder stages do not cover all layers");
    return cfg;
}

void require_tensor(const ITrtModule& module, const std::string& name, bool is_input, DType dtype,
                    const std::vector<std::int64_t>& shape) {
    if (!(is_input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_dtype(name) != dtype || module.tensor_shape(name) != shape)
        throw std::runtime_error("Llama 4 engine tensor mismatch: " + name);
}

void validate_vision(const ITrtModule& module, const RuntimeConfig& cfg) {
    if (module.input_info().size() != 1 || module.output_info().size() != 1)
        throw std::runtime_error("Invalid Llama 4 vision engine binding count");
    require_tensor(module, "pixel_values", true, DType::kBFloat16,
                   {1, 3, cfg.preprocess.tile_size, cfg.preprocess.tile_size});
    require_tensor(module, "image_features", false, DType::kBFloat16,
                   {cfg.specials.tokens_per_tile, cfg.hidden_size});
}

void validate_stage(const ITrtModule& module, const RuntimeConfig& cfg, const StageDescriptor& st,
                    bool is_last, Id max_rows) {
    const auto layer_count = static_cast<std::size_t>(st.end_layer - st.start_layer);
    if (module.input_info().size() != layer_count * 2 + 5 ||
        module.output_info().size() != layer_count * 2 + 1 ||
        module.optimization_profile_count() != 2)
        throw std::runtime_error("Invalid Llama 4 stage engine tensor inventory or profile count");
    for (const auto* name : {"cache_write_indices", "key_value_lengths"})
        require_tensor(module, name, true, DType::kInt32, {1});

    const auto check_dyn = [&](const char* name, DType dtype,
                               const std::vector<std::int64_t>& min_s,
                               const std::vector<std::int64_t>& max_s) {
        if (!module.has_input(name) || module.tensor_dtype(name) != dtype ||
            !module.input_is_dynamic(name) ||
            module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMin) !=
                min_s ||
            module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMax) !=
                max_s)
            throw std::runtime_error(std::string("Invalid Llama 4 stage profile for ") + name);
    };
    check_dyn("hidden", DType::kBFloat16, {1, cfg.hidden_size}, {max_rows, cfg.hidden_size});
    check_dyn("position_id", DType::kInt32, {1}, {max_rows});
    check_dyn("key_positions", DType::kInt32, {1}, {cfg.capacity});

    if (is_last) {
        require_tensor(module, "logits", false, DType::kFloat32, {1, cfg.vocab_size});
    } else {
        require_tensor(module, "next_hidden", false, DType::kBFloat16, {max_rows, cfg.hidden_size});
    }
    const std::vector<std::int64_t> kv_shape{1, cfg.kv_heads, cfg.capacity, cfg.head_dim};
    for (Id layer = st.start_layer; layer < st.end_layer; ++layer) {
        const auto suffix = std::to_string(layer);
        for (const auto* kind : {"k_", "v_"}) {
            require_tensor(module, std::string("cache_") + kind + suffix, true, DType::kBFloat16,
                           kv_shape);
            require_tensor(module, std::string("present_") + kind + suffix, false, DType::kBFloat16,
                           kv_shape);
        }
    }
}

struct StageRuntime {
    BackendDualProfileModules modules;
    std::unique_ptr<StageKvCache> cache;
};

class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(RuntimeConfig config, std::unique_ptr<Tokenizer> tokenizer,
             std::vector<std::uint16_t> embeddings, std::unique_ptr<ITrtModule> vision,
             std::vector<StageRuntime> stages)
        : config_(std::move(config)), tokenizer_(std::move(tokenizer)),
          embeddings_(std::move(embeddings)), vision_(std::move(vision)),
          stages_(std::move(stages)), cursor_(config_.capacity) {}

    const char* task() const noexcept override { return "images_text_to_text"; }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImagesTextToText>(*this, kFields)};
    }

    internal::TextResult run(const internal::ImagesTextToTextRequest& request,
                             internal::ConfigView supplied) override {
        internal::validate_config(kFields, supplied);
        const auto max_new =
            *internal::config_get<std::int64_t>(supplied, kFields, "max_new_tokens");
        const auto do_sample = *internal::config_get<bool>(supplied, kFields, "do_sample");
        if (do_sample)
            throw std::invalid_argument("Llama 4 supports greedy decoding only (do_sample=false)");
        if (max_new < 1 || max_new >= config_.capacity)
            throw std::invalid_argument("Llama 4 max_new_tokens is outside the sequence capacity");

        const auto max_prompt = static_cast<std::size_t>(config_.capacity - max_new);
        auto prompt = encode_images_text_prompt(request, *tokenizer_, config_.specials,
                                                config_.preprocess, max_prompt);
        if (prompt.token_ids.empty())
            throw std::invalid_argument("Llama 4 encoded prompt must not be empty");

        const std::size_t width = static_cast<std::size_t>(config_.hidden_size);
        std::vector<std::uint16_t> prompt_embeds(prompt.token_ids.size() * width);
        for (std::size_t i = 0; i < prompt.token_ids.size(); ++i) {
            const Id tok = prompt.token_ids[i];
            if (tok < 0 || tok >= config_.vocab_size)
                throw std::runtime_error("Llama 4 prompt token outside embedding table");
            std::copy_n(embeddings_.data() + static_cast<std::size_t>(tok) * width, width,
                        prompt_embeds.data() + i * width);
        }

        const std::lock_guard<std::mutex> lock(mutex_);
        if (!vision_ || !vision_->ok())
            throw std::runtime_error("Llama 4 vision engine is unavailable");
        for (const auto& st : stages_) {
            if (!st.modules.prefill || !st.modules.decode || !st.modules.prefill->ok() ||
                !st.modules.decode->ok())
                throw std::runtime_error("Llama 4 decoder stage engine is unavailable");
        }
        if (prompt.total_tiles > 0) {
            const std::size_t tile_elems = static_cast<std::size_t>(3) *
                                           config_.preprocess.tile_size *
                                           config_.preprocess.tile_size;
            const std::size_t feat_rows =
                static_cast<std::size_t>(config_.specials.tokens_per_tile);
            std::vector<std::uint16_t> visual_embeds;
            visual_embeds.reserve(prompt.total_tiles * feat_rows * width);
            for (const auto& img : prompt.images) {
                for (int t = 0; t < img.num_tiles; ++t) {
                    auto* tile_ptr = const_cast<std::uint16_t*>(
                        img.tiles_bf16.data() + static_cast<std::size_t>(t) * tile_elems);
                    const auto out = vision_->forward(
                        {{"pixel_values",
                          Tensor{tile_ptr,
                                 {1, 3, config_.preprocess.tile_size, config_.preprocess.tile_size},
                                 DType::kBFloat16}}});
                    const auto& feat = out.at("image_features");
                    if (!feat.data || feat.dtype != DType::kBFloat16 ||
                        feat.shape != std::vector<std::int64_t>{config_.specials.tokens_per_tile,
                                                                config_.hidden_size})
                        throw std::runtime_error("Invalid Llama 4 vision output tensor");
                    const auto* src = static_cast<const std::uint16_t*>(feat.data);
                    visual_embeds.insert(visual_embeds.end(), src, src + feat_rows * width);
                }
            }
            std::size_t patch_cursor = 0;
            const std::size_t expected_patches = prompt.total_tiles * feat_rows;
            for (std::size_t i = 0; i < prompt.token_ids.size(); ++i) {
                if (prompt.token_ids[i] == config_.specials.patch) {
                    if (patch_cursor >= expected_patches)
                        throw std::runtime_error("Llama 4 patch placeholder count overflow");
                    std::copy_n(visual_embeds.data() + patch_cursor * width, width,
                                prompt_embeds.data() + i * width);
                    ++patch_cursor;
                }
            }
            if (patch_cursor != expected_patches)
                throw std::runtime_error(
                    "Llama 4 visual feature count disagrees with patch tokens");
        }

        cursor_.reset();
        Id next = 0;
        const auto total_prompt = static_cast<Id>(prompt.token_ids.size());
        for (Id offset = 0; offset < total_prompt;) {
            const Id step_rows = std::min(config_.chunk, total_prompt - offset);
            next = run_step(prompt_embeds.data() + static_cast<std::size_t>(offset) * width,
                            step_rows, true);
            offset += step_rows;
        }

        std::vector<Id> generated;
        std::vector<std::uint16_t> token_row(width);
        for (std::int64_t step = 0; step < max_new; ++step) {
            generated.push_back(next);
            if (config_.eos_ids.count(next) != 0 || step + 1 == max_new)
                break;
            if (next < 0 || next >= config_.vocab_size)
                throw std::runtime_error("Llama 4 generated token outside embedding table");
            std::copy_n(embeddings_.data() + static_cast<std::size_t>(next) * width, width,
                        token_row.data());
            next = run_step(token_row.data(), 1, false);
        }
        std::string decoded_text = tokenizer_->decode(generated, true);
        return internal::TextResult(std::move(decoded_text), std::move(generated));
    }

  private:
    Id run_step(std::uint16_t* hidden_bf16, Id rows, bool prefill) {
        TensorMap inputs{
            {"hidden", Tensor{hidden_bf16, {rows, config_.hidden_size}, DType::kBFloat16}},
        };
        cursor_.prepare(inputs, rows);

        std::vector<std::uint16_t> stage_buf;
        for (std::size_t s = 0; s < stages_.size(); ++s) {
            ITrtModule& mod = prefill ? *stages_[s].modules.prefill : *stages_[s].modules.decode;
            const auto outputs = mod.forward(inputs);
            if (s + 1 < stages_.size()) {
                const auto& next_h = outputs.at("next_hidden");
                if (!next_h.data || next_h.dtype != DType::kBFloat16 ||
                    next_h.shape != std::vector<std::int64_t>{rows, config_.hidden_size})
                    throw std::runtime_error("Invalid Llama 4 stage next_hidden tensor");
                const std::size_t elems =
                    static_cast<std::size_t>(rows) * static_cast<std::size_t>(config_.hidden_size);
                stage_buf.resize(elems);
                std::memcpy(stage_buf.data(), next_h.data, elems * sizeof(std::uint16_t));
                inputs.at("hidden") =
                    Tensor{stage_buf.data(), {rows, config_.hidden_size}, DType::kBFloat16};
            } else {
                const auto& logits = outputs.at("logits");
                if (!logits.data || logits.dtype != DType::kFloat32 ||
                    logits.shape != std::vector<std::int64_t>{1, config_.vocab_size})
                    throw std::runtime_error("Invalid Llama 4 logits tensor");
                const auto* vals = static_cast<const float*>(logits.data);
                if (!std::all_of(vals, vals + config_.vocab_size,
                                 [](float x) { return std::isfinite(x); }))
                    throw std::runtime_error("Llama 4 returned non-finite logits");
                const Id token = static_cast<Id>(
                    std::max_element(vals, vals + config_.tokenizer_vocab_size) - vals);
                cursor_.commit(rows);
                return token;
            }
        }
        throw std::logic_error("Llama 4 has no decoder stages");
    }

    RuntimeConfig config_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::vector<std::uint16_t> embeddings_;
    std::unique_ptr<ITrtModule> vision_;
    std::vector<StageRuntime> stages_;
    KvCursor cursor_;
    std::mutex mutex_;
};

} // namespace

ITask* create(const FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("llama4 does not support --kv-cache-size");
    if (context.reader.info().task != "images_text_to_text" ||
        std::string_view(context.backend.name()) != "trt")
        throw std::invalid_argument("Llama 4 requires TensorRT images_text_to_text");

    auto cfg = read_runtime_config(context.reader);

    const auto* tok_entry = context.reader.find_section("tokenizer.json");
    if (!tok_entry || tok_entry->length == 0 || tok_entry->length > (128ULL << 20))
        throw std::runtime_error("Invalid Llama 4 tokenizer.json section");
    const auto tok_bytes = context.reader.read_section("tokenizer.json");
    auto tokenizer = std::make_unique<Tokenizer>(
        std::string_view(tok_bytes.data(), tok_bytes.size()), cfg.vocab_size);
    if (tokenizer->vocab_size() != cfg.tokenizer_vocab_size ||
        tokenizer->bos_id() != cfg.specials.bos)
        throw std::invalid_argument("Llama 4 tokenizer disagrees with runtime.json");
    const std::array<std::pair<const char*, Id>, 10> control_checks{{
        {"<|begin_of_text|>", cfg.specials.bos},
        {"<|header_start|>", cfg.specials.header_start},
        {"<|header_end|>", cfg.specials.header_end},
        {"<|eot|>", cfg.specials.eot},
        {"<|image_start|>", cfg.specials.boi},
        {"<|image_end|>", cfg.specials.eoi},
        {"<|image|>", cfg.specials.image_placeholder},
        {"<|patch|>", cfg.specials.patch},
        {"<|tile_x_separator|>", cfg.specials.tile_x_sep},
        {"<|tile_y_separator|>", cfg.specials.tile_y_sep},
    }};
    for (const auto& [literal, configured_id] : control_checks) {
        const auto resolved = tokenizer->special_token_id(literal);
        if (!resolved.has_value() || *resolved != configured_id)
            throw std::invalid_argument(std::string("Llama 4 control token mismatch: ") + literal);
    }

    const std::uint64_t embed_elems =
        static_cast<std::uint64_t>(cfg.vocab_size) * static_cast<std::uint64_t>(cfg.hidden_size);
    const std::uint64_t expected_embed_bytes = embed_elems * sizeof(std::uint16_t);
    const auto* embed_entry = context.reader.find_section("embeddings.bf16");
    if (!embed_entry || embed_entry->length != expected_embed_bytes)
        throw std::runtime_error("Invalid Llama 4 embeddings.bf16 section size");
    const auto embed_bytes = context.reader.read_section("embeddings.bf16");
    if (embed_bytes.size() != expected_embed_bytes)
        throw std::runtime_error("Invalid Llama 4 embeddings.bf16 section size");
    std::vector<std::uint16_t> embeddings(static_cast<std::size_t>(embed_elems));
    std::memcpy(embeddings.data(), embed_bytes.data(), embed_bytes.size());

    // Bundles are local trusted artifacts verified by BundleReader; validate section presence
    // and non-empty length before deserializing through the core TensorRT backend contract.
    const auto* vision_entry = context.reader.find_section("vision.plan");
    if (!vision_entry || vision_entry->length == 0)
        throw std::runtime_error("Invalid Llama 4 vision.plan section");
    const auto vision_plan = context.reader.read_section("vision.plan");
    auto vision = context.backend.create_module(vision_plan.data(), vision_plan.size(), {});
    if (!vision || !vision->ok())
        throw std::runtime_error("Failed to load Llama 4 vision.plan");
    validate_vision(*vision, cfg);

    std::vector<StageRuntime> stages;
    stages.reserve(cfg.stages.size());
    for (std::size_t i = 0; i < cfg.stages.size(); ++i) {
        const auto& st = cfg.stages[i];
        const auto* stage_entry = context.reader.find_section(st.plan);
        if (!stage_entry || stage_entry->length == 0)
            throw std::runtime_error("Invalid Llama 4 stage section " + st.plan);
        const auto plan = context.reader.read_section(st.plan);
        auto modules = context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
        if (!modules.prefill || !modules.decode || !modules.prefill->ok() || !modules.decode->ok())
            throw std::runtime_error("Failed to load Llama 4 stage engine " + st.plan);
        const bool is_last = (i + 1 == cfg.stages.size());
        validate_stage(*modules.prefill, cfg, st, is_last, cfg.chunk);
        validate_stage(*modules.decode, cfg, st, is_last, 1);
        auto cache = std::make_unique<StageKvCache>(st.start_layer, st.end_layer, cfg.kv_heads,
                                                    cfg.head_dim, cfg.capacity, DType::kBFloat16,
                                                    modules.decode->stream());
        if (!cache->ok())
            throw std::runtime_error("Failed to allocate Llama 4 KV cache for " + st.plan);
        cache->bind(*modules.prefill);
        cache->bind(*modules.decode);
        stages.push_back({std::move(modules), std::move(cache)});
    }

    return new Pipeline(std::move(cfg), std::move(tokenizer), std::move(embeddings),
                        std::move(vision), std::move(stages));
}

} // namespace trtmc::llama4

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return trtmc::llama4::create(context);
}
