/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/neomme/runtime/pipeline.h"

#include "families/neomme/runtime/strict_json.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>
#include <variant>

namespace trtmc::neomme {

namespace {

constexpr std::int32_t kMinSeqLen = 4;
constexpr std::int32_t kMaxSupportedSeqLen = 4096;

void check_all_finite(const float* values, std::size_t count, const char* label) {
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(values[i]))
            throw std::runtime_error(std::string("neomme engine returned non-finite ") + label);
    }
}

void validate_1d_dynamic_i32_input(const ITrtModule& engine, const char* name,
                                   std::int64_t max_len) {
    if (!engine.has_input(name) || engine.tensor_dtype(name) != DType::kInt32 ||
        !engine.input_is_dynamic(name) || engine.input_rank(name) != 1) {
        throw std::runtime_error(std::string("neomme engine invalid int32 1D input: ") + name);
    }
    const auto min_s = engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin);
    const auto max_s = engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax);
    if (min_s != std::vector<std::int64_t>{1} || max_s != std::vector<std::int64_t>{max_len}) {
        throw std::runtime_error(std::string("neomme engine profile mismatch on input: ") + name);
    }
}

} // namespace

RuntimeConfig parse_runtime_config(const char* data, std::size_t size) {
    const auto root = parse_strict_json_object(data, size, "neomme runtime.json");
    if (require_json_int32(root, "schema_version", 1, 1, "neomme runtime.json") != 1)
        throw std::runtime_error("neomme unsupported runtime.json schema_version");

    RuntimeConfig cfg;
    cfg.precision = require_json_string(root, "precision", "neomme runtime.json");
    if (cfg.precision != "bf16" && cfg.precision != "fp16" && cfg.precision != "fp32")
        throw std::runtime_error("neomme unsupported precision in runtime.json");
    if (require_json_int32(root, "tensor_parallel_size", 1, 1, "neomme runtime.json") != 1)
        throw std::runtime_error("neomme supports tensor_parallel_size=1 only");

    cfg.has_mlm_head = require_json_bool(root, "has_mlm_head", "neomme runtime.json");
    cfg.vocab_size = require_json_int32(root, "vocab_size", 16,
                                        std::numeric_limits<std::int32_t>::max(), "runtime.json");
    cfg.vocab_entries =
        require_json_int32(root, "vocab_entries", 1, cfg.vocab_size, "runtime.json");
    cfg.vocabulary_id = require_json_string(root, "vocabulary_id", "runtime.json");
    cfg.hidden_size = require_json_int32(root, "hidden_size", 1, 65536, "runtime.json");
    cfg.num_attention_heads =
        require_json_int32(root, "num_attention_heads", 1, 1024, "runtime.json");
    cfg.patch_size = require_json_int32(root, "patch_size", 1, 256, "runtime.json");
    cfg.patch_dim = require_json_int32(root, "patch_dim", 3, 3 * 256 * 256, "runtime.json");
    if (static_cast<std::int64_t>(cfg.patch_dim) !=
        3LL * static_cast<std::int64_t>(cfg.patch_size) * cfg.patch_size) {
        throw std::runtime_error("neomme runtime.json patch_dim != 3 * patch_size^2");
    }
    cfg.max_position_embeddings =
        require_json_int32(root, "max_position_embeddings", kMinSeqLen,
                           std::numeric_limits<std::int32_t>::max(), "runtime.json");
    const std::int32_t upper_seq = std::min(kMaxSupportedSeqLen, cfg.max_position_embeddings);
    cfg.max_sequence_length =
        require_json_int32(root, "max_sequence_length", kMinSeqLen, upper_seq, "runtime.json");
    const std::int32_t expected_max_patches = std::max(1, cfg.max_sequence_length - 3);
    cfg.max_patches = require_json_int32(root, "max_patches", expected_max_patches,
                                         expected_max_patches, "runtime.json");
    const std::uint64_t max_profile_floats =
        static_cast<std::uint64_t>(cfg.max_patches) * static_cast<std::uint64_t>(cfg.patch_dim) +
        static_cast<std::uint64_t>(cfg.max_sequence_length) *
            (static_cast<std::uint64_t>(cfg.hidden_size) +
             (cfg.has_mlm_head ? static_cast<std::uint64_t>(cfg.vocab_size) : 0ULL));
    if (max_profile_floats > 1073741824ULL)
        throw std::runtime_error("neomme runtime.json profile I/O exceeds 4 GiB budget");
    const std::uint64_t max_attn_scores = static_cast<std::uint64_t>(cfg.num_attention_heads) *
                                          static_cast<std::uint64_t>(cfg.max_sequence_length) *
                                          static_cast<std::uint64_t>(cfg.max_sequence_length);
    if (max_attn_scores > 1073741824ULL)
        throw std::runtime_error("neomme runtime.json attention score tensor exceeds 4 GiB budget");

    cfg.pad_token = require_json_string(root, "pad_token", "runtime.json");
    cfg.document_token = require_json_string(root, "document_token", "runtime.json");
    cfg.image_token = require_json_string(root, "image_token", "runtime.json");
    cfg.mask_token = require_json_string(root, "mask_token", "runtime.json");
    cfg.row_token = require_json_string(root, "row_token", "runtime.json");
    cfg.pad_token_id =
        require_json_int32(root, "pad_token_id", 0, cfg.vocab_entries - 1, "runtime.json");
    cfg.document_token_id =
        require_json_int32(root, "document_token_id", 0, cfg.vocab_entries - 1, "runtime.json");
    cfg.image_token_id =
        require_json_int32(root, "image_token_id", 0, cfg.vocab_entries - 1, "runtime.json");
    cfg.mask_token_id =
        require_json_int32(root, "mask_token_id", 0, cfg.vocab_entries - 1, "runtime.json");
    cfg.row_token_id =
        require_json_int32(root, "row_token_id", 0, cfg.vocab_entries - 1, "runtime.json");
    const std::unordered_set<std::int32_t> special_ids{cfg.pad_token_id, cfg.document_token_id,
                                                       cfg.image_token_id, cfg.mask_token_id,
                                                       cfg.row_token_id};
    if (special_ids.size() != 5U)
        throw std::runtime_error("neomme special token IDs in runtime.json must be distinct");

    if (!root.contains("preprocess") || !root.at("preprocess").is_object())
        throw std::runtime_error("neomme runtime.json missing preprocess object");
    const auto& pre = root.at("preprocess");
    cfg.preprocess.do_resize = require_json_bool(pre, "do_resize", "preprocess");
    cfg.preprocess.do_rescale = require_json_bool(pre, "do_rescale", "preprocess");
    cfg.preprocess.do_normalize = require_json_bool(pre, "do_normalize", "preprocess");
    cfg.preprocess.patch_size =
        require_json_int32(pre, "patch_size", cfg.patch_size, cfg.patch_size, "preprocess");
    cfg.preprocess.resample = require_json_int32(pre, "resample", 0, 10, "preprocess");
    cfg.preprocess.rescale_factor = require_json_finite_double(pre, "rescale_factor", "preprocess");
    if (cfg.preprocess.do_rescale) {
        constexpr double kF32MinNormal = static_cast<double>(std::numeric_limits<float>::min());
        constexpr double kF32Max = static_cast<double>(std::numeric_limits<float>::max());
        if (cfg.preprocess.rescale_factor < kF32MinNormal ||
            cfg.preprocess.rescale_factor > kF32Max) {
            throw std::runtime_error(
                "neomme preprocess.rescale_factor overflows or underflows float32");
        }
        if (cfg.preprocess.do_normalize) {
            if (cfg.preprocess.rescale_factor <= (1.0 / kF32Max)) {
                throw std::runtime_error(
                    "neomme preprocess.rescale_factor reciprocal overflows float32");
            }
            const float inv_rf_f32 = static_cast<float>(1.0 / cfg.preprocess.rescale_factor);
            if (!std::isfinite(inv_rf_f32) || inv_rf_f32 <= 0.0F) {
                throw std::runtime_error(
                    "neomme preprocess.rescale_factor reciprocal is non-finite in float32");
            }
        }
    }

    for (const char* key : {"image_mean", "image_std"}) {
        if (!pre.contains(key) || !pre.at(key).is_array() || pre.at(key).size() != 3U)
            throw std::runtime_error(std::string("neomme preprocess.") + key +
                                     " must have 3 floats");
    }
    for (std::size_t c = 0; c < 3U; ++c) {
        const auto& mv = pre.at("image_mean")[c];
        const auto& sv = pre.at("image_std")[c];
        if (mv.is_boolean() || !mv.is_number() || sv.is_boolean() || !sv.is_number())
            throw std::runtime_error("neomme preprocess mean/std elements must be numbers");
        const double mv_d = mv.get<double>();
        const double sv_d = sv.get<double>();
        if (!std::isfinite(mv_d) || !std::isfinite(sv_d) || sv_d <= 0.0)
            throw std::runtime_error("neomme preprocess mean/std must be finite with std > 0");
        const float mv_f = static_cast<float>(mv_d);
        const float sv_f = static_cast<float>(sv_d);
        if (!std::isfinite(mv_f) || !std::isfinite(sv_f) || sv_f <= 0.0F)
            throw std::runtime_error("neomme preprocess mean/std overflows or underflows float32");
        cfg.preprocess.image_mean[c] = mv_f;
        cfg.preprocess.image_std[c] = sv_f;
    }
    cfg.preprocess.max_side = optional_json_int32_or_null(
        pre, "max_side", 1, std::numeric_limits<std::int32_t>::max(), "preprocess");
    cfg.preprocess.min_pixels = optional_json_int32_or_null(
        pre, "min_pixels", 1, std::numeric_limits<std::int32_t>::max(), "preprocess");
    cfg.preprocess.max_pixels = optional_json_int32_or_null(
        pre, "max_pixels", 1, std::numeric_limits<std::int32_t>::max(), "preprocess");
    validate_preprocess_config(cfg.preprocess);

    return cfg;
}

NeoMMEPipeline::NeoMMEPipeline(std::unique_ptr<ITrtModule> engine,
                               std::shared_ptr<NeoMMETokenizer> tokenizer, RuntimeConfig config,
                               std::string primary_task)
    : engine_(std::move(engine)), tokenizer_(std::move(tokenizer)), config_(std::move(config)),
      primary_task_(std::move(primary_task)),
      dummy_patch_(static_cast<std::size_t>(config_.patch_dim), 0.0F) {
    if (!engine_ || !engine_->ok())
        throw std::runtime_error("neomme pipeline received an invalid engine module");
    if (!tokenizer_)
        throw std::runtime_error("neomme pipeline is missing tokenizer");
    if (tokenizer_->vocab_entries() != config_.vocab_entries)
        throw std::runtime_error("neomme tokenizer vocab_entries disagrees with runtime.json");
    for (const auto& [tok_str, exp_id] : std::array<std::pair<std::string_view, std::int32_t>, 5>{
             {{config_.pad_token, config_.pad_token_id},
              {config_.document_token, config_.document_token_id},
              {config_.image_token, config_.image_token_id},
              {config_.mask_token, config_.mask_token_id},
              {config_.row_token, config_.row_token_id}}}) {
        if (!tokenizer_->is_added_token(exp_id) || tokenizer_->token_id(tok_str) != exp_id)
            throw std::runtime_error(
                "neomme special token ID in runtime.json disagrees with tokenizer.json");
    }
    validate_preprocess_config(config_.preprocess);

    const bool valid_primary =
        primary_task_ == internal::IImageToTokenFeatures::kTask ||
        primary_task_ == internal::ITextToTokenFeatures::kTask ||
        (config_.has_mlm_head && primary_task_ == internal::IMaskedTextToTokenScores::kTask);
    if (!valid_primary)
        throw std::runtime_error("neomme bundle has an unsupported primary task: " + primary_task_);

    const std::size_t expected_inputs = config_.has_mlm_head ? 7U : 6U;
    const std::size_t expected_outputs = config_.has_mlm_head ? 2U : 1U;
    if (engine_->optimization_profile_count() != 1 ||
        engine_->input_info().size() != expected_inputs ||
        engine_->output_info().size() != expected_outputs) {
        throw std::runtime_error(
            "neomme engine binding count or profile count disagrees with runtime.json");
    }

    const auto max_seq = static_cast<std::int64_t>(config_.max_sequence_length);
    const auto max_p = static_cast<std::int64_t>(config_.max_patches);
    const auto p_dim = static_cast<std::int64_t>(config_.patch_dim);

    validate_1d_dynamic_i32_input(*engine_, "input_ids", max_seq);
    validate_1d_dynamic_i32_input(*engine_, "attention_mask", max_seq);
    validate_1d_dynamic_i32_input(*engine_, "is_patch", max_seq);
    validate_1d_dynamic_i32_input(*engine_, "patch_index", max_seq);
    if (config_.has_mlm_head)
        validate_1d_dynamic_i32_input(*engine_, "selected_positions", max_seq);

    if (!engine_->has_input("position_ids") ||
        engine_->tensor_dtype("position_ids") != DType::kInt32 ||
        !engine_->input_is_dynamic("position_ids") || engine_->input_rank("position_ids") != 2 ||
        engine_->input_profile_shape("position_ids", 0, ProfileShapeSelector::kMin) !=
            std::vector<std::int64_t>{2, 1} ||
        engine_->input_profile_shape("position_ids", 0, ProfileShapeSelector::kMax) !=
            std::vector<std::int64_t>{2, max_seq}) {
        throw std::runtime_error("neomme engine position_ids profile disagrees with runtime.json");
    }

    if (!engine_->has_input("pixel_values") ||
        engine_->tensor_dtype("pixel_values") != DType::kFloat32 ||
        !engine_->input_is_dynamic("pixel_values") || engine_->input_rank("pixel_values") != 2 ||
        engine_->input_profile_shape("pixel_values", 0, ProfileShapeSelector::kMin) !=
            std::vector<std::int64_t>{1, p_dim} ||
        engine_->input_profile_shape("pixel_values", 0, ProfileShapeSelector::kMax) !=
            std::vector<std::int64_t>{max_p, p_dim}) {
        throw std::runtime_error("neomme engine pixel_values profile disagrees with runtime.json");
    }

    // TrtModuleImpl evaluates output shapes at the maximum optimization profile ([max_seq, width]).
    // Because max_patches == max_seq - 3 != max_seq, verifying [max_seq, width] rejects any output
    // whose row dimension fails to track sequence/selected length.
    if (!engine_->has_output("last_hidden_state") ||
        engine_->tensor_dtype("last_hidden_state") != DType::kFloat32 ||
        engine_->tensor_shape("last_hidden_state") !=
            std::vector<std::int64_t>{max_seq, config_.hidden_size}) {
        throw std::runtime_error(
            "neomme engine last_hidden_state shape at max profile must be [max_seq, hidden_size]");
    }

    if (config_.has_mlm_head) {
        if (!engine_->has_output("logits") || engine_->tensor_dtype("logits") != DType::kFloat32 ||
            engine_->tensor_shape("logits") !=
                std::vector<std::int64_t>{max_seq, config_.vocab_size}) {
            throw std::runtime_error(
                "neomme engine logits shape at max profile must be [max_seq, vocab_size]");
        }
    }

    // Smoke-probe dynamic output shapes at distinct (L=2, P=1, M=1) before exposing tasks so any
    // engine whose last_hidden_state tracks P or max_seq instead of L, or whose logits tracks L
    // instead of M, fails immediately at load time.
    const std::vector<std::int32_t> probe_ids{config_.pad_token_id, config_.pad_token_id};
    const std::vector<std::int32_t> probe_pos{0, 1, 0, 1};
    const std::vector<std::int32_t> probe_zeros{0, 0};
    const std::vector<std::int32_t> probe_sel{0};
    const auto probe_out = run_forward_unlocked(probe_ids, probe_pos, probe_zeros, probe_zeros,
                                                dummy_patch_.data(), 1, probe_sel);
    const auto p_lhs = probe_out.find("last_hidden_state");
    if (p_lhs == probe_out.end() ||
        p_lhs->second.shape != std::vector<std::int64_t>{2, config_.hidden_size}) {
        throw std::runtime_error("neomme engine last_hidden_state failed dynamic L=2 load check");
    }
    if (config_.has_mlm_head) {
        const auto p_log = probe_out.find("logits");
        if (p_log == probe_out.end() ||
            p_log->second.shape != std::vector<std::int64_t>{1, config_.vocab_size}) {
            throw std::runtime_error("neomme engine logits failed dynamic M=1 load check");
        }
    }
}

std::vector<internal::TaskInstance> NeoMMEPipeline::task_bindings() {
    std::vector<internal::TaskInstance> bindings{
        internal::bind<internal::IImageToTokenFeatures>(*this),
        internal::bind<internal::ITextToTokenFeatures>(*this),
    };
    if (config_.has_mlm_head)
        bindings.push_back(internal::bind<internal::IMaskedTextToTokenScores>(*this));
    return bindings;
}

TensorMap NeoMMEPipeline::run_forward_unlocked(
    const std::vector<std::int32_t>& input_ids, const std::vector<std::int32_t>& position_ids,
    const std::vector<std::int32_t>& is_patch, const std::vector<std::int32_t>& patch_index,
    const float* pixel_values, std::int64_t num_patches,
    const std::vector<std::int32_t>& selected_positions) {
    const auto seq_len = static_cast<std::int64_t>(input_ids.size());
    std::vector<std::int32_t> attention_mask(input_ids.size(), 1);

    TensorMap inputs;
    inputs.emplace("input_ids",
                   Tensor{const_cast<std::int32_t*>(input_ids.data()), {seq_len}, DType::kInt32});
    inputs.emplace("attention_mask", Tensor{attention_mask.data(), {seq_len}, DType::kInt32});
    inputs.emplace(
        "position_ids",
        Tensor{const_cast<std::int32_t*>(position_ids.data()), {2, seq_len}, DType::kInt32});
    inputs.emplace("is_patch",
                   Tensor{const_cast<std::int32_t*>(is_patch.data()), {seq_len}, DType::kInt32});
    inputs.emplace("patch_index",
                   Tensor{const_cast<std::int32_t*>(patch_index.data()), {seq_len}, DType::kInt32});
    inputs.emplace("pixel_values", Tensor{const_cast<float*>(pixel_values),
                                          {num_patches, config_.patch_dim},
                                          DType::kFloat32});
    if (config_.has_mlm_head) {
        const auto sel_len = static_cast<std::int64_t>(selected_positions.size());
        inputs.emplace(
            "selected_positions",
            Tensor{const_cast<std::int32_t*>(selected_positions.data()), {sel_len}, DType::kInt32});
    }

    return engine_->forward(inputs);
}

internal::ImageTokenFeaturesResult
NeoMMEPipeline::run(const internal::ImageToTokenFeaturesRequest& request,
                    internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("neomme image_to_token_features has no runtime configuration");

    const auto& image = request.image;
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.height == 0 || image.width == 0 ||
        image.height > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        image.width > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
        static_cast<std::uint64_t>(image.height) >
            std::numeric_limits<std::size_t>::max() / image.width / 3U / sizeof(float) ||
        image.byte_size !=
            static_cast<std::size_t>(image.height) * image.width * 3U * sizeof(float)) {
        throw std::invalid_argument("neomme requires contiguous float32 RGB image input");
    }

    const auto prep = preprocess_neomme_image(
        static_cast<const float*>(image.data), static_cast<std::int32_t>(image.height),
        static_cast<std::int32_t>(image.width), config_.preprocess, config_.max_patches,
        config_.max_sequence_length);

    const std::size_t grid_h = static_cast<std::size_t>(prep.grid_height);
    const std::size_t grid_w = static_cast<std::size_t>(prep.grid_width);
    const std::size_t seq_len = 2U + grid_h * (grid_w + 1U);

    std::vector<std::int32_t> input_ids;
    std::vector<std::int32_t> pos_row;
    std::vector<std::int32_t> pos_col;
    std::vector<std::int32_t> is_patch(seq_len, 0);
    std::vector<std::int32_t> patch_index(seq_len, 0);
    std::vector<internal::ImageFeatureToken> token_meta;

    input_ids.reserve(seq_len);
    pos_row.reserve(seq_len);
    pos_col.reserve(seq_len);
    token_meta.reserve(seq_len);

    // Leading `<doc> <img>` document-page modality markers at positions (0, 0) and (1, 1).
    input_ids.push_back(config_.document_token_id);
    pos_row.push_back(0);
    pos_col.push_back(0);
    token_meta.push_back({internal::ImageFeatureTokenRole::Register, 0, 0, 0, 0, 0, 0});

    input_ids.push_back(config_.image_token_id);
    pos_row.push_back(1);
    pos_col.push_back(1);
    token_meta.push_back({internal::ImageFeatureTokenRole::Register, 0, 0, 0, 0, 0, 0});

    std::int32_t p_idx = 0;
    for (std::int32_t r = 0; r < prep.grid_height; ++r) {
        for (std::int32_t c = 0; c < prep.grid_width; ++c) {
            const std::size_t cur = input_ids.size();
            input_ids.push_back(config_.image_token_id);
            pos_row.push_back(2 + r);
            pos_col.push_back(2 + c);
            is_patch[cur] = 1;
            patch_index[cur] = p_idx++;

            const auto box = compute_patch_footprint(r, c, config_.patch_size, prep.resized_height,
                                                     prep.resized_width);
            internal::ImageFeatureToken tok;
            tok.role = internal::ImageFeatureTokenRole::Patch;
            tok.grid_row = static_cast<std::uint64_t>(r);
            tok.grid_column = static_cast<std::uint64_t>(c);
            tok.x_min = box.x_min;
            tok.y_min = box.y_min;
            tok.x_max = box.x_max;
            tok.y_max = box.y_max;
            token_meta.push_back(tok);
        }
        input_ids.push_back(config_.row_token_id);
        pos_row.push_back(2 + r);
        pos_col.push_back(2 + prep.grid_width);
        token_meta.push_back({internal::ImageFeatureTokenRole::Register, 0, 0, 0, 0, 0, 0});
    }

    std::vector<std::int32_t> position_ids;
    position_ids.reserve(2U * seq_len);
    position_ids.insert(position_ids.end(), pos_row.begin(), pos_row.end());
    position_ids.insert(position_ids.end(), pos_col.begin(), pos_col.end());

    const std::vector<std::int32_t> dummy_sel{0};
    internal::ImageTokenFeaturesResult result;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto outputs = run_forward_unlocked(
            input_ids, position_ids, is_patch, patch_index, prep.patches.data(),
            static_cast<std::int64_t>(prep.grid_height) * prep.grid_width, dummy_sel);

        const auto found = outputs.find("last_hidden_state");
        const auto expected_rows = static_cast<std::int64_t>(seq_len);
        const auto expected_cols = static_cast<std::int64_t>(config_.hidden_size);
        const std::size_t numel = seq_len * static_cast<std::size_t>(config_.hidden_size);
        if (found == outputs.end() || found->second.data == nullptr ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<std::int64_t>{expected_rows, expected_cols} ||
            found->second.numel() != numel) {
            throw std::runtime_error("neomme engine returned invalid last_hidden_state");
        }
        const auto* ptr = static_cast<const float*>(found->second.data);
        check_all_finite(ptr, numel, "last_hidden_state");
        result.features.values.assign(ptr, ptr + numel);
    }
    result.features.rows = static_cast<std::uint64_t>(seq_len);
    result.features.columns = static_cast<std::uint64_t>(config_.hidden_size);
    result.tokens = std::move(token_meta);
    result.grid_rows = static_cast<std::uint64_t>(prep.grid_height);
    result.grid_columns = static_cast<std::uint64_t>(prep.grid_width);
    return result;
}

NeoMMEPipeline::PreparedText NeoMMEPipeline::prepare_text(const internal::TextSource& source,
                                                          internal::ConfigView config) const {
    if (!config.empty())
        throw internal::ConfigError("neomme text tasks have no runtime configuration");

    PreparedText prep;
    if (const auto* raw_ids = std::get_if<Span<const std::int32_t>>(&source)) {
        if (raw_ids->empty() ||
            raw_ids->size() > static_cast<std::size_t>(config_.max_sequence_length)) {
            throw std::invalid_argument(
                "neomme token_ids count is outside [1, max_sequence_length]");
        }
        prep.ids.reserve(raw_ids->size());
        prep.metadata.reserve(raw_ids->size());
        for (std::size_t i = 0; i < raw_ids->size(); ++i) {
            const std::int32_t id = (*raw_ids)[i];
            if (id < 0 || id >= config_.vocab_size)
                throw std::invalid_argument("neomme token_id is outside [0, vocab_size)");
            prep.ids.push_back(id);
            prep.metadata.push_back({id, 0, static_cast<std::uint64_t>(i), false, 0, 0});
        }
        return prep;
    }

    const auto text = std::get<std::string_view>(source);
    const auto encoded =
        tokenizer_->encode(text, static_cast<std::size_t>(config_.max_sequence_length));
    prep.ids.reserve(encoded.size());
    prep.metadata.reserve(encoded.size());
    for (std::size_t i = 0; i < encoded.size(); ++i) {
        const std::int32_t id = encoded[i].id;
        prep.ids.push_back(id);
        prep.metadata.push_back({id, 0, static_cast<std::uint64_t>(i), true, encoded[i].byte_begin,
                                 encoded[i].byte_end});
    }
    return prep;
}

internal::TokenFeaturesResult
NeoMMEPipeline::run(const internal::TextToTokenFeaturesRequest& request,
                    internal::ConfigView config) {
    auto prep = prepare_text(request.text, config);
    const std::size_t seq_len = prep.ids.size();

    std::vector<std::int32_t> position_ids(2U * seq_len);
    for (std::size_t i = 0; i < seq_len; ++i) {
        const auto pos = static_cast<std::int32_t>(i);
        position_ids[i] = pos;
        position_ids[seq_len + i] = pos;
    }
    const std::vector<std::int32_t> zeros(seq_len, 0);
    const std::vector<std::int32_t> dummy_sel{0};

    internal::TokenFeaturesResult result;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto outputs = run_forward_unlocked(prep.ids, position_ids, zeros, zeros,
                                                  dummy_patch_.data(), 1, dummy_sel);
        const auto found = outputs.find("last_hidden_state");
        const std::size_t numel = seq_len * static_cast<std::size_t>(config_.hidden_size);
        if (found == outputs.end() || found->second.data == nullptr ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<std::int64_t>{static_cast<std::int64_t>(seq_len),
                                                             config_.hidden_size} ||
            found->second.numel() != numel) {
            throw std::runtime_error("neomme engine returned invalid last_hidden_state");
        }
        const auto* ptr = static_cast<const float*>(found->second.data);
        check_all_finite(ptr, numel, "last_hidden_state");
        result.features.values.assign(ptr, ptr + numel);
    }
    result.features.rows = static_cast<std::uint64_t>(seq_len);
    result.features.columns = static_cast<std::uint64_t>(config_.hidden_size);
    result.tokens = std::move(prep.metadata);
    return result;
}

internal::VocabularyScoresResult
NeoMMEPipeline::run(const internal::MaskedTextToTokenScoresRequest& request,
                    internal::ConfigView config) {
    if (!config_.has_mlm_head)
        throw std::runtime_error("neomme bundle has no masked LM head");

    auto prep = prepare_text(request.text, config);
    const std::size_t seq_len = prep.ids.size();

    std::vector<std::int32_t> selected;
    for (std::size_t i = 0; i < seq_len; ++i) {
        if (prep.ids[i] == config_.mask_token_id)
            selected.push_back(static_cast<std::int32_t>(i));
    }
    if (selected.empty()) {
        selected.reserve(seq_len);
        for (std::size_t i = 0; i < seq_len; ++i)
            selected.push_back(static_cast<std::int32_t>(i));
    }

    std::vector<std::int32_t> position_ids(2U * seq_len);
    for (std::size_t i = 0; i < seq_len; ++i) {
        const auto pos = static_cast<std::int32_t>(i);
        position_ids[i] = pos;
        position_ids[seq_len + i] = pos;
    }
    const std::vector<std::int32_t> zeros(seq_len, 0);

    const std::size_t rows = selected.size();
    const std::size_t cols = static_cast<std::size_t>(config_.vocab_size);
    const std::size_t numel = rows * cols;
    internal::VocabularyScoresResult result;
    {
        const std::lock_guard<std::mutex> lock(mutex_);
        const auto outputs = run_forward_unlocked(prep.ids, position_ids, zeros, zeros,
                                                  dummy_patch_.data(), 1, selected);
        const auto found = outputs.find("logits");
        if (found == outputs.end() || found->second.data == nullptr ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape !=
                std::vector<std::int64_t>{static_cast<std::int64_t>(rows), config_.vocab_size} ||
            found->second.numel() != numel) {
            throw std::runtime_error("neomme engine returned invalid logits");
        }
        const auto* ptr = static_cast<const float*>(found->second.data);
        check_all_finite(ptr, numel, "logits");
        result.logits.values.assign(ptr, ptr + numel);
    }
    result.vocabulary_id = config_.vocabulary_id;
    result.logits.rows = static_cast<std::uint64_t>(rows);
    result.logits.columns = static_cast<std::uint64_t>(cols);
    result.positions.reserve(rows);
    for (const auto idx : selected)
        result.positions.push_back(prep.metadata[static_cast<std::size_t>(idx)]);
    return result;
}

} // namespace trtmc::neomme
