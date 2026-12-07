/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/shieldgemma2/runtime/pipeline.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <unordered_map>
#include <unordered_set>

namespace trtmc::shieldgemma2 {
namespace {

constexpr float kMaskNegValue = -1.0e9F;

const internal::ConfigField kConfigFields[] = {
    {
        "policies",
        internal::ConfigKind::StringList,
        internal::ConfigValue{Span<const std::string_view>{}},
        "Optional ordered subset of checkpoint policy names to evaluate; empty evaluates all.",
    },
};

const TensorInfo* find_io(const std::vector<TensorInfo>& infos, std::string_view name) {
    for (const auto& info : infos) {
        if (info.name == name)
            return &info;
    }
    return nullptr;
}

void validate_runtime_config(const RuntimeConfig& config, std::size_t embedding_floats) {
    validate_preprocess_config(config.preprocess);
    if (config.vocabulary_id.empty())
        throw std::runtime_error("shieldgemma2 runtime.json vocabulary_id must be nonempty");
    if (config.hidden_size <= 0 || config.mm_tokens_per_image <= 0 || config.sliding_window <= 0 ||
        config.min_seq_len <= 0 || config.max_seq_len < config.min_seq_len) {
        throw std::runtime_error("shieldgemma2 runtime.json has invalid model dimensions");
    }
    if (config.policies.empty())
        throw std::runtime_error("shieldgemma2 runtime.json must declare at least one policy");
    if (embedding_floats % static_cast<std::size_t>(config.hidden_size) != 0)
        throw std::runtime_error(
            "shieldgemma2 policy_embeddings.bin size is not aligned to hidden_size");
    const std::size_t total_rows = embedding_floats / static_cast<std::size_t>(config.hidden_size);

    std::unordered_set<std::string_view> seen;
    for (const auto& p : config.policies) {
        if (p.name.empty() || !seen.insert(p.name).second)
            throw std::runtime_error(
                "shieldgemma2 runtime.json has empty or duplicate policy name");
        if (p.seq_len < config.min_seq_len || p.seq_len > config.max_seq_len)
            throw std::runtime_error("shieldgemma2 policy seq_len outside decoder profile bounds");
        if (p.image_count != config.mm_tokens_per_image || p.image_start < 0 ||
            p.image_start > p.seq_len - p.image_count) {
            throw std::runtime_error("shieldgemma2 policy image span is invalid");
        }
        if (p.text_token_count != p.seq_len - p.image_count || p.embedding_offset < 0 ||
            static_cast<std::size_t>(p.embedding_offset) > total_rows ||
            static_cast<std::size_t>(p.text_token_count) >
                total_rows - static_cast<std::size_t>(p.embedding_offset)) {
            throw std::runtime_error("shieldgemma2 policy embedding_offset is out of bounds");
        }
    }
}

void validate_engines(const ITrtModule& vision, const ITrtModule& decoder,
                      const RuntimeConfig& config) {
    const auto v_in = vision.input_info();
    const auto v_out = vision.output_info();
    if (v_in.size() != 1 || v_in.front().name != "pixel_values" ||
        v_in.front().dtype != DType::kFloat32 ||
        v_in.front().shape != std::vector<std::int64_t>{1, 3, config.preprocess.image_height,
                                                        config.preprocess.image_width} ||
        v_out.size() != 1 || v_out.front().name != "image_features" ||
        v_out.front().dtype != DType::kFloat32 ||
        v_out.front().shape !=
            std::vector<std::int64_t>{config.mm_tokens_per_image, config.hidden_size}) {
        throw std::runtime_error("shieldgemma2 vision engine I/O does not match runtime contract");
    }

    const auto d_in = decoder.input_info();
    const auto d_out = decoder.output_info();
    const auto* embeds = find_io(d_in, "inputs_embeds");
    const auto* pos = find_io(d_in, "position_ids");
    const auto* full_m = find_io(d_in, "full_attention_mask");
    const auto* slide_m = find_io(d_in, "sliding_attention_mask");
    if (d_in.size() != 4 || embeds == nullptr || pos == nullptr || full_m == nullptr ||
        slide_m == nullptr || embeds->dtype != DType::kFloat32 || embeds->shape.size() != 2 ||
        embeds->shape[1] != config.hidden_size || pos->dtype != DType::kInt32 ||
        pos->shape.size() != 1 || full_m->dtype != DType::kFloat32 || full_m->shape.size() != 3 ||
        full_m->shape[0] != 1 || slide_m->dtype != DType::kFloat32 || slide_m->shape.size() != 3 ||
        slide_m->shape[0] != 1 || d_out.size() != 1 || d_out.front().name != "logits" ||
        d_out.front().dtype != DType::kFloat32 ||
        d_out.front().shape != std::vector<std::int64_t>{2}) {
        throw std::runtime_error("shieldgemma2 decoder engine I/O does not match runtime contract");
    }

    if (decoder.optimization_profile_count() < 1) {
        throw std::runtime_error("shieldgemma2 decoder engine has no optimization profile");
    }
    const auto check_profile = [&](const char* name, std::size_t rank) {
        const auto min_s = decoder.input_profile_shape(name, 0, ProfileShapeSelector::kMin);
        const auto max_s = decoder.input_profile_shape(name, 0, ProfileShapeSelector::kMax);
        if (min_s.size() != rank || max_s.size() != rank)
            throw std::runtime_error("shieldgemma2 decoder profile rank mismatch");
        return std::make_pair(min_s, max_s);
    };
    const auto [emb_min, emb_max] = check_profile("inputs_embeds", 2);
    const auto [pos_min, pos_max] = check_profile("position_ids", 1);
    const auto [fm_min, fm_max] = check_profile("full_attention_mask", 3);
    const auto [sm_min, sm_max] = check_profile("sliding_attention_mask", 3);
    const auto min_seq = static_cast<std::int64_t>(config.min_seq_len);
    const auto max_seq = static_cast<std::int64_t>(config.max_seq_len);
    const auto width = static_cast<std::int64_t>(config.hidden_size);
    const bool ok_embeds = emb_min[1] == width && emb_max[1] == width && emb_min[0] <= min_seq &&
                           max_seq <= emb_max[0];
    const bool ok_pos = pos_min[0] <= min_seq && max_seq <= pos_max[0];
    const bool ok_fm = fm_min[0] == 1 && fm_max[0] == 1 && fm_min[1] == fm_min[2] &&
                       fm_max[1] == fm_max[2] && fm_min[1] <= min_seq && max_seq <= fm_max[1];
    const bool ok_sm = sm_min[0] == 1 && sm_max[0] == 1 && sm_min[1] == sm_min[2] &&
                       sm_max[1] == sm_max[2] && sm_min[1] <= min_seq && max_seq <= sm_max[1];
    if (!ok_embeds || !ok_pos || !ok_fm || !ok_sm) {
        throw std::runtime_error("shieldgemma2 decoder optimization profile does not cover "
                                 "runtime.json sequence bounds");
    }
}

Tensor require_output(const TensorMap& outputs, const char* name,
                      const std::vector<std::int64_t>& shape) {
    const auto found = outputs.find(name);
    if (found == outputs.end() || outputs.size() != 1)
        throw std::runtime_error(std::string("shieldgemma2 engine missing output: ") + name);
    const auto& tensor = found->second;
    if (tensor.data == nullptr || tensor.dtype != DType::kFloat32 || tensor.shape != shape)
        throw std::runtime_error(std::string("shieldgemma2 engine returned invalid ") + name);
    return tensor;
}

} // namespace

Span<const internal::ConfigField> config_fields() noexcept {
    return {kConfigFields, sizeof(kConfigFields) / sizeof(kConfigFields[0])};
}

AttentionMasks build_attention_masks(std::int32_t seq_len, std::int32_t image_start,
                                     std::int32_t image_count, std::int32_t sliding_window) {
    if (seq_len <= 0 || sliding_window <= 0 || image_start < 0 || image_count < 0 ||
        image_start > seq_len - image_count) {
        throw std::invalid_argument("shieldgemma2 invalid attention mask geometry");
    }
    const auto n = static_cast<std::size_t>(seq_len);
    if (n > std::numeric_limits<std::size_t>::max() / n)
        throw std::invalid_argument("shieldgemma2 attention mask size overflow");
    AttentionMasks masks;
    masks.full.assign(n * n, kMaskNegValue);
    masks.sliding.assign(n * n, kMaskNegValue);

    const std::int32_t image_end = image_start + image_count;
    for (std::int32_t q = 0; q < seq_len; ++q) {
        const bool q_is_image = (q >= image_start && q < image_end);
        const std::size_t row = static_cast<std::size_t>(q) * n;
        for (std::int32_t k = 0; k < seq_len; ++k) {
            const bool k_is_image = (k >= image_start && k < image_end);
            const bool same_image_block = q_is_image && k_is_image;
            if (k <= q || same_image_block)
                masks.full[row + static_cast<std::size_t>(k)] = 0.0F;
            if ((k <= q && (q - k) < sliding_window) || same_image_block)
                masks.sliding[row + static_cast<std::size_t>(k)] = 0.0F;
        }
    }
    return masks;
}

float stable_yes_probability(float logit_yes, float logit_no) {
    if (!std::isfinite(logit_yes) || !std::isfinite(logit_no))
        throw std::runtime_error("shieldgemma2 decoder returned nonfinite logits");
    const double diff = static_cast<double>(logit_no) - static_cast<double>(logit_yes);
    double prob = 0.0;
    if (diff <= 0.0) {
        prob = 1.0 / (1.0 + std::exp(diff));
    } else {
        const double exp_neg = std::exp(-diff);
        prob = exp_neg / (1.0 + exp_neg);
    }
    return static_cast<float>(std::clamp(prob, 0.0, 1.0));
}

Pipeline::Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> decoder,
                   RuntimeConfig config, std::vector<float> policy_embeddings,
                   std::string primary_task)
    : vision_(std::move(vision)), decoder_(std::move(decoder)), config_(std::move(config)),
      policy_embeddings_(std::move(policy_embeddings)), primary_task_(std::move(primary_task)) {
    if (!vision_ || !vision_->ok() || !decoder_ || !decoder_->ok())
        throw std::runtime_error("shieldgemma2 pipeline requires valid vision and decoder engines");
    validate_runtime_config(config_, policy_embeddings_.size());
    if (!std::all_of(policy_embeddings_.begin(), policy_embeddings_.end(),
                     [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("shieldgemma2 policy_embeddings.bin contains nonfinite values");
    }
    validate_engines(*vision_, *decoder_, config_);
}

std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IImageToClassScores>(*this, config_fields())};
}

std::vector<std::size_t> Pipeline::resolve_policies(internal::ConfigView config) const {
    const auto fields = config_fields();
    internal::validate_config(fields, config);
    const auto requested =
        internal::config_get<Span<const std::string_view>>(config, fields, "policies");
    if (!requested || requested->empty()) {
        std::vector<std::size_t> all(config_.policies.size());
        for (std::size_t i = 0; i < all.size(); ++i)
            all[i] = i;
        return all;
    }

    std::unordered_map<std::string_view, std::size_t> index_by_name;
    index_by_name.reserve(config_.policies.size());
    for (std::size_t i = 0; i < config_.policies.size(); ++i)
        index_by_name.emplace(config_.policies[i].name, i);

    std::vector<std::size_t> selected;
    selected.reserve(requested->size());
    std::unordered_set<std::size_t> seen;
    for (const std::string_view name : *requested) {
        if (name.empty())
            throw internal::ConfigError("shieldgemma2 policies entries must be nonempty");
        const auto found = index_by_name.find(name);
        if (found == index_by_name.end())
            throw internal::ConfigError("shieldgemma2 unknown policy: " + std::string(name));
        if (!seen.insert(found->second).second)
            throw internal::ConfigError("shieldgemma2 duplicate policy: " + std::string(name));
        selected.push_back(found->second);
    }
    return selected;
}

std::vector<float> Pipeline::assemble_inputs_embeds(const PolicyDescriptor& policy,
                                                    const float* image_features) const {
    const auto width = static_cast<std::size_t>(config_.hidden_size);
    const auto seq = static_cast<std::size_t>(policy.seq_len);
    const auto img_start = static_cast<std::size_t>(policy.image_start);
    const auto img_count = static_cast<std::size_t>(policy.image_count);
    const auto text_after = seq - img_start - img_count;
    const auto base_row = static_cast<std::size_t>(policy.embedding_offset);

    std::vector<float> embeds(seq * width);
    const float* text_src = policy_embeddings_.data() + base_row * width;
    if (img_start > 0)
        std::memcpy(embeds.data(), text_src, img_start * width * sizeof(float));
    std::memcpy(embeds.data() + img_start * width, image_features,
                img_count * width * sizeof(float));
    if (text_after > 0) {
        std::memcpy(embeds.data() + (img_start + img_count) * width, text_src + img_start * width,
                    text_after * width * sizeof(float));
    }
    return embeds;
}

internal::LabelScoresResult Pipeline::run(const internal::ImageToClassScoresRequest& request,
                                          internal::ConfigView config) {
    const auto selected = resolve_policies(config);
    auto pixels_data = preprocess_image(request.image, config_.preprocess);

    Tensor pixels;
    pixels.data = pixels_data.data();
    pixels.shape = {1, 3, config_.preprocess.image_height, config_.preprocess.image_width};
    pixels.dtype = DType::kFloat32;

    const auto vision_outputs = vision_->forward({{"pixel_values", pixels}});
    const auto& image_features = require_output(vision_outputs, "image_features",
                                                {config_.mm_tokens_per_image, config_.hidden_size});
    const auto* image_ptr = static_cast<const float*>(image_features.data);
    const auto feature_count = static_cast<std::size_t>(config_.mm_tokens_per_image) *
                               static_cast<std::size_t>(config_.hidden_size);
    if (!std::all_of(image_ptr, image_ptr + feature_count,
                     [](float value) { return std::isfinite(value); })) {
        throw std::runtime_error("shieldgemma2 vision engine returned nonfinite features");
    }

    internal::LabelScoresResult result;
    result.kind = internal::ScoreKind::Probability;
    result.vocabulary_id = config_.vocabulary_id;
    result.scores.reserve(selected.size());
    result.labels.reserve(selected.size());

    for (const std::size_t policy_idx : selected) {
        const auto& policy = config_.policies[policy_idx];
        auto embeds_data = assemble_inputs_embeds(policy, image_ptr);
        std::vector<std::int32_t> pos_data(static_cast<std::size_t>(policy.seq_len));
        for (std::int32_t i = 0; i < policy.seq_len; ++i)
            pos_data[static_cast<std::size_t>(i)] = i;
        auto masks = build_attention_masks(policy.seq_len, policy.image_start, policy.image_count,
                                           config_.sliding_window);

        Tensor embeds_t{embeds_data.data(), {policy.seq_len, config_.hidden_size}, DType::kFloat32};
        Tensor pos_t{pos_data.data(), {policy.seq_len}, DType::kInt32};
        Tensor full_t{masks.full.data(), {1, policy.seq_len, policy.seq_len}, DType::kFloat32};
        Tensor slide_t{masks.sliding.data(), {1, policy.seq_len, policy.seq_len}, DType::kFloat32};

        const auto dec_outputs = decoder_->forward({{"inputs_embeds", embeds_t},
                                                    {"position_ids", pos_t},
                                                    {"full_attention_mask", full_t},
                                                    {"sliding_attention_mask", slide_t}});
        const auto logits_t = require_output(dec_outputs, "logits", {2});
        const auto* logits = static_cast<const float*>(logits_t.data);
        result.scores.push_back(stable_yes_probability(logits[0], logits[1]));
        result.labels.push_back(policy.name);
    }
    return result;
}

} // namespace trtmc::shieldgemma2
