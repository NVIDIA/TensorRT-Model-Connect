/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "chat_encoder.h"
#include "json_util.h"
#include "lexical_table.h"
#include "native_decoder.h"
#include "native_visual.h"
#include "positions.h"
#include "sampler.h"
#include "tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <variant>
#include <vector>

namespace trtmc::qwen4_moe {
namespace {

using namespace trtmc::internal;
using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

std::string read_text(const BundleReader& reader, const char* name) {
    const auto bytes = reader.read_section(name);
    return {bytes.begin(), bytes.end()};
}

struct RunOptions {
    std::optional<std::int32_t> max_new_tokens;
    SamplingParams sampling{};
    std::string reasoning_effort{"high"};
    bool use_chat_template{false};
};

Span<const ConfigField> option_schema(bool multimodal) {
    static const std::vector<ConfigField> text_fields{
        {"max_new_tokens", ConfigKind::I64, std::nullopt, "Generated token budget"},
        {"temperature", ConfigKind::F64, 0.0, "Sampling temperature (0 = greedy)"},
        {"top_k", ConfigKind::I64, std::int64_t{0}, "Top-k sampling (0 = full vocabulary)"},
        {"top_p", ConfigKind::F64, 1.0, "Nucleus sampling cumulative probability"},
        {"seed", ConfigKind::I64, std::int64_t{-1}, "Sampling seed (-1 = default)"},
        {"use_chat_template", ConfigKind::Bool, false, "Wrap prompt with Qwen4 chat encoder"},
        {"enable_thinking", ConfigKind::Bool, std::nullopt,
         "Enable Qwen4 thinking mode (maps to reasoning_effort)"},
        {"reasoning_effort", ConfigKind::String, std::nullopt,
         "Qwen4 reasoning effort: off, low, high, xhigh"},
    };
    static const std::vector<ConfigField> mm_fields{
        {"max_new_tokens", ConfigKind::I64, std::nullopt, "Generated token budget"},
        {"temperature", ConfigKind::F64, 0.0, "Sampling temperature (0 = greedy)"},
        {"top_k", ConfigKind::I64, std::int64_t{0}, "Top-k sampling (0 = full vocabulary)"},
        {"top_p", ConfigKind::F64, 1.0, "Nucleus sampling cumulative probability"},
        {"seed", ConfigKind::I64, std::int64_t{-1}, "Sampling seed (-1 = default)"},
        {"enable_thinking", ConfigKind::Bool, std::nullopt,
         "Enable Qwen4 thinking mode (maps to reasoning_effort)"},
        {"reasoning_effort", ConfigKind::String, std::nullopt,
         "Qwen4 reasoning effort: off, low, high, xhigh"},
    };
    const auto& chosen = multimodal ? mm_fields : text_fields;
    return {chosen.data(), chosen.size()};
}

RunOptions parse_options(ConfigView supplied, bool multimodal) {
    const auto schema = option_schema(multimodal);
    validate_config(schema, supplied);
    auto bounded_i32 = [&](const char* name, std::int32_t fallback, std::int32_t low,
                           std::int32_t high) -> std::int32_t {
        const auto val = config_get<std::int64_t>(supplied, schema, name).value_or(fallback);
        if (val < low || val > high)
            throw std::invalid_argument(std::string("Qwen4-MoE option out of range: ") + name);
        return static_cast<std::int32_t>(val);
    };
    RunOptions opts;
    if (const auto max_tok = config_get<std::int64_t>(supplied, schema, "max_new_tokens")) {
        if (*max_tok < 1 || *max_tok > 262144)
            throw std::invalid_argument("Qwen4-MoE option out of range: max_new_tokens");
        opts.max_new_tokens = static_cast<std::int32_t>(*max_tok);
    }
    opts.sampling.temperature = *config_get<double>(supplied, schema, "temperature");
    opts.sampling.top_k = bounded_i32("top_k", 0, 0, std::numeric_limits<std::int32_t>::max());
    opts.sampling.top_p = *config_get<double>(supplied, schema, "top_p");
    opts.sampling.seed = config_get<std::int64_t>(supplied, schema, "seed").value_or(-1);
    // Construct Sampler early to validate sampling parameters before running vision/decoder.
    (void)Sampler(opts.sampling);

    const auto enable_thinking = config_get<bool>(supplied, schema, "enable_thinking");
    const auto effort_sv = config_get<std::string_view>(supplied, schema, "reasoning_effort");
    opts.reasoning_effort = normalize_reasoning_effort(enable_thinking, effort_sv);
    opts.use_chat_template =
        multimodal ? true : *config_get<bool>(supplied, schema, "use_chat_template");
    return opts;
}

ChatRole map_role(MessageRole role) {
    switch (role) {
    case MessageRole::System:
    case MessageRole::Developer:
        return ChatRole::System;
    case MessageRole::User:
        return ChatRole::User;
    case MessageRole::Assistant:
        return ChatRole::Assistant;
    default:
        throw std::invalid_argument(
            "Qwen4-MoE supports system, developer, user, and assistant roles only");
    }
}

class Pipeline final : public IModel,
                       public IImagesTextToText,
                       public IVideoTextToText,
                       public ITextContinuation {
  public:
    explicit Pipeline(const FamilyContext& context)
        : reader_(context.reader), task_(context.reader.info().task),
          meta_(parse_json_strict(read_text(context.reader, "runtime.json"))),
          vocab_size_(require_int32(meta_, "vocab_size", 1, 1'000'000)),
          hidden_size_(require_int32(meta_, "hidden_size", 1, 32768)),
          input_limit_(require_int32(meta_, "max_input_length", 1, 262144)),
          tokenizer_(read_text(context.reader, "tokenizer.json"), vocab_size_) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("qwen4_moe does not support --kv-cache-size");
        if (require_int32(meta_, "format", 1, 1) != 1 ||
            require_string(meta_, "precision") != "bf16" || require_string(meta_, "task") != task_)
            throw std::invalid_argument("Invalid Qwen4-MoE runtime.json header");
        if (task_ != IImagesTextToText::kTask && task_ != IVideoTextToText::kTask &&
            task_ != ITextContinuation::kTask)
            throw std::invalid_argument("Unsupported Qwen4-MoE bundle task: " + task_);

        const auto& eos_arr = meta_.at("eos_token_ids");
        if (!eos_arr.is_array() || eos_arr.empty())
            throw std::invalid_argument("Qwen4-MoE runtime.json requires non-empty eos_token_ids");
        for (const auto& entry : eos_arr) {
            if (!entry.is_number_unsigned() ||
                entry.get<std::uint64_t>() >= static_cast<std::uint64_t>(vocab_size_))
                throw std::invalid_argument("Invalid Qwen4-MoE eos_token_id");
            if (!eos_ids_.insert(static_cast<std::int32_t>(entry.get<std::uint64_t>())).second)
                throw std::invalid_argument("Duplicate Qwen4-MoE eos_token_id");
        }

        const auto& sp = meta_.at("special_tokens");
        special_ids_.endoftext = require_int32(sp, "endoftext", 0, vocab_size_ - 1);
        special_ids_.im_start = require_int32(sp, "im_start", 0, vocab_size_ - 1);
        special_ids_.im_end = require_int32(sp, "im_end", 0, vocab_size_ - 1);
        special_ids_.vision_start = require_int32(sp, "vision_start", 0, vocab_size_ - 1);
        special_ids_.vision_end = require_int32(sp, "vision_end", 0, vocab_size_ - 1);
        special_ids_.image_pad = require_int32(sp, "image_pad", 0, vocab_size_ - 1);
        special_ids_.video_pad = require_int32(sp, "video_pad", 0, vocab_size_ - 1);
        special_ids_.think_start = require_int32(sp, "think_start", 0, vocab_size_ - 1);
        special_ids_.think_end = require_int32(sp, "think_end", 0, vocab_size_ - 1);

        if (reader_.find_section("ngram_bf16.bin") != nullptr)
            lexical_table_ = std::make_unique<LexicalTable>(reader_);

        NativeDecoder::ReadRows read_rows;
        if (lexical_table_) {
            read_rows = [this](const std::vector<std::int64_t>& ids) {
                return lexical_table_->rows(ids);
            };
        }
        decoder_ = std::make_unique<NativeDecoder>(
            context.backend, [this](const std::string& name) { return reader_.read_section(name); },
            std::move(read_rows));
        if (require_int32(meta_, "capacity", 1, 262144) != decoder_->capacity() ||
            input_limit_ >= decoder_->capacity() || hidden_size_ != decoder_->hidden_size() ||
            vocab_size_ != decoder_->vocab_size())
            throw std::invalid_argument(
                "Qwen4-MoE runtime.json disagrees with decoder_layout.json");

        if (task_ == IImagesTextToText::kTask || task_ == IVideoTextToText::kTask) {
            const auto& vis = meta_.at("visual");
            NativeVisionConfig vc;
            vc.hidden = require_int32(vis, "hidden", 1, 32768);
            if (vc.hidden != hidden_size_)
                throw std::invalid_argument("Qwen4-MoE visual hidden disagrees with text hidden");
            vc.patch = require_int32(vis, "patch", 1, 128);
            vc.temporal = require_int32(vis, "temporal", 1, 16);
            vc.merge = require_int32(vis, "merge", 1, 16);
            vc.positions = require_int32(vis, "positions", 1, 65536);
            vc.head_dim = require_int32(vis, "head_dim", 4, 512);
            vc.theta = static_cast<float>(require_finite_double(vis, "theta"));
            vc.max_tokens = require_int32(vis, "max_tokens", 1, input_limit_);
            vc.image_min_pixels = require_int64(vis, "image_min_pixels", 1, 1'000'000'000LL);
            vc.image_max_pixels =
                require_int64(vis, "image_max_pixels", vc.image_min_pixels, 1'000'000'000LL);
            vc.video_min_pixels = require_int64(vis, "video_min_pixels", 1, 1'000'000'000LL);
            vc.video_max_pixels =
                require_int64(vis, "video_max_pixels", vc.video_min_pixels, 1'000'000'000LL);
            const auto& mean = vis.at("image_mean");
            const auto& stdv = vis.at("image_std");
            if (!mean.is_array() || mean.size() != 3U || !stdv.is_array() || stdv.size() != 3U)
                throw std::invalid_argument("Qwen4-MoE visual mean/std must have 3 elements");
            for (std::size_t c = 0; c < 3U; ++c) {
                vc.mean[c] = static_cast<float>(mean[c].get<double>());
                vc.stddev[c] = static_cast<float>(stdv[c].get<double>());
            }
            const auto plan = reader_.read_section("visual.plan");
            visual_ = std::make_unique<NativeVisualEncoder>(
                context.backend.create_module(plan.data(), plan.size(), {}), vc);
        }
    }

    const char* task() const noexcept override { return task_.c_str(); }

    std::vector<TaskInstance> task_bindings() override {
        if (task_ == ITextContinuation::kTask)
            return {bind<ITextContinuation>(*this, option_schema(false))};
        if (task_ == IImagesTextToText::kTask)
            return {bind<IImagesTextToText>(*this, option_schema(true)),
                    bind<ITextContinuation>(*this, option_schema(false))};
        return {bind<IVideoTextToText>(*this, option_schema(true)),
                bind<ITextContinuation>(*this, option_schema(false))};
    }

    TextResult run(const TextContinuationRequest& req, ConfigView cfg) override {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto opts = parse_options(cfg, false);
        std::vector<std::int32_t> prompt_ids;
        if (const auto* prefix = std::get_if<std::string_view>(&req.prefix)) {
            if (opts.use_chat_template) {
                ChatMessage user;
                user.role = ChatRole::User;
                user.parts.push_back(ChatPart{false, std::string(*prefix), {}});
                prompt_ids =
                    encode_chat_messages(tokenizer_, special_ids_, {user}, opts.reasoning_effort,
                                         true, static_cast<std::size_t>(input_limit_));
            } else {
                prompt_ids = tokenizer_.encode_ordinary(*prefix);
            }
        } else if (const auto* ids = std::get_if<Span<const std::int32_t>>(&req.prefix)) {
            if (opts.use_chat_template)
                throw std::invalid_argument(
                    "Qwen4-MoE use_chat_template requires a UTF-8 text prefix, not token IDs");
            prompt_ids.assign(ids->data(), ids->data() + ids->size());
            for (const std::int32_t tid : prompt_ids) {
                if (tid < 0 || tid >= vocab_size_)
                    throw std::invalid_argument("Qwen4-MoE prefix token ID is outside vocabulary");
            }
        } else {
            throw std::invalid_argument(
                "Qwen4-MoE text_continuation requires a UTF-8 string or token-ID prefix");
        }
        return run_tokens(prompt_ids, {}, opts);
    }

    TextResult run(const ImagesTextToTextRequest& req, ConfigView cfg) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!visual_)
            throw std::invalid_argument("Qwen4-MoE bundle was built without a visual encoder");
        if (!req.tools.empty())
            throw std::invalid_argument("Qwen4-MoE images_text_to_text does not accept tools");
        const auto opts = parse_options(cfg, true);
        if (req.messages.empty())
            throw std::invalid_argument("Qwen4-MoE requires at least one message");

        std::int32_t remaining = visual_->config().max_tokens;
        std::vector<NativeVisualGroup> groups;
        std::vector<ChatMessage> messages;
        messages.reserve(req.messages.size());
        for (const auto& msg : req.messages) {
            ChatMessage out_msg;
            out_msg.role = map_role(msg.role);
            for (const auto& part : msg.parts) {
                if (const auto* text = std::get_if<TextPartView>(&part)) {
                    out_msg.parts.push_back(ChatPart{false, std::string(text->text), {}});
                } else if (const auto* reasoning = std::get_if<ReasoningPartView>(&part)) {
                    if (out_msg.role != ChatRole::Assistant)
                        throw std::invalid_argument(
                            "Qwen4-MoE reasoning parts are valid on assistant messages only");
                    out_msg.reasoning.append(reasoning->text);
                } else if (const auto* img = std::get_if<ImageView>(&part)) {
                    auto encoded = visual_->encode(*img, remaining);
                    MediaSpan span{false, {}};
                    for (auto& g : encoded) {
                        const std::int32_t count = g.height * g.width;
                        remaining -= count;
                        span.groups.push_back({count, g.timestamp});
                        groups.push_back(std::move(g));
                    }
                    out_msg.parts.push_back(ChatPart{true, {}, std::move(span)});
                } else {
                    throw std::invalid_argument("Unsupported part in Qwen4-MoE image request");
                }
            }
            messages.push_back(std::move(out_msg));
        }

        const auto prompt_ids =
            encode_chat_messages(tokenizer_, special_ids_, messages, opts.reasoning_effort, true,
                                 static_cast<std::size_t>(input_limit_));
        return run_tokens(prompt_ids, groups, opts);
    }

    TextResult run(const VideoTextToTextRequest& req, ConfigView cfg) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!visual_)
            throw std::invalid_argument("Qwen4-MoE bundle was built without a visual encoder");
        if (!req.tools.empty())
            throw std::invalid_argument("Qwen4-MoE video_text_to_text does not accept tools");
        const auto opts = parse_options(cfg, true);
        if (req.messages.empty())
            throw std::invalid_argument("Qwen4-MoE requires at least one message");

        std::int32_t remaining = visual_->config().max_tokens;
        std::vector<NativeVisualGroup> groups;
        std::vector<ChatMessage> messages;
        messages.reserve(req.messages.size());
        for (const auto& msg : req.messages) {
            ChatMessage out_msg;
            out_msg.role = map_role(msg.role);
            for (const auto& part : msg.parts) {
                if (const auto* text = std::get_if<TextPartView>(&part)) {
                    out_msg.parts.push_back(ChatPart{false, std::string(text->text), {}});
                } else if (const auto* reasoning = std::get_if<ReasoningPartView>(&part)) {
                    if (out_msg.role != ChatRole::Assistant)
                        throw std::invalid_argument(
                            "Qwen4-MoE reasoning parts are valid on assistant messages only");
                    out_msg.reasoning.append(reasoning->text);
                } else if (const auto* vid = std::get_if<VideoView>(&part)) {
                    auto encoded = visual_->encode(*vid, remaining);
                    MediaSpan span{true, {}};
                    for (auto& g : encoded) {
                        const std::int32_t count = g.height * g.width;
                        remaining -= count;
                        span.groups.push_back({count, g.timestamp});
                        groups.push_back(std::move(g));
                    }
                    out_msg.parts.push_back(ChatPart{true, {}, std::move(span)});
                } else {
                    throw std::invalid_argument("Unsupported part in Qwen4-MoE video request");
                }
            }
            messages.push_back(std::move(out_msg));
        }

        const auto prompt_ids =
            encode_chat_messages(tokenizer_, special_ids_, messages, opts.reasoning_effort, true,
                                 static_cast<std::size_t>(input_limit_));
        return run_tokens(prompt_ids, groups, opts);
    }

  private:
    TextResult run_tokens(const std::vector<std::int32_t>& prompt_ids,
                          const std::vector<NativeVisualGroup>& groups, const RunOptions& opts) {
        if (prompt_ids.empty() || prompt_ids.size() > static_cast<std::size_t>(input_limit_))
            throw std::invalid_argument("Qwen4-MoE prompt is empty or exceeds max_input_length");
        const std::int32_t remaining_capacity =
            decoder_->capacity() - static_cast<std::int32_t>(prompt_ids.size());
        if (remaining_capacity < 1)
            throw std::invalid_argument("Qwen4-MoE prompt leaves no room for generation");
        const std::int32_t max_new = opts.max_new_tokens.has_value()
                                         ? *opts.max_new_tokens
                                         : std::min<std::int32_t>(128, remaining_capacity);
        if (max_new > remaining_capacity)
            throw std::invalid_argument(
                "Qwen4-MoE prompt + max_new_tokens exceeds bundle capacity");

        const std::int32_t merge = visual_ ? visual_->config().merge : 2;
        std::vector<std::uint8_t> types(prompt_ids.size(), 0);
        std::vector<Grid> img_grids, vid_grids;
        std::size_t grp_idx = 0;
        // Only treat image_pad/video_pad as visual placeholders when encoded media groups are
        // present; text_continuation token-ID prefixes treat all vocabulary IDs as ordinary text.
        if (!groups.empty()) {
            for (std::size_t i = 0; i < prompt_ids.size();) {
                const std::int32_t tok = prompt_ids[i];
                if (tok != special_ids_.image_pad && tok != special_ids_.video_pad) {
                    ++i;
                    continue;
                }
                const bool is_vid = (tok == special_ids_.video_pad);
                const std::size_t begin = i;
                while (i < prompt_ids.size() && prompt_ids[i] == tok)
                    ++i;
                if (grp_idx >= groups.size() || begin == 0 ||
                    prompt_ids[begin - 1] != special_ids_.vision_start || i == prompt_ids.size() ||
                    prompt_ids[i] != special_ids_.vision_end)
                    throw std::invalid_argument(
                        "Qwen4-MoE visual placeholders disagree with encoded media groups");
                const auto& v = groups[grp_idx++];
                const std::int64_t expected_tokens = static_cast<std::int64_t>(v.height) * v.width;
                if (v.video != is_vid || expected_tokens != static_cast<std::int64_t>(i - begin) ||
                    v.features.size() != static_cast<std::size_t>(expected_tokens) *
                                             static_cast<std::size_t>(hidden_size_))
                    throw std::invalid_argument("Qwen4-MoE visual feature count mismatch");
                std::fill(types.begin() + static_cast<std::ptrdiff_t>(begin),
                          types.begin() + static_cast<std::ptrdiff_t>(i), is_vid ? 2 : 1);
                (is_vid ? vid_grids : img_grids).push_back({1, v.height * merge, v.width * merge});
            }
        }
        if (grp_idx != groups.size())
            throw std::invalid_argument("Unconsumed Qwen4-MoE visual feature groups");

        const auto pos = prompt_positions(types, img_grids, vid_grids, merge, input_limit_);

        const auto prefill_start = Clock::now();
        decoder_->reset();
        std::vector<float> logits;
        std::size_t gi = 0;
        std::size_t feature_offset = 0;
        const auto h = static_cast<std::size_t>(hidden_size_);
        for (std::size_t off = 0; off < prompt_ids.size();) {
            const std::size_t end =
                std::min(prompt_ids.size(), off + static_cast<std::size_t>(decoder_->max_chunk()));
            std::vector<std::uint8_t> mask(end - off, 0);
            std::vector<std::uint16_t> chunk_media;
            for (std::size_t j = off; j < end; ++j) {
                if (types[j] == 0)
                    continue;
                mask[j - off] = 1;
                const auto& feats = groups[gi].features;
                chunk_media.insert(chunk_media.end(),
                                   feats.begin() + static_cast<std::ptrdiff_t>(feature_offset),
                                   feats.begin() + static_cast<std::ptrdiff_t>(feature_offset + h));
                feature_offset += h;
                if (feature_offset == feats.size()) {
                    feature_offset = 0;
                    ++gi;
                }
            }
            logits = decoder_->forward({prompt_ids.begin() + static_cast<std::ptrdiff_t>(off),
                                        prompt_ids.begin() + static_cast<std::ptrdiff_t>(end)},
                                       {pos.prompt.begin() + static_cast<std::ptrdiff_t>(off),
                                        pos.prompt.begin() + static_cast<std::ptrdiff_t>(end)},
                                       mask, chunk_media, end == prompt_ids.size());
            off = end;
        }
        const auto prefill_end = Clock::now();

        Sampler sampler(opts.sampling);
        std::vector<std::int32_t> generated;
        generated.reserve(static_cast<std::size_t>(max_new));
        const auto decode_start = Clock::now();
        for (std::int32_t step = 0; step < max_new; ++step) {
            const std::int32_t next_id = sampler.next(logits.data(), tokenizer_.vocab_size());
            generated.push_back(next_id);
            if (eos_ids_.count(next_id) != 0 || step + 1 == max_new)
                break;
            const std::int32_t next_pos = pos.next + step;
            logits = decoder_->forward({next_id}, {{next_pos, next_pos, next_pos}}, {}, {}, true);
        }
        const auto decode_end = Clock::now();

        TextResult result;
        result.text = tokenizer_.decode(generated, true);
        result.token_ids = std::move(generated);
        result.prefill_ms = elapsed_ms(prefill_start, prefill_end);
        result.decode_ms = elapsed_ms(decode_start, decode_end);
        return result;
    }

    BundleReader reader_;
    std::string task_;
    nlohmann::json meta_;
    std::int32_t vocab_size_{0};
    std::int32_t hidden_size_{0};
    std::int32_t input_limit_{0};
    std::unordered_set<std::int32_t> eos_ids_;
    SpecialTokenIds special_ids_{};
    Tokenizer tokenizer_;
    std::unique_ptr<LexicalTable> lexical_table_;
    std::unique_ptr<NativeDecoder> decoder_;
    std::unique_ptr<NativeVisualEncoder> visual_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::qwen4_moe

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::qwen4_moe::Pipeline(context);
}
