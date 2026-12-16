/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "chat_encoder.h"
#include "json_util.h"
#include "native_decoder.h"
#include "native_visual.h"
#include "sampler.h"
#include "tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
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

namespace trtmc::inkling2_loop {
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
    std::string effort_literal{"0.9"};
    bool use_chat_template{false};
};

Span<const ConfigField> option_schema(bool multimodal) {
    static const std::vector<ConfigField> text_fields{
        {"max_new_tokens", ConfigKind::I64, std::nullopt, "Generated token budget"},
        {"temperature", ConfigKind::F64, 0.0, "Sampling temperature (0 = greedy)"},
        {"top_k", ConfigKind::I64, std::int64_t{0}, "Top-k sampling (0 = full vocabulary)"},
        {"top_p", ConfigKind::F64, 1.0, "Nucleus sampling cumulative probability"},
        {"seed", ConfigKind::I64, std::int64_t{-1}, "Sampling seed (-1 = default)"},
        {"use_chat_template", ConfigKind::Bool, false, "Wrap prompt with Inkling 2 chat template"},
        {"enable_thinking", ConfigKind::Bool, std::nullopt,
         "Enable thinking mode when use_chat_template is true (false -> effort 0, true -> effort "
         "0.9)"},
        {"reasoning_effort", ConfigKind::String, std::nullopt,
         "Inkling 2 reasoning effort when use_chat_template is true: none, minimal, low, medium, "
         "high, xhigh, max"},
    };
    static const std::vector<ConfigField> mm_fields{
        {"max_new_tokens", ConfigKind::I64, std::nullopt, "Generated token budget"},
        {"temperature", ConfigKind::F64, 0.0, "Sampling temperature (0 = greedy)"},
        {"top_k", ConfigKind::I64, std::int64_t{0}, "Top-k sampling (0 = full vocabulary)"},
        {"top_p", ConfigKind::F64, 1.0, "Nucleus sampling cumulative probability"},
        {"seed", ConfigKind::I64, std::int64_t{-1}, "Sampling seed (-1 = default)"},
        {"enable_thinking", ConfigKind::Bool, std::nullopt,
         "Enable thinking mode (false -> effort 0, true -> effort 0.9)"},
        {"reasoning_effort", ConfigKind::String, std::nullopt,
         "Inkling 2 reasoning effort: none, minimal, low, medium, high, xhigh, max"},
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
            throw std::invalid_argument(std::string("Inkling2-Loop option out of range: ") + name);
        return static_cast<std::int32_t>(val);
    };

    RunOptions opts;
    if (const auto max_tok = config_get<std::int64_t>(supplied, schema, "max_new_tokens")) {
        if (*max_tok < 1 || *max_tok > 262144)
            throw std::invalid_argument("Inkling2-Loop option out of range: max_new_tokens");
        opts.max_new_tokens = static_cast<std::int32_t>(*max_tok);
    }
    opts.sampling.temperature = *config_get<double>(supplied, schema, "temperature");
    opts.sampling.top_k = bounded_i32("top_k", 0, 0, std::numeric_limits<std::int32_t>::max());
    opts.sampling.top_p = *config_get<double>(supplied, schema, "top_p");
    opts.sampling.seed = config_get<std::int64_t>(supplied, schema, "seed").value_or(-1);
    (void)Sampler(opts.sampling);

    opts.use_chat_template =
        multimodal ? true : *config_get<bool>(supplied, schema, "use_chat_template");
    const auto enable_thinking = config_get<bool>(supplied, schema, "enable_thinking");
    const auto effort_sv = config_get<std::string_view>(supplied, schema, "reasoning_effort");
    opts.effort_literal =
        resolve_reasoning_effort(opts.use_chat_template, enable_thinking, effort_sv);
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
    case MessageRole::Tool:
        return ChatRole::Tool;
    }
    throw std::invalid_argument("Unsupported Inkling2-Loop message role");
}

class Pipeline final : public IModel, public ITextContinuation, public IImagesTextToText {
  public:
    explicit Pipeline(const FamilyContext& context)
        : meta_(parse_json_strict(read_text(context.reader, "runtime.json"))),
          task_(require_string(meta_, "task")),
          vocab_size_(require_int32(meta_, "vocab_size", 1, 2'000'000)),
          hidden_size_(require_int32(meta_, "hidden_size", 32, 32768)),
          input_limit_(require_int32(meta_, "max_input_length", 1, 262144)),
          tokenizer_(read_text(context.reader, "tokenizer.json"), vocab_size_) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("inkling2_loop does not support --kv-cache-size");
        if (require_int32(meta_, "format", 1, 1) != 1 ||
            require_string(meta_, "precision") != "bf16")
            throw std::invalid_argument("Unsupported Inkling2-Loop bundle metadata");
        if (task_ != IImagesTextToText::kTask && task_ != ITextContinuation::kTask)
            throw std::invalid_argument("Unsupported Inkling2-Loop runtime task: " + task_);
        if (context.reader.info().task != task_)
            throw std::invalid_argument(
                "Inkling2-Loop runtime.json task disagrees with bundle header");

        const auto& eos_arr = meta_.at("eos_token_ids");
        if (!eos_arr.is_array() || eos_arr.empty())
            throw std::invalid_argument("Inkling2-Loop runtime.json requires eos_token_ids");
        for (const auto& item : eos_arr) {
            if (!item.is_number_integer())
                throw std::invalid_argument("Invalid Inkling2-Loop eos_token_id");
            const auto eid = item.get<std::int64_t>();
            if (eid < 0 || eid >= vocab_size_)
                throw std::invalid_argument("Inkling2-Loop eos_token_id out of range");
            if (!eos_ids_.insert(static_cast<std::int32_t>(eid)).second)
                throw std::invalid_argument("Duplicate Inkling2-Loop eos_token_id");
        }

        const auto& st = meta_.at("special_tokens");
        special_ids_.message_user = require_int32(st, "message_user", 0, vocab_size_ - 1);
        special_ids_.message_model = require_int32(st, "message_model", 0, vocab_size_ - 1);
        special_ids_.message_system = require_int32(st, "message_system", 0, vocab_size_ - 1);
        special_ids_.message_tool = require_int32(st, "message_tool", 0, vocab_size_ - 1);
        special_ids_.content_text = require_int32(st, "content_text", 0, vocab_size_ - 1);
        special_ids_.content_image = require_int32(st, "content_image", 0, vocab_size_ - 1);
        special_ids_.content_thinking = require_int32(st, "content_thinking", 0, vocab_size_ - 1);
        special_ids_.content_model_end_sampling =
            require_int32(st, "content_model_end_sampling", 0, vocab_size_ - 1);
        special_ids_.end_message = require_int32(st, "end_message", 0, vocab_size_ - 1);
        special_ids_.image_token = require_int32(st, "image_token", 0, vocab_size_ - 1);
        validate_special_token_ids(tokenizer_, special_ids_);

        decoder_ =
            std::make_unique<NativeDecoder>(context.backend, context.reader, meta_.at("decoder"));
        if (decoder_->unpadded_vocab_size() != vocab_size_ ||
            decoder_->hidden_size() != hidden_size_)
            throw std::invalid_argument(
                "Inkling2-Loop decoder dimensions disagree with runtime.json");
        if (input_limit_ >= decoder_->capacity())
            throw std::invalid_argument(
                "Inkling2-Loop max_input_length must be strictly less than decoder capacity");

        const bool needs_visual = (task_ == IImagesTextToText::kTask);
        if (needs_visual && !meta_.contains("visual"))
            throw std::invalid_argument(
                "Inkling2-Loop images_text_to_text bundle missing visual metadata");
        {
            const ChatMessage probe_msg =
                needs_visual ? ChatMessage{ChatRole::User, {ChatPart{ChatPartKind::Image, {}, 1}}}
                             : ChatMessage{ChatRole::User, {ChatPart{ChatPartKind::Text, {}, 0}}};
            const std::vector<ChatMessage> probe_msgs{probe_msg};
            const char* efforts[] = {"0", "0.1", "0.2", "0.7", "0.9", "0.99"};
            for (const char* eff : efforts) {
                const auto min_ids = encode_chat_messages(tokenizer_, special_ids_, probe_msgs, eff,
                                                          static_cast<std::size_t>(input_limit_));
                if (min_ids.size() >= static_cast<std::size_t>(decoder_->capacity()))
                    throw std::invalid_argument(
                        "Inkling2-Loop capacity cannot fit minimal formatted prompt plus 1 token");
            }
        }
        if (meta_.contains("visual")) {
            const auto& vis = meta_.at("visual");
            VisualConfig vc{};
            vc.max_tokens = require_int32(vis, "max_tokens", 1, input_limit_);
            vc.num_heads = require_int32(vis, "num_heads", 1, 256);
            vc.patch_size = require_int32(vis, "patch_size", 1, 128);
            vc.spatial_merge_size = require_int32(vis, "spatial_merge_size", 1, 16);
            vc.tile_height = require_int32(vis, "tile_height", 1, 1024);
            vc.tile_width = require_int32(vis, "tile_width", 1, 1024);
            vc.pad_value = require_finite_float(vis, "pad_value");
            vc.rescale_factor = require_finite_float(vis, "rescale_factor");
            vc.posemb_grid_size = require_int32(vis, "posemb_grid_size", 1, 256);
            vc.head_dim = require_int32(vis, "head_dim", 4, 512);
            vc.rope_theta = require_finite_float(vis, "rope_theta");
            vc.text_hidden_size = require_int32(vis, "text_hidden_size", 16, 32768);
            if (vc.text_hidden_size != hidden_size_)
                throw std::invalid_argument(
                    "Inkling2-Loop visual text_hidden_size disagrees with runtime.json");
            const auto& mean = vis.at("image_mean");
            const auto& stdv = vis.at("image_std");
            if (!mean.is_array() || mean.size() != 3U || !stdv.is_array() || stdv.size() != 3U)
                throw std::invalid_argument("Inkling2-Loop visual mean/std must have 3 elements");
            for (std::size_t c = 0; c < 3U; ++c) {
                if (!mean[c].is_number() || !stdv[c].is_number())
                    throw std::invalid_argument("Inkling2-Loop visual mean/std must be numeric");
                vc.image_mean[c] = narrow_finite_float(mean[c].get<double>(), "image_mean");
                vc.image_std[c] = narrow_finite_float(stdv[c].get<double>(), "image_std");
            }
            validate_visual_config(vc);
            if (context.reader.find_section("visual.plan") == nullptr)
                throw std::invalid_argument("Inkling2-Loop bundle missing visual.plan section");
            const auto plan = context.reader.read_section("visual.plan");
            auto vis_pair =
                context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
            visual_ = std::make_unique<NativeVisualEncoder>(std::move(vis_pair.prefill),
                                                            std::move(vis_pair.decode), vc);
        }
    }

    const char* task() const noexcept override { return task_.c_str(); }

    std::vector<TaskInstance> task_bindings() override {
        if (task_ == ITextContinuation::kTask)
            return {bind<ITextContinuation>(*this, option_schema(false))};
        return {bind<IImagesTextToText>(*this, option_schema(true)),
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
                user.parts.push_back(ChatPart{ChatPartKind::Text, *prefix, 0});
                prompt_ids =
                    encode_chat_messages(tokenizer_, special_ids_, {user}, opts.effort_literal,
                                         static_cast<std::size_t>(input_limit_));
            } else {
                prompt_ids =
                    tokenizer_.encode_with_special(*prefix, static_cast<std::size_t>(input_limit_));
            }
        } else if (const auto* ids = std::get_if<Span<const std::int32_t>>(&req.prefix)) {
            if (opts.use_chat_template)
                throw std::invalid_argument(
                    "Inkling2-Loop use_chat_template requires a UTF-8 text prefix, not token IDs");
            if (ids->size() > static_cast<std::size_t>(input_limit_))
                throw std::invalid_argument("Inkling2-Loop prompt exceeds max_input_length");
            prompt_ids.assign(ids->data(), ids->data() + ids->size());
            for (const std::int32_t tid : prompt_ids) {
                if (tid < 0 || tid >= vocab_size_)
                    throw std::invalid_argument("Inkling2-Loop prefix token ID outside vocabulary");
            }
        } else {
            throw std::invalid_argument(
                "Inkling2-Loop text_continuation requires a UTF-8 string or token-ID prefix");
        }
        return run_tokens(prompt_ids, {}, opts);
    }

    TextResult run(const ImagesTextToTextRequest& req, ConfigView cfg) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!visual_)
            throw std::invalid_argument("Inkling2-Loop bundle was built without a visual encoder");
        if (!req.tools.empty())
            throw std::invalid_argument("Inkling2-Loop images_text_to_text does not accept tools");
        const auto opts = parse_options(cfg, true);
        if (req.messages.empty())
            throw std::invalid_argument("Inkling2-Loop requires at least one message");

        // Pass 1: validate all messages/images and enforce the prompt token budget before running
        // vision inference.
        struct PendingImage {
            const void* data{nullptr};
            bool is_float32{false};
            std::int32_t width{0};
            std::int32_t height{0};
            std::int32_t num_tokens{0};
        };
        const auto max_in = static_cast<std::size_t>(input_limit_);
        std::size_t min_prompt_tokens = 3U; // system effort message overhead
        std::vector<PendingImage> pending_images;
        std::vector<ChatMessage> chat_messages;
        if (req.messages.size() > max_in)
            throw std::invalid_argument("Inkling2-Loop formatted prompt exceeds max_input_length");
        chat_messages.reserve(req.messages.size());
        for (const auto& msg : req.messages) {
            ChatMessage cm;
            cm.role = map_role(msg.role);
            for (const auto& part : msg.parts) {
                if (const auto* text = std::get_if<TextPartView>(&part)) {
                    min_prompt_tokens += 3U;
                    if (min_prompt_tokens > max_in)
                        throw std::invalid_argument(
                            "Inkling2-Loop formatted prompt exceeds max_input_length");
                    cm.parts.push_back(ChatPart{ChatPartKind::Text, text->text, 0});
                } else if (const auto* reasoning = std::get_if<ReasoningPartView>(&part)) {
                    if (cm.role != ChatRole::Assistant)
                        throw std::invalid_argument(
                            "Inkling2-Loop reasoning content is only supported for assistant "
                            "messages");
                    min_prompt_tokens += 3U;
                    if (min_prompt_tokens > max_in)
                        throw std::invalid_argument(
                            "Inkling2-Loop formatted prompt exceeds max_input_length");
                    cm.parts.push_back(ChatPart{ChatPartKind::Reasoning, reasoning->text, 0});
                } else if (const auto* img = std::get_if<ImageView>(&part)) {
                    const bool is_u8 = (img->format == ImageFormat::UInt8);
                    const bool is_f32 = (img->format == ImageFormat::Float32);
                    if ((!is_u8 && !is_f32) || img->channels != 3U || img->width == 0U ||
                        img->height == 0U || !img->data ||
                        img->width >
                            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()) ||
                        img->height >
                            static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max()))
                        throw std::invalid_argument(
                            "Inkling2-Loop expects 3-channel RGB uint8 or float32 images");
                    const std::uint64_t elem_bytes = is_f32 ? sizeof(float) : sizeof(std::uint8_t);
                    const std::uint64_t pixels = static_cast<std::uint64_t>(img->height) *
                                                 static_cast<std::uint64_t>(img->width);
                    if (pixels > std::numeric_limits<std::uint64_t>::max() / (3ULL * elem_bytes))
                        throw std::invalid_argument("Inkling2-Loop image size overflows");
                    const std::uint64_t expected_bytes = pixels * 3ULL * elem_bytes;
                    if (img->byte_size < expected_bytes)
                        throw std::invalid_argument("Inkling2-Loop image buffer is too small");
                    const auto w = static_cast<std::int32_t>(img->width);
                    const auto h = static_cast<std::int32_t>(img->height);
                    const std::int32_t n_tok = compute_image_token_count(w, h, visual_->config());
                    if (static_cast<std::size_t>(n_tok) > max_in ||
                        min_prompt_tokens + 3U + static_cast<std::size_t>(n_tok) > max_in)
                        throw std::invalid_argument(
                            "Inkling2-Loop formatted prompt exceeds max_input_length");
                    min_prompt_tokens += 3U + static_cast<std::size_t>(n_tok);
                    cm.parts.push_back(ChatPart{ChatPartKind::Image, {}, n_tok});
                    pending_images.push_back(PendingImage{img->data, is_f32, w, h, n_tok});
                } else {
                    throw std::invalid_argument(
                        "Inkling2-Loop images_text_to_text accepts only text, image, and assistant "
                        "reasoning parts");
                }
            }
            if (cm.role == ChatRole::Assistant) {
                min_prompt_tokens += 1U;
                if (min_prompt_tokens > max_in)
                    throw std::invalid_argument(
                        "Inkling2-Loop formatted prompt exceeds max_input_length");
            }
            chat_messages.push_back(std::move(cm));
        }

        const auto prompt_ids =
            encode_chat_messages(tokenizer_, special_ids_, chat_messages, opts.effort_literal,
                                 static_cast<std::size_t>(input_limit_));
        if (prompt_ids.size() >= static_cast<std::size_t>(decoder_->capacity()))
            throw std::invalid_argument("Inkling2-Loop prompt leaves no room for generation");

        // Pass 2: run vision inference only after the full formatted prompt fits the budget.
        std::vector<EncodedImage> encoded_images;
        encoded_images.reserve(pending_images.size());
        for (const auto& pi : pending_images) {
            auto enc = pi.is_float32
                           ? visual_->encode_rgb_f32(static_cast<const float*>(pi.data), pi.width,
                                                     pi.height)
                           : visual_->encode_rgb(static_cast<const std::uint8_t*>(pi.data),
                                                 pi.width, pi.height);
            if (enc.num_tokens != pi.num_tokens)
                throw std::runtime_error("Inkling2-Loop visual encoder token count mismatch");
            encoded_images.push_back(std::move(enc));
        }
        return run_tokens(prompt_ids, encoded_images, opts);
    }

  private:
    TextResult run_tokens(const std::vector<std::int32_t>& prompt_ids,
                          const std::vector<EncodedImage>& images, const RunOptions& opts) {
        if (prompt_ids.empty())
            throw std::invalid_argument("Inkling2-Loop prompt cannot be empty");
        if (static_cast<std::int64_t>(prompt_ids.size()) > input_limit_)
            throw std::invalid_argument("Inkling2-Loop prompt exceeds max_input_length");

        const std::int32_t room =
            decoder_->capacity() - static_cast<std::int32_t>(prompt_ids.size());
        if (room < 1)
            throw std::invalid_argument("Inkling2-Loop prompt leaves no room for generation");
        const std::int32_t max_new = opts.max_new_tokens.has_value()
                                         ? std::min(*opts.max_new_tokens, room)
                                         : std::min(256, room);

        // Locate visual placeholder spans when encoded images are present.
        std::vector<std::uint8_t> is_image_slot(prompt_ids.size(), 0);
        if (!images.empty()) {
            std::size_t img_idx = 0;
            for (std::size_t i = 0; i < prompt_ids.size();) {
                if (prompt_ids[i] != special_ids_.image_token) {
                    ++i;
                    continue;
                }
                const std::size_t begin = i;
                while (i < prompt_ids.size() && prompt_ids[i] == special_ids_.image_token)
                    ++i;
                if (img_idx >= images.size() ||
                    static_cast<std::int64_t>(i - begin) != images[img_idx].num_tokens)
                    throw std::invalid_argument(
                        "Inkling2-Loop visual placeholder count disagrees with encoded images");
                std::fill(is_image_slot.begin() + static_cast<std::ptrdiff_t>(begin),
                          is_image_slot.begin() + static_cast<std::ptrdiff_t>(i), 1U);
                ++img_idx;
            }
            if (img_idx != images.size())
                throw std::invalid_argument("Unconsumed Inkling2-Loop encoded images");
        }

        const auto prefill_start = Clock::now();
        decoder_->reset();
        std::vector<float> logits;
        std::size_t cur_img = 0;
        std::size_t feat_off = 0;
        const auto h_u = static_cast<std::size_t>(hidden_size_);
        for (std::size_t off = 0; off < prompt_ids.size();) {
            const std::size_t end =
                std::min(prompt_ids.size(), off + static_cast<std::size_t>(decoder_->max_chunk()));
            std::vector<std::uint8_t> mask(end - off, 0);
            std::vector<std::uint16_t> chunk_media;
            for (std::size_t j = off; j < end; ++j) {
                if (is_image_slot[j] == 0U)
                    continue;
                mask[j - off] = 1U;
                const auto& feats = images[cur_img].features_bf16;
                if (feats.size() != static_cast<std::size_t>(images[cur_img].num_tokens) * h_u ||
                    feat_off + h_u > feats.size())
                    throw std::runtime_error(
                        "Inkling2-Loop encoded image feature buffer size mismatch");
                chunk_media.insert(chunk_media.end(),
                                   feats.begin() + static_cast<std::ptrdiff_t>(feat_off),
                                   feats.begin() + static_cast<std::ptrdiff_t>(feat_off + h_u));
                feat_off += h_u;
                if (feat_off == feats.size()) {
                    feat_off = 0;
                    ++cur_img;
                }
            }
            logits = decoder_->forward({prompt_ids.begin() + static_cast<std::ptrdiff_t>(off),
                                        prompt_ids.begin() + static_cast<std::ptrdiff_t>(end)},
                                       mask, chunk_media, end == prompt_ids.size());
            off = end;
        }
        const auto prefill_end = Clock::now();

        Sampler sampler(opts.sampling);
        std::vector<std::int32_t> generated;
        generated.reserve(static_cast<std::size_t>(max_new));
        const auto decode_start = Clock::now();
        for (std::int32_t step = 0; step < max_new; ++step) {
            if (logits.size() != static_cast<std::size_t>(vocab_size_))
                throw std::runtime_error("Inkling2-Loop decoder logits size mismatch");
            const std::int32_t next_id =
                sampler.next(logits.data(), static_cast<std::int32_t>(logits.size()));
            generated.push_back(next_id);
            if (eos_ids_.count(next_id) != 0 || step + 1 == max_new)
                break;
            logits = decoder_->forward({next_id}, {}, {}, true);
        }
        const auto decode_end = Clock::now();

        TextResult result;
        result.text = tokenizer_.decode(generated, true);
        result.token_ids = std::move(generated);
        result.prefill_ms = elapsed_ms(prefill_start, prefill_end);
        result.decode_ms = elapsed_ms(decode_start, decode_end);
        return result;
    }

    nlohmann::json meta_;
    std::string task_;
    std::int32_t vocab_size_{0};
    std::int32_t hidden_size_{0};
    std::int32_t input_limit_{0};
    std::unordered_set<std::int32_t> eos_ids_;
    SpecialTokenIds special_ids_{};
    Tokenizer tokenizer_;
    std::unique_ptr<NativeDecoder> decoder_;
    std::unique_ptr<NativeVisualEncoder> visual_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::inkling2_loop

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::inkling2_loop::Pipeline(context);
}
