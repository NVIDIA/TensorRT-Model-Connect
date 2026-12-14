/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/clef/runtime/media.h"
#include "families/clef/runtime/record.h"
#include "trtmc/internal/decision.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace trtmc::clef {
namespace {
constexpr std::size_t kMaxRecordBytes = 4 * 1024 * 1024;

bool validate_record_depth(int depth, Json::parse_event_t event, Json&) {
    if (depth >= 64 &&
        (event == Json::parse_event_t::object_start || event == Json::parse_event_t::array_start))
        throw std::invalid_argument("Clef decision record exceeds 64 nesting levels");
    return true;
}

float to_float(std::uint16_t value) {
    std::uint32_t bits = static_cast<std::uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}
std::uint16_t to_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    bits += 0x7fffU + ((bits >> 16) & 1U);
    return static_cast<std::uint16_t>(bits >> 16);
}
constexpr auto text_task = internal::IDecisionRecordToScoredAnswers::kTask;
constexpr auto visual_task = internal::IVisualDecisionRecordToScoredAnswers::kTask;
const internal::ConfigField decision_config[] = {
    {"max_state_tokens", internal::ConfigKind::I64, std::int64_t{-1},
     "Maximum state tokens to retain; -1 uses the available sequence capacity."}};

int32_t max_state_tokens(internal::ConfigView options) {
    internal::validate_config(decision_config, options);
    const auto value =
        *internal::config_get<std::int64_t>(options, decision_config, "max_state_tokens");
    if (value < -1 || value > INT32_MAX)
        throw internal::ConfigError("max_state_tokens must be -1 or a nonnegative int32");
    return static_cast<int32_t>(value);
}

int positive_dimension(const Json& object, const char* key) {
    const auto& value = object.at(key);
    if (!value.is_number_integer() || value <= 0 || value > INT32_MAX)
        throw std::invalid_argument(std::string("invalid Clef runtime dimension: ") + key);
    return value.get<int>();
}

class Pipeline final : public IStructuredDecision,
                       public internal::IModel,
                       public internal::IDecisionRecordToScoredAnswers,
                       public internal::IVisualDecisionRecordToScoredAnswers {
  public:
    explicit Pipeline(const FamilyContext& context) : primary_(context.reader.info().task) {
        if (primary_ != IStructuredDecision::kTask && primary_ != text_task &&
            primary_ != visual_task)
            throw std::invalid_argument("Clef bundle has an unsupported primary Task");
        if (primary_ == visual_task && !context.reader.find_section("vision.plan"))
            throw std::invalid_argument("visual Clef Task requires a vision engine");
        const auto bytes = context.reader.read_section("runtime.json");
        config_ = Json::parse(bytes.begin(), bytes.end());
        const auto& text = config_.at("text_config");
        hidden_ = positive_dimension(text, "hidden_size");
        vocab_ = positive_dimension(text, "vocab_size");
        max_length_ = positive_dimension(config_, "max_sequence_length");
        if (max_length_ > 16384 || config_.at("precision") != "bf16")
            throw std::invalid_argument("invalid Clef runtime geometry or precision");
        max_questions_ = positive_dimension(config_, "max_questions");
        max_options_ = positive_dimension(config_, "max_options");
        const auto& rope = text.at("rope_parameters");
        const double factor = rope.at("partial_rotary_factor").get<double>();
        const int head_width = positive_dimension(text, "head_dim");
        if (!std::isfinite(factor) || factor <= 0.0 || factor > 1.0)
            throw std::invalid_argument("invalid Clef partial rotary factor");
        rotary_ = static_cast<int>(head_width * factor);
        theta_ = rope.at("rope_theta").get<float>();
        if (rotary_ < 2 || rotary_ % 2 || !std::isfinite(theta_) || theta_ <= 0.F)
            throw std::invalid_argument("invalid Clef rotary geometry");
        const auto tokenizer = context.reader.read_section("tokenizer.json");
        tokenizer_ = CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false);
        embedding_ = context.reader.read_section("embedding.bin");
        lexical_ = context.reader.read_section("lexical_embedding.bin");
        const auto embedding_bytes = static_cast<std::size_t>(hidden_) * vocab_ * 2;
        if (embedding_.size() != embedding_bytes || lexical_.size() != embedding_bytes)
            throw std::invalid_argument("Clef embedding shape mismatch");
        auto load = [&](const std::string& section) {
            const auto data = context.reader.read_section(section);
            ModuleCreateOptions options;
            options.stream = stream_;
            auto module = context.backend.create_module(data.data(), data.size(), options);
            if (!module || !module->ok())
                throw std::runtime_error("cannot load Clef " + section);
            if (!stream_)
                stream_ = module->stream();
            module->set_timing_label("clef " + section);
            return module;
        };
        if (context.reader.find_section("backbone.plan")) {
            layers_.push_back(load("backbone.plan"));
        } else {
            for (int i = 0; i < positive_dimension(text, "num_hidden_layers"); ++i)
                layers_.push_back(load("layer." + std::to_string(i) + ".plan"));
        }
        norm_ = load("norm.plan");
        head_ = load("head.plan");
        if (context.reader.find_section("vision.plan")) {
            vision_ = load("vision.plan");
            vision_positions_ = context.reader.read_section("vision_positions.bin");
        }
    }

    const char* task() const noexcept override { return primary_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        std::vector<internal::TaskInstance> result{
            internal::bind<internal::IDecisionRecordToScoredAnswers>(*this, decision_config)};
        if (vision_)
            result.push_back(internal::bind<internal::IVisualDecisionRecordToScoredAnswers>(
                *this, decision_config));
        return result;
    }
    StructuredDecisionResult run(const internal::DecisionRecordRequest& request,
                                 internal::ConfigView config) override {
        if (request.document.empty() || !request.document.data() ||
            request.document.size() > kMaxRecordBytes)
            throw std::invalid_argument("Clef requires a decision record of at most 4 MiB");
        return decide({std::string(request.document), {}, {}, max_state_tokens(config)});
    }
    StructuredDecisionResult run(const internal::VisualDecisionRecordRequest& request,
                                 internal::ConfigView config) override {
        if (!vision_)
            throw internal::UnsupportedTask("this Clef bundle lacks vision.plan");
        if (request.document.empty() || !request.document.data() ||
            request.document.size() > kMaxRecordBytes ||
            (request.images.empty() && request.videos.empty()) ||
            (!request.images.empty() &&
             (!request.images.data() ||
              reinterpret_cast<uintptr_t>(request.images.data()) % alignof(internal::ImageView))) ||
            (!request.videos.empty() &&
             (!request.videos.data() ||
              reinterpret_cast<uintptr_t>(request.videos.data()) % alignof(internal::VideoView))) ||
            request.videos.size() > INT32_MAX)
            throw std::invalid_argument("Clef visual decisions require a record and decoded media");
        return decide_impl({std::string(request.document), {}, {}, max_state_tokens(config)},
                           &request);
    }

    StructuredDecisionResult decide(const StructuredDecisionRequest& request) override {
        return decide_impl(request, nullptr);
    }

  private:
    StructuredDecisionResult decide_impl(const StructuredDecisionRequest& request,
                                         const internal::VisualDecisionRecordRequest* typed) {
        std::lock_guard<std::mutex> guard(mutex_);
        if (typed &&
            (typed->images.size() > static_cast<size_t>(max_length_) ||
             typed->videos.size() > static_cast<size_t>(max_length_) - typed->images.size()))
            throw internal::ConfigError("Clef media exceeds the bundle sequence capacity");
        const auto document = Json::parse(request.document, validate_record_depth, false);
        if (!document.is_object())
            throw std::invalid_argument("Clef requires a JSON object as the decision record");
        if (document.contains("model") && !document["model"].is_string())
            throw std::invalid_argument("model must be a string when supplied");
        if ((document.contains("images") && !document["images"].empty()) ||
            (document.contains("videos") && !document["videos"].empty()))
            throw std::invalid_argument(
                "pass decoded media in StructuredDecisionRequest images/videos");
        if ((!request.images.empty() || !request.videos.empty()) && !vision_)
            throw std::invalid_argument("this Clef bundle does not contain the vision encoder");
        MediaRecord media;
        Record encoded;
        try {
            if (typed || !request.images.empty() || !request.videos.empty())
                media = preprocess_media(*tokenizer_, request, document,
                                         config_.at("processor_config"), max_length_, typed);
            encoded = encode_record(*tokenizer_, document, max_length_, request.max_state_tokens,
                                    media.tokens);
        } catch (const Json::exception&) {
            throw std::invalid_argument("invalid fields in the Clef decision record");
        }
        const auto sequence = static_cast<std::int64_t>(encoded.input_ids.size());
        const auto alignment = config_.value("backbone_sequence_alignment", 64);
        if (alignment != 1 && alignment != 64)
            throw std::invalid_argument("invalid backbone sequence alignment");
        const auto padded = ((sequence + alignment - 1) / alignment) * alignment;
        const auto q_count = static_cast<std::int64_t>(encoded.questions.size());
        std::int64_t o_count = 0;
        for (const auto& q : encoded.questions)
            o_count += q.option_ids.size();
        if (q_count > max_questions_ || o_count > max_options_)
            throw internal::ConfigError("record exceeds bundle question or option capacity");
        std::vector<std::uint16_t> embedded(padded * hidden_, 0);
        const auto* embedding = reinterpret_cast<const std::uint16_t*>(embedding_.data());
        for (std::int64_t i = 0; i < sequence; ++i) {
            const auto id = encoded.input_ids[i];
            if (id < 0 || id >= vocab_)
                throw std::invalid_argument("token ID outside Clef vocabulary");
            std::copy_n(embedding + static_cast<std::size_t>(id) * hidden_, hidden_,
                        embedded.data() + i * hidden_);
        }
        std::vector<std::array<int, 3>> positions;
        if (!media.frames.empty()) {
            const int image_token = tokenizer_->id_for_token("<|image_pad|>");
            const int video_token = tokenizer_->id_for_token("<|video_pad|>");
            positions = media_positions(encoded, media, image_token, video_token);
            std::size_t input_offset = 0;
            for (std::size_t begin = 0; begin < media.frames.size();) {
                std::size_t end = begin + 1;
                if (vision_->has_input("frame_ids")) {
                    // The original runs all images together, and all video
                    // frames together. Attention stays within each frame.
                    while (end < media.frames.size() &&
                           media.frames[end].video == media.frames[begin].video)
                        ++end;
                }
                const auto features = encode_media(media.frames, begin, end);
                std::size_t feature_offset = 0;
                for (std::size_t i = begin; i < end; ++i) {
                    const auto& frame = media.frames[i];
                    const auto tokens =
                        static_cast<std::size_t>(frame.grid_height) * frame.grid_width / 4;
                    const int token = frame.video ? video_token : image_token;
                    while (input_offset < encoded.input_ids.size() &&
                           encoded.input_ids[input_offset] != token)
                        ++input_offset;
                    if (tokens > encoded.input_ids.size() - input_offset ||
                        feature_offset > features.size() / hidden_ ||
                        tokens > features.size() / hidden_ - feature_offset)
                        throw std::invalid_argument(
                            "Clef media features exceed their token positions");
                    std::copy_n(features.data() + feature_offset * hidden_, tokens * hidden_,
                                embedded.data() + input_offset * hidden_);
                    input_offset += tokens;
                    feature_offset += tokens;
                }
                begin = end;
            }
        }
        const auto& text = config_.at("text_config");
        const auto rotary = rotary_;
        const auto theta = theta_;
        std::vector<std::uint16_t> cos(padded * rotary), sin(padded * rotary);
        for (std::int64_t i = 0; i < padded; ++i) {
            for (int j = 0; j < rotary / 2; ++j) {
                const float inverse = 1.0F / std::pow(theta, static_cast<float>(2 * j) / rotary);
                int coordinate = static_cast<int>(i);
                if (!positions.empty()) {
                    if (i < sequence) {
                        const auto& sections = text.at("rope_parameters").at("mrope_section");
                        int axis = 0;
                        if (j % 3 == 1 && j < 3LL * sections.at(1).get<int>())
                            axis = 1;
                        if (j % 3 == 2 && j < 3LL * sections.at(2).get<int>())
                            axis = 2;
                        coordinate = positions[i][axis];
                    } else
                        coordinate =
                            *std::max_element(positions.back().begin(), positions.back().end()) +
                            1 + i - sequence;
                }
                const float angle = static_cast<float>(coordinate) * inverse;
                const auto c = to_bf16(std::cos(angle)), s = to_bf16(std::sin(angle));
                cos[i * rotary + j] = cos[i * rotary + j + rotary / 2] = c;
                sin[i * rotary + j] = sin[i * rotary + j + rotary / 2] = s;
            }
        }
        void* previous = nullptr;
        for (auto& layer : layers_) {
            TensorMap inputs;
            if (!previous)
                inputs["hidden_states"] = {embedded.data(), {padded, hidden_}, DType::kBFloat16};
            else
                layer->bind_external("hidden_states", previous, {padded, hidden_});
            if (layer->has_input("rope_cos")) {
                inputs["rope_cos"] = {cos.data(), {padded, 1, rotary}, DType::kBFloat16};
                inputs["rope_sin"] = {sin.data(), {padded, 1, rotary}, DType::kBFloat16};
            }
            layer->forward_async(inputs);
            previous = layer->device_ptr("output");
        }
        norm_->bind_external("hidden_states", previous, {sequence, hidden_});
        norm_->forward_async({});
        head_->bind_external("hidden_states", norm_->device_ptr("output"), {sequence, hidden_});
        std::vector<float> q_pool(q_count * sequence, 0), o_pool(o_count * sequence, 0);
        std::vector<std::int32_t> option_fields, types;
        std::vector<std::uint16_t> lexical_options(o_count * hidden_);
        std::vector<std::uint16_t> mask(q_count * o_count,
                                        to_bf16(-std::numeric_limits<float>::infinity()));
        const auto* lexical = reinterpret_cast<const std::uint16_t*>(lexical_.data());
        std::int64_t option = 0;
        for (std::int64_t qi = 0; qi < q_count; ++qi) {
            const auto& q = encoded.questions[qi];
            types.push_back(q.type);
            for (int i = q.span.first; i < q.span.second; ++i)
                q_pool[qi * sequence + i] = 1.0F / (q.span.second - q.span.first);
            for (const auto& [begin, end] : q.option_spans) {
                option_fields.push_back(qi);
                mask[qi * o_count + option] = to_bf16(0.0F);
                std::vector<float> sum(hidden_, 0);
                for (int i = begin; i < end; ++i) {
                    o_pool[option * sequence + i] = 1.0F / (end - begin);
                    const auto* row =
                        lexical + static_cast<std::size_t>(encoded.input_ids[i]) * hidden_;
                    for (int j = 0; j < hidden_; ++j)
                        sum[j] += to_float(row[j]);
                }
                for (int j = 0; j < hidden_; ++j)
                    lexical_options[option * hidden_ + j] = to_bf16(sum[j] / (end - begin));
                ++option;
            }
        }
        auto last = static_cast<std::int32_t>(sequence - 1);
        const auto head_outputs = head_->forward({
            {"lexical_options", {lexical_options.data(), {o_count, hidden_}, DType::kBFloat16}},
            {"question_pool", {q_pool.data(), {q_count, sequence}, DType::kFloat32}},
            {"option_pool", {o_pool.data(), {o_count, sequence}, DType::kFloat32}},
            {"option_fields", {option_fields.data(), {o_count}, DType::kInt32}},
            {"type_ids", {types.data(), {q_count}, DType::kInt32}},
            {"group_mask", {mask.data(), {q_count, o_count}, DType::kBFloat16}},
            {"last_index", {&last, {1}, DType::kInt32}},
        });
        const auto& logits_tensor = head_outputs.at("logits");
        if (logits_tensor.dtype != DType::kFloat32 ||
            logits_tensor.shape != std::vector<int64_t>{o_count} || !logits_tensor.data ||
            reinterpret_cast<std::uintptr_t>(logits_tensor.data) % alignof(float))
            throw std::runtime_error("Clef head returned incompatible option logits");
        const auto* logits = static_cast<const float*>(logits_tensor.data);
        StructuredDecisionResult result;
        result.input_tokens = sequence;
        Json answers = Json::object();
        option = 0;
        for (const auto& question : encoded.questions) {
            DecisionScores scores;
            scores.question_id = question.id;
            scores.option_ids = question.option_ids;
            scores.logits.assign(logits + option, logits + option + question.option_ids.size());
            const auto max = *std::max_element(scores.logits.begin(), scores.logits.end());
            float sum = 0;
            for (const auto logit : scores.logits) {
                if (!std::isfinite(logit))
                    throw std::runtime_error("Clef returned non-finite logits");
                scores.probabilities.push_back(std::exp(logit - max));
                sum += scores.probabilities.back();
            }
            for (auto& p : scores.probabilities)
                p /= sum;
            answers[question.id] = systemone_answer(document["questions"][question.id],
                                                    question.option_ids, scores.probabilities);
            option += question.option_ids.size();
            result.scores.push_back(std::move(scores));
        }
        result.document = Json({{"model", document.value("model", Json("clef"))},
                                {"answers", answers},
                                {"usage", {{"input_tokens", sequence}, {"output_tokens", 0}}}})
                              .dump();
        return result;
    }

  private:
    std::vector<std::uint16_t> encode_media(const std::vector<VisionFrame>& frames,
                                            std::size_t begin, std::size_t end) {
        const auto& geometry = config_.at("vision_config");
        const int width = positive_dimension(geometry, "hidden_size");
        const int heads = positive_dimension(geometry, "num_heads");
        if (width % heads || (width / heads) % 4)
            throw std::invalid_argument("invalid Clef vision head width");
        const int side =
            static_cast<int>(std::sqrt(positive_dimension(geometry, "num_position_embeddings")));
        std::vector<float> patches, positions, cos, sin;
        std::vector<std::int32_t> groups;
        for (std::size_t i = begin; i < end; ++i) {
            const auto& frame = frames[i];
            const auto count = static_cast<std::size_t>(frame.grid_height) * frame.grid_width;
            patches.insert(patches.end(), frame.patches.begin(), frame.patches.end());
            std::vector<float> p, c, s;
            vision_positions(frame, vision_positions_, width, heads, side, p, c, s,
                             config_.value("round_vision_products", false));
            positions.insert(positions.end(), p.begin(), p.end());
            cos.insert(cos.end(), c.begin(), c.end());
            sin.insert(sin.end(), s.begin(), s.end());
            groups.insert(groups.end(), count, static_cast<std::int32_t>(i - begin));
        }
        const auto count = static_cast<std::int64_t>(groups.size());
        const auto capacity =
            vision_->input_profile_shape("patches", 0, ProfileShapeSelector::kMax);
        if (capacity.empty() || count > capacity[0])
            throw internal::ConfigError("media exceeds the bundle vision capacity");
        TensorMap inputs = {
            {"patches", {patches.data(), {count, 1536}, DType::kFloat32}},
            {"positions", {positions.data(), {count, width}, DType::kFloat32}},
            {"rope_cos", {cos.data(), {count, 1, width / heads}, DType::kFloat32}},
            {"rope_sin", {sin.data(), {count, 1, width / heads}, DType::kFloat32}},
        };
        if (vision_->has_input("frame_ids"))
            inputs["frame_ids"] = {groups.data(), {count}, DType::kInt32};
        const auto outputs = vision_->forward(inputs);
        const auto& features = outputs.at("visual_embeddings");
        if (features.dtype != DType::kBFloat16 || !features.data ||
            features.numel() != static_cast<std::size_t>(count / 4) * hidden_)
            throw std::runtime_error("vision encoder returned incompatible embeddings");
        std::vector<std::uint16_t> result(features.numel());
        std::memcpy(result.data(), features.data, features.nbytes());
        return result;
    }
    const std::string primary_;
    Json config_;
    int hidden_{0}, vocab_{0}, max_length_{0}, max_questions_{0}, max_options_{0}, rotary_{0};
    float theta_{0};
    std::vector<char> embedding_, lexical_, vision_positions_;
    std::unique_ptr<ITokenizer> tokenizer_;
    std::vector<std::unique_ptr<ITrtModule>> layers_;
    std::unique_ptr<ITrtModule> norm_, head_, vision_;
    cudaStream_t stream_{nullptr};
    std::mutex mutex_;
};
} // namespace
} // namespace trtmc::clef

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("clef does not support --kv-cache-size");
    return new trtmc::clef::Pipeline(context);
}
