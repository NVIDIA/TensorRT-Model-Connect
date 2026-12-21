/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/idefics/runtime/preprocess.h"
#include "families/idefics/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <set>
#include <stdexcept>

namespace trtmc::idefics {
namespace {
constexpr std::int32_t kImageToken = 32001;
constexpr std::int32_t kEosToken = 2;
constexpr std::int32_t kEndOfUtteranceToken = 32002;

struct Profile {
    int sequence_length;
    int hidden;
    int vocab;
    int image_size;
    int image_width;
    int image_latents;
};

int dimension(const nlohmann::json& value, const char* name, int max) {
    const auto& field = value.at(name);
    if (!field.is_number_integer() || field <= 0 || field > max)
        throw std::runtime_error(std::string("Invalid IDEFICS dimension: ") + name);
    return field.get<int>();
}

Tensor tensor(void* data, std::initializer_list<std::int64_t> shape, DType dtype) {
    return Tensor{data, shape, dtype};
}

Tensor expect(const TensorMap& values, const char* name, std::initializer_list<std::int64_t> shape,
              DType dtype) {
    const auto& value = values.at(name);
    if (!value.data || value.dtype != dtype ||
        !std::equal(value.shape.begin(), value.shape.end(), shape.begin(), shape.end()))
        throw std::runtime_error(std::string("Invalid IDEFICS output tensor: ") + name);
    return value;
}

std::vector<float> prepare(const internal::ImageView& image, int size) {
    constexpr auto float_size = sizeof(float);
    if (!image.data || image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.width == 0 || image.height == 0 ||
        image.height > std::numeric_limits<std::size_t>::max() / image.width / 3 / float_size)
        throw std::invalid_argument("IDEFICS requires a contiguous Float32 RGB image");
    const std::size_t count = static_cast<std::size_t>(image.height) * image.width * 3;
    if (count * float_size != image.byte_size)
        throw std::invalid_argument("Invalid IDEFICS RGB buffer size");
    return preprocess(static_cast<const float*>(image.data), count, image.height, image.width,
                      size);
}

bool shape_matches(const std::vector<std::int64_t>& actual,
                   std::initializer_list<std::int64_t> expected) {
    return std::equal(
        actual.begin(), actual.end(), expected.begin(), expected.end(),
        [](auto value, auto shape) { return shape == -1 ? value > 0 : value == shape; });
}

void module_tensor(const std::vector<TensorInfo>& tensors, const char* name, DType dtype,
                   std::initializer_list<std::int64_t> shape) {
    const auto found =
        std::find_if(tensors.begin(), tensors.end(),
                     [name](const TensorInfo& tensor) { return tensor.name == name; });
    if (found == tensors.end() || found->dtype != dtype || !shape_matches(found->shape, shape))
        throw std::runtime_error(std::string("Invalid IDEFICS engine binding: ") + name);
}

void vision_contract(const ITrtModule& module, const Profile& profile) {
    const auto inputs = module.input_info();
    const auto outputs = module.output_info();
    if (inputs.size() != 1 || outputs.size() != 1)
        throw std::runtime_error("Invalid IDEFICS vision engine binding count");
    module_tensor(inputs, "pixels", DType::kFloat32,
                  {1, 3, profile.image_size, profile.image_size});
    module_tensor(outputs, "image_features", DType::kBFloat16,
                  {profile.image_latents, profile.image_width});
}

void profile_range(const ITrtModule& module, const std::string& name,
                   const std::vector<std::int64_t>& min_shape,
                   const std::vector<std::int64_t>& max_shape) {
    if (!module.input_is_dynamic(name) ||
        module.input_profile_shape(name, 0, ProfileShapeSelector::kMin) != min_shape ||
        module.input_profile_shape(name, 0, ProfileShapeSelector::kMax) != max_shape)
        throw std::runtime_error("Invalid IDEFICS decoder profile for " + name);
}

void stage_contract(const ITrtModule& module, const Profile& profile, bool last) {
    const auto inputs = module.input_info();
    const auto outputs = module.output_info();
    if (inputs.size() != (last ? 6U : 5U) || outputs.size() != 1 ||
        module.optimization_profile_count() != 1)
        throw std::runtime_error("Invalid IDEFICS decoder engine bindings or profiles");
    const auto length = profile.sequence_length;
    module_tensor(inputs, "hidden", DType::kBFloat16, {-1, profile.hidden});
    module_tensor(inputs, "image_features", DType::kBFloat16,
                  {profile.image_latents, profile.image_width});
    module_tensor(inputs, "image_gate", DType::kInt32, {-1, 1});
    module_tensor(inputs, "causal_mask", DType::kFloat32, {1, -1, -1});
    module_tensor(inputs, "positions", DType::kInt32, {1, -1});
    profile_range(module, "hidden", {1, profile.hidden}, {length, profile.hidden});
    profile_range(module, "image_gate", {1, 1}, {length, 1});
    profile_range(module, "causal_mask", {1, 1, 1}, {1, length, length});
    profile_range(module, "positions", {1, 1}, {1, length});
    if (last) {
        module_tensor(inputs, "last", DType::kInt32, {1});
        module_tensor(outputs, "logits", DType::kFloat32, {1, profile.vocab});
    } else {
        module_tensor(outputs, "next_hidden", DType::kBFloat16, {-1, profile.hidden});
    }
}

struct Prompt {
    const internal::ImageView* image{nullptr};
    std::string text{"User:"};
};

Prompt make_prompt(const internal::ImagesTextToTextRequest& request) {
    if (request.messages.size() != 1 || !request.tools.empty() ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("IDEFICS requires one User message and no tools");
    Prompt prompt;
    bool has_question = false;
    for (const auto& part : request.messages[0].parts) {
        if (const auto* image = std::get_if<internal::ImageView>(&part)) {
            if (prompt.image)
                throw std::invalid_argument("IDEFICS accepts one image per request");
            prompt.image = image;
            prompt.text += "<fake_token_around_image><image><fake_token_around_image>";
            continue;
        }
        const auto* text = std::get_if<internal::TextPartView>(&part);
        if (!text || has_question)
            throw std::invalid_argument("IDEFICS accepts one text part per request");
        const auto first = text->text.find_first_not_of(' ');
        if (first == std::string_view::npos)
            throw std::invalid_argument("IDEFICS requires nonempty question text");
        const auto trimmed = text->text.substr(first, text->text.find_last_not_of(' ') - first + 1);
        for (const auto marker :
             {"<image>", "<fake_token_around_image>", "<end_of_utterance>", "<s>", "</s>", "<unk>"})
            if (trimmed.find(marker) != std::string_view::npos)
                throw std::invalid_argument("IDEFICS question contains a reserved token");
        prompt.text += trimmed;
        has_question = true;
    }
    if (!prompt.image || !has_question)
        throw std::invalid_argument("IDEFICS requires one image and a question");
    prompt.text += "<end_of_utterance>\nAssistant:";
    return prompt;
}

class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(Profile profile, std::unique_ptr<ITrtModule> vision,
             std::vector<std::unique_ptr<ITrtModule>> stages, std::vector<std::uint16_t> embeddings,
             Tokenizer tokenizer)
        : profile_(profile), vision_(std::move(vision)), stages_(std::move(stages)),
          embeddings_(std::move(embeddings)), tokenizer_(std::move(tokenizer)),
          fields_{{"max_new_tokens", internal::ConfigKind::I64, internal::ConfigValue{int64_t{64}},
                   "Maximum generated tokens"},
                  {"do_sample", internal::ConfigKind::Bool, internal::ConfigValue{false},
                   "Greedy decoding only"}} {}

    const char* task() const noexcept override { return "images_text_to_text"; }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {
            internal::bind<internal::IImagesTextToText>(*this, {fields_.data(), fields_.size()})};
    }

    internal::TextResult run(const internal::ImagesTextToTextRequest& request,
                             internal::ConfigView config) override {
        const Span<const internal::ConfigField> fields{fields_.data(), fields_.size()};
        internal::validate_config(fields, config);
        const auto max_new = *internal::config_get<int64_t>(config, fields, "max_new_tokens");
        if (*internal::config_get<bool>(config, fields, "do_sample"))
            throw std::invalid_argument("IDEFICS supports greedy decoding");
        const auto prompt = make_prompt(request);
        if (prompt.text.size() > static_cast<std::size_t>(profile_.sequence_length) * 32)
            throw std::invalid_argument("IDEFICS question exceeds the built sequence profile");
        auto ids = tokenizer_.encode_prompt(prompt.text);
        if (ids.size() >= static_cast<std::size_t>(profile_.sequence_length) || max_new <= 0 ||
            max_new > profile_.sequence_length - static_cast<int64_t>(ids.size()))
            throw std::invalid_argument(
                "IDEFICS prompt and generation exceed the sequence profile");

        const auto marker = std::find(ids.begin(), ids.end(), kImageToken);
        if (marker == ids.end() || std::find(marker + 1, ids.end(), kImageToken) != ids.end())
            throw std::runtime_error("IDEFICS prompt did not tokenize to a single image marker");
        const auto image_first = marker - ids.begin();
        auto pixels = prepare(*prompt.image, profile_.image_size);
        std::lock_guard lock(run_mutex_);
        const auto output = vision_->forward(
            {{"pixels", tensor(pixels.data(), {1, 3, profile_.image_size, profile_.image_size},
                               DType::kFloat32)}});
        const auto image = expect(output, "image_features",
                                  {profile_.image_latents, profile_.image_width}, DType::kBFloat16);
        internal::TextResult result;
        for (std::int64_t step = 0; step < max_new; ++step) {
            const auto next = predict(ids, image_first, image);
            result.token_ids.push_back(next);
            if (next == kEosToken || next == kEndOfUtteranceToken)
                break;
            ids.push_back(next);
        }
        result.text = tokenizer_.decode(result.token_ids);
        return result;
    }

  private:
    std::int32_t predict(const std::vector<std::int32_t>& ids, std::ptrdiff_t image_first,
                         const Tensor& image) {
        const auto length = static_cast<std::int32_t>(ids.size());
        std::int32_t last = length - 1;
        const auto width = static_cast<std::size_t>(profile_.hidden);
        std::vector<std::uint16_t> rows(ids.size() * width);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= profile_.vocab)
                throw std::runtime_error("IDEFICS token outside the embedding table");
            const auto offset = static_cast<std::size_t>(ids[i]) * width;
            std::copy_n(embeddings_.data() + offset, width, rows.data() + i * width);
        }
        std::vector<std::int32_t> positions(ids.size()), gate(ids.size());
        std::iota(positions.begin(), positions.end(), 0);
        std::fill(gate.begin() + image_first, gate.end(), 1);
        std::vector<float> mask(ids.size() * ids.size());
        for (std::size_t row = 0; row + 1 < ids.size(); ++row)
            std::fill(mask.begin() + row * ids.size() + row + 1,
                      mask.begin() + (row + 1) * ids.size(),
                      -std::numeric_limits<float>::infinity());

        TensorMap inputs{
            {"hidden", tensor(rows.data(), {length, profile_.hidden}, DType::kBFloat16)},
            {"positions", tensor(positions.data(), {1, length}, DType::kInt32)},
            {"causal_mask", tensor(mask.data(), {1, length, length}, DType::kFloat32)},
            {"image_gate", tensor(gate.data(), {length, 1}, DType::kInt32)},
            {"image_features", image},
        };
        for (auto it = stages_.begin(); it != stages_.end() - 1; ++it) {
            const auto output = (*it)->forward(inputs);
            inputs.at("hidden") =
                expect(output, "next_hidden", {length, profile_.hidden}, DType::kBFloat16);
        }
        inputs.emplace("last", tensor(&last, {1}, DType::kInt32));
        const auto output = stages_.back()->forward(inputs);
        const auto logits = expect(output, "logits", {1, profile_.vocab}, DType::kFloat32);
        const auto* values = static_cast<const float*>(logits.data);
        if (!std::all_of(values, values + profile_.vocab, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("IDEFICS returned a nonfinite logit");
        return static_cast<std::int32_t>(std::max_element(values, values + profile_.vocab) -
                                         values);
    }

    Profile profile_;
    std::unique_ptr<ITrtModule> vision_;
    std::vector<std::unique_ptr<ITrtModule>> stages_;
    std::vector<std::uint16_t> embeddings_;
    Tokenizer tokenizer_;
    std::vector<internal::ConfigField> fields_;
    std::mutex run_mutex_;
};
} // namespace
} // namespace trtmc::idefics

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::idefics;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("idefics does not support --kv-cache-size");
    if (context.reader.info().task != "images_text_to_text")
        throw std::invalid_argument("IDEFICS requires images_text_to_text");
    const auto layout = context.reader.read_section("runtime.json");
    const auto cfg = nlohmann::json::parse(layout.begin(), layout.end());
    if (cfg.at("schema_version") != 1)
        throw std::runtime_error("Unsupported IDEFICS bundle version");
    const Profile profile{
        dimension(cfg, "sequence_length", 2048), dimension(cfg, "hidden_size", 8192),
        dimension(cfg, "vocab_size", 32003),     dimension(cfg, "image_size", 224),
        dimension(cfg, "image_width", 1280),     dimension(cfg, "image_latents", 64),
    };
    if (profile.vocab != 32003 || profile.sequence_length < 32)
        throw std::runtime_error("Invalid IDEFICS vocabulary or sequence length");
    const auto stage_names = cfg.at("decoder_stages").get<std::vector<std::string>>();
    const std::set<std::string> unique_stages(stage_names.begin(), stage_names.end());
    if (stage_names.empty() || stage_names.size() > 20 ||
        unique_stages.size() != stage_names.size())
        throw std::runtime_error("Invalid IDEFICS decoder stage list");
    const auto tokenizer_bytes = context.reader.read_section("tokenizer.model");
    Tokenizer tokenizer({tokenizer_bytes.data(), tokenizer_bytes.size()});
    const auto entries = static_cast<std::size_t>(profile.vocab) * profile.hidden;
    const auto weight_bytes = context.reader.read_section("embeddings.bf16");
    if (weight_bytes.size() != entries * sizeof(std::uint16_t))
        throw std::runtime_error("Invalid IDEFICS embedding section size");
    std::vector<std::uint16_t> embeddings(entries);
    std::memcpy(embeddings.data(), weight_bytes.data(), weight_bytes.size());

    auto load = [&](const std::string& name) {
        const auto plan = context.reader.read_section(name);
        auto module = context.backend.create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error("Failed to load IDEFICS engine " + name);
        return module;
    };
    auto vision = load("vision.plan");
    vision_contract(*vision, profile);
    std::vector<std::unique_ptr<ITrtModule>> stages;
    for (std::size_t i = 0; i < stage_names.size(); ++i) {
        auto stage = load(stage_names[i]);
        stage_contract(*stage, profile, i + 1 == stage_names.size());
        stages.push_back(std::move(stage));
    }

    return new Pipeline(profile, std::move(vision), std::move(stages), std::move(embeddings),
                        std::move(tokenizer));
}
