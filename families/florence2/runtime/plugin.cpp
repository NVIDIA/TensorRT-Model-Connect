/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/florence2/runtime/detokenizer.h"
#include "families/florence2/runtime/image_preprocess.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::florence2 {
namespace {

using Clock = std::chrono::steady_clock;
using internal::IImagesTextToText;

constexpr std::int64_t kImageSize = 768;
const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum caption tokens, including the beginning and end tokens."},
};

double milliseconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

const internal::ImageView& caption_image(const internal::ImagesTextToTextRequest& request) {
    if (request.messages.size() != 1 || !request.tools.empty() ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument(
            "Florence-2 expects a single user caption request without tools");
    const internal::ImageView* image = nullptr;
    bool caption = false;
    for (const auto& part : request.messages[0].parts) {
        if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
            if (caption || text->text != "<CAPTION>")
                throw std::invalid_argument("Florence-2 requires the single <CAPTION> prompt");
            caption = true;
        } else {
            if (image)
                throw std::invalid_argument("Florence-2 expects exactly one image");
            image = &std::get<internal::ImageView>(part);
        }
    }
    if (!image || !caption)
        throw std::invalid_argument("Florence-2 requires one image and the <CAPTION> prompt");
    return *image;
}

struct Profile {
    PreprocessConfig pixels;
    std::vector<std::int64_t> encoder_shape;
    std::int32_t capacity, start, pad, bos, eos, forced_eos;
};

std::vector<char> section(const BundleReader& bundle, const char* name) {
    const auto* entry = bundle.find_section(name);
    if (!entry || !entry->length)
        throw std::runtime_error(std::string("Missing Florence-2 section ") + name);
    return bundle.read_section(name);
}

nlohmann::json read_json(const BundleReader& bundle, const char* name) {
    const auto data = section(bundle, name);
    return nlohmann::json::parse(data.begin(), data.end());
}

std::unique_ptr<ITrtModule> load(const FamilyContext& context, const char* name) {
    const auto data = section(context.reader, name);
    auto module = context.backend.create_module(data.data(), data.size(), ModuleCreateOptions{});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("Could not load Florence-2 engine ") + name);
    return module;
}

void require_tensor(const ITrtModule& module, const char* name, DType type,
                    const std::vector<std::int64_t>& shape) {
    if (module.tensor_dtype(name) != type || module.tensor_shape(name) != shape)
        throw std::runtime_error(std::string("Florence-2 engine contract mismatch for ") + name);
}

std::int32_t greedy(const Tensor& logits, const std::vector<std::int32_t>& ids, std::size_t step) {
    // Suppress tokens that would repeat a decoder trigram, as in the checkpoint.
    std::array<std::int32_t, 64> banned{};
    auto end = banned.begin();
    for (std::size_t i = 0; i + 2 <= step && step > 0; ++i) {
        if (ids[i] == ids[step - 1] && ids[i + 1] == ids[step])
            *end++ = ids[i + 2];
    }
    const auto* scores = static_cast<const float*>(logits.data);
    float largest = -std::numeric_limits<float>::infinity();
    std::int32_t token = -1;
    for (std::size_t i = 0; i < logits.numel(); ++i) {
        if (!std::isfinite(scores[i]))
            throw std::runtime_error("Florence-2 decoder produced a non-finite logit");
        if (scores[i] > largest &&
            std::find(banned.begin(), end, static_cast<std::int32_t>(i)) == end) {
            largest = scores[i];
            token = static_cast<std::int32_t>(i);
        }
    }
    if (token < 0)
        throw std::runtime_error("Florence-2 could not select a next token");
    return token;
}

class Captioner final : public internal::IModel, public IImagesTextToText {
  public:
    Captioner(Profile profile, std::unique_ptr<ITrtModule> encoder,
              std::unique_ptr<ITrtModule> decoder, ByteLevelDetokenizer vocabulary)
        : profile_(std::move(profile)), encoder_(std::move(encoder)), decoder_(std::move(decoder)),
          vocabulary_(std::move(vocabulary)) {}

    const char* task() const noexcept override { return IImagesTextToText::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<IImagesTextToText>(*this, {kFields, std::size(kFields)})};
    }

    TextResult run(const internal::ImagesTextToTextRequest& request,
                   internal::ConfigView config) override {
        const auto started = Clock::now();
        const auto limit = internal::config_get<std::int64_t>(config, {kFields, std::size(kFields)},
                                                              "max_new_tokens")
                               .value_or(profile_.capacity);
        if (limit < 2 || limit > profile_.capacity)
            throw internal::ConfigError(
                "Florence-2 max_new_tokens must be at least 2 and fit the bundle");
        auto pixels = preprocess(caption_image(request), profile_.pixels);
        std::lock_guard<std::mutex> lock(mutex_);
        const auto ready = Clock::now();
        const auto image = encoder_->forward({
            {"pixels", Tensor{pixels.data(), {1, 3, kImageSize, kImageSize}, DType::kFloat32}},
        });
        const auto& states = image.at("encoder_states");
        const auto first = Clock::now();
        std::vector<std::int32_t> ids(profile_.capacity, profile_.pad);
        ids[0] = profile_.start;
        std::vector<std::int32_t> output{profile_.bos};
        for (std::int32_t step = 1; step < limit; ++step) {
            ids[step] = output.back();
            if (step == limit - 1) {
                output.push_back(profile_.forced_eos);
                break;
            }
            const auto next = decoder_->forward({
                {"encoder_states", states},
                {"ids", Tensor{ids.data(), {1, profile_.capacity}, DType::kInt32}},
                {"step", Tensor{&step, {1}, DType::kInt32}},
            });
            const auto token = greedy(next.at("logits"), ids, static_cast<std::size_t>(step));
            output.push_back(token);
            if (token == profile_.eos)
                break;
        }
        auto text = vocabulary_.decode({output.data(), output.size()});
        TextResult result(std::move(text), std::move(output), milliseconds(ready, first),
                          milliseconds(first, Clock::now()));
        result.setup_ms = milliseconds(started, ready);
        return result;
    }

  private:
    Profile profile_;
    std::unique_ptr<ITrtModule> encoder_, decoder_;
    ByteLevelDetokenizer vocabulary_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::florence2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::florence2;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("florence2 does not support --kv-cache-size");
    if (context.reader.info().task != internal::IImagesTextToText::kTask)
        throw std::invalid_argument("Florence-2 requires images_text_to_text and uses no KV cache");
    const auto metadata = read_json(context.reader, "runtime.json");
    Profile profile{};
    profile.pixels.height = profile.pixels.width = kImageSize;
    profile.pixels.rescale_factor = metadata.at("rescale_factor").get<double>();
    profile.pixels.image_mean = metadata.at("image_mean").get<std::array<float, 3>>();
    profile.pixels.image_std = metadata.at("image_std").get<std::array<float, 3>>();
    for (const auto value : profile.pixels.image_mean)
        if (!std::isfinite(value))
            throw std::runtime_error("Florence-2 image means must be finite");
    for (const auto value : profile.pixels.image_std)
        if (!std::isfinite(value) || value <= 0)
            throw std::runtime_error("Florence-2 image standard deviations must be positive");
    if (!std::isfinite(profile.pixels.rescale_factor) || profile.pixels.rescale_factor <= 0)
        throw std::runtime_error("Florence-2 image rescale factor must be positive");
    profile.encoder_shape = metadata.at("encoder_shape").get<std::vector<std::int64_t>>();
    profile.capacity = metadata.at("capacity").get<std::int32_t>();
    if (profile.encoder_shape.size() != 3 || profile.encoder_shape[0] != 1 ||
        profile.encoder_shape[1] <= 577 || profile.encoder_shape[1] > 1024 ||
        profile.encoder_shape[2] != 768 || profile.capacity < 3 || profile.capacity > 64)
        throw std::runtime_error("Florence-2 bundle dimensions are outside the base profile");
    auto vocab = read_json(context.reader, "vocabulary.json").get<std::vector<std::string>>();
    const auto count = static_cast<std::int64_t>(vocab.size());
    for (auto [id, key] : {std::pair{&profile.start, "start"},
                           {&profile.pad, "pad"},
                           {&profile.bos, "bos"},
                           {&profile.eos, "eos"},
                           {&profile.forced_eos, "forced_eos"}}) {
        *id = metadata.at(key).get<std::int32_t>();
        if (*id < 0 || *id >= count)
            throw std::runtime_error(std::string("Florence-2 token is outside the vocabulary: ") +
                                     key);
    }
    ByteLevelDetokenizer detokenizer(std::move(vocab),
                                     metadata.at("special_ids").get<std::vector<std::int32_t>>());
    auto encoder = load(context, "encoder.plan");
    auto decoder = load(context, "decoder.plan");
    require_tensor(*encoder, "pixels", DType::kFloat32, {1, 3, kImageSize, kImageSize});
    require_tensor(*encoder, "encoder_states", DType::kFloat32, profile.encoder_shape);
    require_tensor(*decoder, "encoder_states", DType::kFloat32, profile.encoder_shape);
    require_tensor(*decoder, "ids", DType::kInt32, {1, profile.capacity});
    require_tensor(*decoder, "step", DType::kInt32, {1});
    require_tensor(*decoder, "logits", DType::kFloat32, {1, 1, count});
    return new Captioner(std::move(profile), std::move(encoder), std::move(decoder),
                         std::move(detokenizer));
}
