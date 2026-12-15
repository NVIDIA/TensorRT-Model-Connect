/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/unlimited_ocr/runtime/image.h"
#include "families/unlimited_ocr/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_runtime_api.h>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::unlimited_ocr {
namespace {

using Clock = std::chrono::steady_clock;
using internal::IImagesTextToText;
constexpr float kMasked = -std::numeric_limits<float>::infinity();

const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum number of generated tokens within the bundle context"},
};

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Unlimited-OCR cache update: ") +
                                 cudaGetErrorString(status));
}

struct Config {
    int32_t capacity, width, vocab, layers, cache_width, sliding_window;
    int32_t bos, eos, image_token, ngram_size, ngram_window;
};

Config read_config(const BundleReader& reader) {
    const auto bytes = reader.read_section("runtime.json");
    const auto json = nlohmann::json::parse(bytes.begin(), bytes.end());
    const auto integer = [&](const char* key, int32_t low, int32_t high) {
        const auto& value = json.at(key);
        if (!value.is_number_integer() || value < low || value > high)
            throw std::invalid_argument(std::string("Unlimited-OCR invalid runtime field ") + key);
        return value.get<int32_t>();
    };
    const auto vocab = integer("vocab", 1, 256000);
    return {integer("capacity", 274, 32768),
            integer("width", 1, 4096),
            vocab,
            integer("layers", 1, 64),
            integer("cache_width", 1, 4096),
            integer("sliding_window", 1, 32768),
            integer("bos", 0, vocab - 1),
            integer("eos", 0, vocab - 1),
            integer("image_token", 0, vocab - 1),
            integer("ngram_size", 0, 32768),
            integer("ngram_window", 1, 32768)};
}

std::vector<float> read_rows(const BundleReader& reader, const char* name, std::size_t count) {
    const auto bytes = reader.read_section(name);
    if (bytes.size() != count * sizeof(float))
        throw std::invalid_argument(std::string("Unlimited-OCR malformed section ") + name);
    std::vector<float> result(count);
    std::memcpy(result.data(), bytes.data(), bytes.size());
    return result;
}

std::string read_tokenizer(const BundleReader& reader) {
    const auto bytes = reader.read_section("tokenizer.json");
    return {bytes.begin(), bytes.end()};
}

std::unique_ptr<ITrtModule> engine(const FamilyContext& context, const char* name) {
    const auto plan = context.reader.read_section(name);
    auto result = context.backend.create_module(plan.data(), plan.size(), {});
    if (!result || !result->ok())
        throw std::runtime_error(std::string("Unlimited-OCR cannot load ") + name);
    result->set_timing_label(name);
    return result;
}

void require(ITrtModule& engine, const std::string& name, std::vector<int64_t> shape, DType type,
             bool input) {
    if ((input ? !engine.has_input(name) : !engine.has_output(name)) ||
        engine.tensor_dtype(name) != type || engine.tensor_shape(name) != shape)
        throw std::invalid_argument("Unlimited-OCR invalid tensor " + name);
}

class Pipeline final : public internal::IModel, public IImagesTextToText {
  public:
    explicit Pipeline(const FamilyContext& ctx)
        : config_(read_config(ctx.reader)), tokenizer_(read_tokenizer(ctx.reader)),
          embedding_(read_rows(ctx.reader, "embedding.bin",
                               static_cast<std::size_t>(config_.width) * config_.vocab)),
          newline_(read_rows(ctx.reader, "newline.bin", config_.width)),
          separator_(read_rows(ctx.reader, "separator.bin", config_.width)),
          global_(engine(ctx, "global.plan")), local_(engine(ctx, "local.plan")),
          decoder_(engine(ctx, "decoder.plan")) {
        require(*global_, "pixels", {1, 3, 1024, 1024}, DType::kFloat32, true);
        require(*global_, "features", {1, 256, config_.width}, DType::kFloat32, false);
        require(*local_, "pixels", {1, 3, 640, 640}, DType::kFloat32, true);
        require(*local_, "features", {1, 100, config_.width}, DType::kFloat32, false);
        require(*decoder_, "embedding", {1, config_.width}, DType::kFloat32, true);
        require(*decoder_, "attention_mask", {config_.capacity}, DType::kFloat32, true);
        require(*decoder_, "position", {1}, DType::kInt32, true);
        require(*decoder_, "logits", {1, config_.vocab}, DType::kFloat32, false);
        for (int layer = 0; layer < config_.layers; ++layer)
            for (const char* kind : {"k_", "v_"}) {
                const auto stem = kind + std::to_string(layer);
                const auto input = "cache_" + stem;
                const auto output = "present_" + stem;
                require(*decoder_, input, {config_.capacity, config_.cache_width}, DType::kFloat32,
                        true);
                require(*decoder_, output, {1, config_.cache_width}, DType::kFloat32, false);
                cache_.emplace_back(static_cast<float*>(decoder_->device_ptr(input)),
                                    decoder_->device_ptr(output));
            }
    }

    const char* task() const noexcept override { return kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<IImagesTextToText>(*this, kFields)};
    }

    TextResult run(const internal::ImagesTextToTextRequest& request,
                   internal::ConfigView options) override;

  private:
    const float* embed(int32_t token) const {
        if (token < 0 || token >= config_.vocab)
            throw std::invalid_argument("Unlimited-OCR token ID is out of range");
        return embedding_.data() + static_cast<std::size_t>(token) * config_.width;
    }

    const float* step(const float* embedding, int32_t position, std::vector<float>& mask);
    std::vector<float> image_features(ImageViews& views);
    int32_t next_token(const float* logits, const std::vector<int32_t>& history) const;

    Config config_;
    Tokenizer tokenizer_;
    std::vector<float> embedding_, newline_, separator_;
    std::unique_ptr<ITrtModule> global_, local_, decoder_;
    std::vector<std::pair<float*, const void*>> cache_;
    std::mutex mutex_;
};

std::vector<float> Pipeline::image_features(ImageViews& views) {
    const auto width = static_cast<std::size_t>(config_.width);
    std::vector<std::vector<float>> local;
    for (auto& view : views.local) {
        const auto output =
            local_->forward({{"pixels", {view.data(), {1, 3, 640, 640}, DType::kFloat32}}});
        const auto* row = static_cast<const float*>(output.at("features").data);
        local.emplace_back(row, row + 100 * width);
    }
    const auto output =
        global_->forward({{"pixels", {views.global.data(), {1, 3, 1024, 1024}, DType::kFloat32}}});
    const auto* global = static_cast<const float*>(output.at("features").data);
    std::vector<float> rows;
    auto append = [&](const float* begin, std::size_t elements) {
        rows.insert(rows.end(), begin, begin + elements);
    };
    for (int32_t row = 0; row < views.rows * 10; ++row) {
        for (int32_t column = 0; column < views.columns; ++column) {
            const auto& tile = local[(row / 10) * views.columns + column];
            append(tile.data() + (row % 10) * 10 * width, 10 * width);
        }
        append(newline_.data(), width);
    }
    for (int32_t row = 0; row < 16; ++row) {
        append(global + row * 16 * width, 16 * width);
        append(newline_.data(), width);
    }
    append(separator_.data(), width);
    if (!std::all_of(rows.begin(), rows.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("Unlimited-OCR produced nonfinite image features");
    return rows;
}

const float* Pipeline::step(const float* embedding, int32_t position, std::vector<float>& mask) {
    mask[position] = 0;
    const auto result = decoder_->forward({
        {"embedding", {const_cast<float*>(embedding), {1, config_.width}, DType::kFloat32}},
        {"position", {&position, {1}, DType::kInt32}},
        {"attention_mask", {mask.data(), {config_.capacity}, DType::kFloat32}},
    });
    const auto* logits = static_cast<const float*>(result.at("logits").data);
    for (const auto& [destination, source] : cache_)
        check_cuda(cudaMemcpyAsync(
            destination + static_cast<std::size_t>(position) * config_.cache_width, source,
            config_.cache_width * sizeof(float), cudaMemcpyDeviceToDevice, decoder_->stream()));
    return logits;
}

int32_t Pipeline::next_token(const float* logits, const std::vector<int32_t>& history) const {
    std::vector<bool> banned(config_.vocab);
    const auto n = static_cast<std::size_t>(config_.ngram_size);
    const auto window = static_cast<std::size_t>(config_.ngram_window);
    if (n > 0 && history.size() >= n) {
        const auto suffix = history.end() - static_cast<std::ptrdiff_t>(n - 1);
        const auto first = history.size() > window ? history.size() - window : 0;
        for (std::size_t index = first; index + n <= history.size(); ++index)
            if (std::equal(suffix, history.end(),
                           history.begin() + static_cast<std::ptrdiff_t>(index)))
                banned[history[index + n - 1]] = true;
    }
    float score = kMasked;
    int32_t best = config_.eos;
    for (int32_t token = 0; token < config_.vocab; ++token) {
        if (!std::isfinite(logits[token]))
            throw std::runtime_error("Unlimited-OCR produced nonfinite logits");
        if (!banned[token] && logits[token] > score) {
            best = token;
            score = logits[token];
        }
    }
    return best;
}

TextResult Pipeline::run(const internal::ImagesTextToTextRequest& request,
                         internal::ConfigView options) {
    internal::validate_config(kFields, options);
    if (!request.tools.empty() || request.messages.size() != 1 ||
        request.messages[0].role != internal::MessageRole::User)
        throw std::invalid_argument("Unlimited-OCR requires one user message without tools");
    const internal::ImageView* image = nullptr;
    std::string text;
    for (const auto& part : request.messages[0].parts) {
        if (const auto* candidate = std::get_if<internal::ImageView>(&part)) {
            if (image)
                throw std::invalid_argument("Unlimited-OCR accepts one image");
            image = candidate;
        } else if (const auto* value = std::get_if<internal::TextPartView>(&part)) {
            text += value->text;
        } else {
            throw std::invalid_argument("Unlimited-OCR accepts image and text parts");
        }
    }
    if (!image)
        throw std::invalid_argument("Unlimited-OCR requires an image");

    const auto setup = Clock::now();
    auto prompt = tokenizer_.encode(text);
    if (std::find(prompt.begin(), prompt.end(), config_.image_token) != prompt.end())
        throw std::invalid_argument("Unlimited-OCR received an image placeholder inside user text");
    const auto grid = tile_grid(*image);
    const auto image_rows = 273 + grid.rows * 10 * (grid.columns * 10 + 1);
    const auto prompt_size = 1 + static_cast<std::int64_t>(prompt.size()) + image_rows;
    const auto remaining = config_.capacity - prompt_size;
    const auto budget = internal::config_get<int64_t>(options, kFields, "max_new_tokens")
                            .value_or(std::min<std::int64_t>(512, remaining));
    if (budget <= 0 || budget > remaining)
        throw internal::ConfigError("Unlimited-OCR prompt and generation exceed bundle capacity");
    auto views = prepare_views(*image, grid);
    const auto setup_ms = milliseconds(setup);
    const std::lock_guard lock(mutex_);
    const auto prefill = Clock::now();
    const auto features = image_features(views);
    const auto cache_bytes =
        static_cast<std::size_t>(config_.capacity) * config_.cache_width * sizeof(float);
    for (const auto& entry : cache_)
        check_cuda(cudaMemsetAsync(entry.first, 0, cache_bytes, decoder_->stream()));
    std::vector<float> mask(config_.capacity, kMasked);
    int32_t position = 0;
    auto* logits = step(embed(config_.bos), position++, mask);
    for (int32_t row = 0; row < image_rows; ++row)
        logits =
            step(features.data() + static_cast<std::size_t>(row) * config_.width, position++, mask);
    for (const auto token : prompt)
        logits = step(embed(token), position++, mask);
    const auto prefill_ms = milliseconds(prefill);
    const auto decode = Clock::now();
    std::vector<int32_t> generated;
    std::vector<int32_t> history(1, config_.bos);
    history.insert(history.end(), image_rows, config_.image_token);
    history.insert(history.end(), prompt.begin(), prompt.end());
    while (true) {
        const auto token = next_token(logits, history);
        generated.push_back(token);
        if (token == config_.eos || generated.size() == static_cast<std::size_t>(budget))
            break;
        history.push_back(token);
        if (position - prompt_size >= config_.sliding_window)
            mask[position - config_.sliding_window] = kMasked;
        logits = step(embed(token), position++, mask);
    }
    decoder_->sync();
    TextResult result{tokenizer_.decode(generated), std::move(generated), prefill_ms,
                      milliseconds(decode)};
    result.setup_ms = setup_ms;
    return result;
}

} // namespace
} // namespace trtmc::unlimited_ocr

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("unlimited_ocr does not support --kv-cache-size");
    if (context.reader.info().family != "unlimited_ocr" ||
        context.reader.info().task != trtmc::internal::IImagesTextToText::kTask)
        throw std::invalid_argument("Unlimited-OCR requires its fixed images_text_to_text bundle");
    return new trtmc::unlimited_ocr::Pipeline(context);
}
