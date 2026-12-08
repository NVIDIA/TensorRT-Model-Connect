/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/llava_next/runtime/image_layout.h"
#include "families/llava_next/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <vector>

namespace trtmc::llava_next {
namespace {
constexpr int32_t kTile = 336;
constexpr int32_t kPatch = 14;
constexpr int32_t kVisionRows = (kTile / kPatch) * (kTile / kPatch);
constexpr std::array<GridSize, 5> kGrids{
    {{336, 672}, {672, 336}, {672, 672}, {1008, 336}, {336, 1008}}};
constexpr std::array kConfig{
    internal::ConfigField{"max_new_tokens", internal::ConfigKind::I64,
                          internal::ConfigValue{int64_t{32}}, "Maximum generated tokens"},
    internal::ConfigField{"do_sample", internal::ConfigKind::Bool, internal::ConfigValue{false},
                          "Greedy decoding only"},
};

std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* entry = reader.find_section(name);
    if (!entry || entry->length == 0)
        throw std::runtime_error(std::string("LLaVA-NeXT bundle is missing ") + name);
    return reader.read_section(name);
}

int32_t bounded_int(const nlohmann::json& cfg, const char* key, int32_t minimum, int32_t maximum) {
    const auto& value = cfg.at(key);
    if (!value.is_number_unsigned() || value.get<uint64_t>() > static_cast<uint64_t>(maximum) ||
        value.get<uint64_t>() < static_cast<uint64_t>(minimum))
        throw std::runtime_error(std::string("Invalid LLaVA-NeXT bundle field ") + key);
    return value.get<int32_t>();
}

struct Config {
    int32_t length;
    int32_t hidden;
    int32_t layers;
    int32_t kv_width;
    int32_t vocab;
    int32_t bos;
    int32_t eos;
    int32_t image;
};

void verify_io(const ITrtModule& module, const std::string& name, DType type,
               const std::vector<int64_t>& shape, bool input) {
    const auto info = input ? module.input_info() : module.output_info();
    const auto found =
        std::find_if(info.begin(), info.end(), [&](const auto& item) { return item.name == name; });
    if (found == info.end() || found->dtype != type || module.tensor_shape(name) != shape)
        throw std::runtime_error("Invalid LLaVA-NeXT engine tensor " + name);
}

const float* output(const TensorMap& outputs, const std::string& key,
                    const std::vector<int64_t>& shape) {
    const auto found = outputs.find(key);
    if (found == outputs.end() || !found->second.data || found->second.dtype != DType::kFloat32 ||
        found->second.shape != shape)
        throw std::runtime_error("Invalid LLaVA-NeXT engine result " + key);
    const auto* values = static_cast<const float*>(found->second.data);
    if (!std::all_of(values, values + found->second.numel(),
                     [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("Nonfinite LLaVA-NeXT engine result " + key);
    return values;
}

class Pipeline final : public internal::IModel, public internal::IImagesTextToText {
  public:
    Pipeline(std::unique_ptr<ITrtModule> vision, std::unique_ptr<ITrtModule> decoder,
             std::unique_ptr<ITokenizer> tokenizer, Config config, std::vector<float> newline)
        : vision_(std::move(vision)), decoder_(std::move(decoder)),
          tokenizer_(std::move(tokenizer)), cfg_(config), newline_(std::move(newline)) {
        verify_io(*vision_, "pixel_values", DType::kFloat32, {1, 3, kTile, kTile}, true);
        verify_io(*vision_, "image_features", DType::kFloat32, {kVisionRows, cfg_.hidden}, false);
        const auto dynamic_input = [&](const char* name, DType type,
                                       const std::vector<int64_t>& min,
                                       const std::vector<int64_t>& max) {
            if (!decoder_->has_input(name) || decoder_->tensor_dtype(name) != type ||
                decoder_->input_profile_shape(name, decoder_->profile_idx(),
                                              ProfileShapeSelector::kMin) != min ||
                decoder_->input_profile_shape(name, decoder_->profile_idx(),
                                              ProfileShapeSelector::kMax) != max)
                throw std::runtime_error(std::string("Invalid LLaVA-NeXT engine profile ") + name);
        };
        dynamic_input("ids", DType::kInt32, {1}, {cfg_.length});
        dynamic_input("positions", DType::kInt32, {1}, {cfg_.length});
        dynamic_input("attention_mask", DType::kFloat32, {1, 2}, {cfg_.length, 2 * cfg_.length});
        dynamic_input("image_rows", DType::kFloat32, {1, cfg_.hidden}, {cfg_.length, cfg_.hidden});
        dynamic_input("image_mask", DType::kInt32, {1, 1}, {cfg_.length, 1});
        verify_io(*decoder_, "logits", DType::kFloat32, {1, cfg_.vocab}, false);
        for (int32_t layer = 0; layer < cfg_.layers; ++layer)
            for (const auto* type : {"k", "v"}) {
                const auto suffix = std::string(type) + "_" + std::to_string(layer);
                names_.push_back({"cache_" + suffix, "present_" + suffix});
                dynamic_input(names_.back().first.c_str(), DType::kFloat16, {1, cfg_.kv_width},
                              {cfg_.length, cfg_.kv_width});
                verify_io(*decoder_, names_.back().second, DType::kFloat16,
                          {cfg_.length, cfg_.kv_width}, false);
            }
        for (std::size_t i = 0; i < names_.size(); ++i) {
            // Use the last row as a separate, zero-initialized sentinel for the empty prefix.
            cache_.push_back(DeviceTensor::zeros({cfg_.length + 1, cfg_.kv_width}, DType::kFloat16,
                                                 decoder_->stream()));
            if (!cache_.back().data())
                throw std::runtime_error("Unable to allocate LLaVA-NeXT cache");
        }
    }

    const char* task() const noexcept override { return internal::IImagesTextToText::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {
            internal::bind<internal::IImagesTextToText>(*this, {kConfig.data(), kConfig.size()})};
    }

    TextResult run(const internal::ImagesTextToTextRequest& request,
                   internal::ConfigView options) override {
        const Span<const internal::ConfigField> fields{kConfig.data(), kConfig.size()};
        internal::validate_config(fields, options);
        const auto max_new = *internal::config_get<int64_t>(options, fields, "max_new_tokens");
        if (*internal::config_get<bool>(options, fields, "do_sample") || max_new <= 0 ||
            max_new > cfg_.length)
            throw internal::ConfigError("LLaVA-NeXT requires a positive greedy generation budget");
        if (request.messages.size() != 1 || !request.tools.empty() ||
            request.messages[0].role != internal::MessageRole::User ||
            request.messages[0].parts.size() != 2)
            throw std::invalid_argument("LLaVA-NeXT requires one user image and question");
        const auto* image = std::get_if<internal::ImageView>(&request.messages[0].parts[0]);
        const auto* question = std::get_if<internal::TextPartView>(&request.messages[0].parts[1]);
        if (!image || !question || question->text.empty() || !image->data ||
            image->format != internal::ImageFormat::Float32 || image->channels != 3 ||
            image->height > 16384 || image->width > 16384)
            throw std::invalid_argument(
                "LLaVA-NeXT requires one float32 RGB image then a question");
        const auto layout = image_layout(image->height, image->width, kTile, kPatch,
                                         {kGrids.data(), kGrids.size()});
        const auto pixels = static_cast<std::size_t>(image->height) * image->width * 3;
        if (image->byte_size != pixels * sizeof(float))
            throw std::invalid_argument("LLaVA-NeXT image must be contiguous float32 RGB");
        const auto count = layout.feature_count();
        const auto budget = static_cast<std::size_t>(cfg_.length - max_new);
        if (count >= budget ||
            question->text.size() > (budget - count) * tokenizer_->longest_token() ||
            question->text.find("<image>") != std::string_view::npos)
            throw std::invalid_argument("LLaVA-NeXT question exceeds the text contract");

        std::string prompt = "[INST] ";
        for (std::size_t i = 0; i < count; ++i)
            prompt += "<image>";
        prompt += "\n";
        prompt += question->text;
        prompt += " [/INST]";
        auto ids = tokenizer_->encode(prompt);
        if (ids.empty() || ids.front() != cfg_.bos ||
            ids.size() + static_cast<std::size_t>(max_new) > static_cast<std::size_t>(cfg_.length))
            throw internal::ConfigError("LLaVA-NeXT prompt and output exceed the built context");
        if (static_cast<std::size_t>(std::count(ids.begin(), ids.end(), cfg_.image)) != count ||
            !std::all_of(ids.begin(), ids.end(),
                         [this](int32_t id) { return id >= 0 && id < cfg_.vocab; }))
            throw std::invalid_argument("LLaVA-NeXT prompt has invalid token IDs");

        std::scoped_lock guard(mutex_);
        auto tiles = preprocess_image(layout, {static_cast<const float*>(image->data), pixels});
        std::vector<float> features;
        const auto tile_features = static_cast<std::size_t>(kVisionRows) * cfg_.hidden;
        features.reserve(tiles.size() * tile_features);
        for (auto& tile : tiles) {
            auto outputs = vision_->forward(
                {{"pixel_values", Tensor{tile.data(), {1, 3, kTile, kTile}, DType::kFloat32}}});
            const auto* values = output(outputs, "image_features", {kVisionRows, cfg_.hidden});
            features.insert(features.end(), values, values + tile_features);
        }
        auto packed = pack_features(layout, {features.data(), features.size()},
                                    {newline_.data(), newline_.size()});
        std::vector<float> embeddings(ids.size() * cfg_.hidden);
        std::vector<int32_t> selected(ids.size());
        std::size_t row = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            selected[i] = ids[i] == cfg_.image;
            if (selected[i]) {
                std::copy_n(packed.data() + row * cfg_.hidden, cfg_.hidden,
                            embeddings.data() + i * cfg_.hidden);
                ++row;
            }
        }
        auto next = step({ids.data(), ids.size()}, embeddings.data(), selected.data(), 0);
        auto position = static_cast<int32_t>(ids.size());
        std::vector<float> blank(cfg_.hidden);
        int32_t use_image = 0;
        TextResult result;
        for (int64_t i = 0; i < max_new; ++i) {
            result.token_ids.push_back(next);
            if (next == cfg_.eos || i + 1 == max_new)
                break;
            next = step({&next, 1}, blank.data(), &use_image, position++);
        }
        result.text = tokenizer_->decode(result.token_ids);
        return result;
    }

  private:
    int32_t step(Span<int32_t> ids, float* embeddings, int32_t* selected, int32_t position) {
        const auto count = static_cast<int32_t>(ids.size());
        const auto cache_rows = std::max(1, position);
        const auto stride = static_cast<std::size_t>(cfg_.kv_width) * sizeof(uint16_t);
        for (std::size_t i = 0; i < names_.size(); ++i) {
            auto* origin = static_cast<char*>(cache_[i].data());
            decoder_->bind_external(names_[i].first,
                                    position ? origin : origin + cfg_.length * stride,
                                    {cache_rows, cfg_.kv_width});
            decoder_->bind_external(names_[i].second, origin + position * stride);
        }
        const auto keys = cache_rows + count;
        std::vector<float> mask(static_cast<std::size_t>(count) * keys,
                                -std::numeric_limits<float>::infinity());
        for (int32_t i = 0; i < count; ++i) {
            auto first = mask.begin() + static_cast<std::size_t>(i) * keys;
            std::fill_n(first, position, 0.0F);
            std::fill_n(first + cache_rows, i + 1, 0.0F);
        }
        std::vector<int32_t> positions(ids.size());
        std::iota(positions.begin(), positions.end(), position);
        const auto output_map = decoder_->forward({
            {"ids", Tensor{ids.data(), {count}, DType::kInt32}},
            {"positions", Tensor{positions.data(), {count}, DType::kInt32}},
            {"attention_mask", Tensor{mask.data(), {count, keys}, DType::kFloat32}},
            {"image_rows", Tensor{embeddings, {count, cfg_.hidden}, DType::kFloat32}},
            {"image_mask", Tensor{selected, {count, 1}, DType::kInt32}},
        });
        const auto* logits = output(output_map, "logits", {1, cfg_.vocab});
        return greedy_token({logits, static_cast<std::size_t>(cfg_.vocab)},
                            tokenizer_->vocabulary_size());
    }

    std::vector<DeviceTensor> cache_;
    std::vector<std::pair<std::string, std::string>> names_;
    std::unique_ptr<ITrtModule> vision_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<ITokenizer> tokenizer_;
    Config cfg_;
    std::vector<float> newline_;
    std::mutex mutex_;
};
} // namespace
} // namespace trtmc::llava_next

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::llava_next;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("llava_next does not support --kv-cache-size");
    if (context.reader.info().task != "images_text_to_text")
        throw std::invalid_argument("LLaVA-NeXT requires images_text_to_text");
    const auto runtime = section(context.reader, "runtime.json");
    const auto metadata = nlohmann::json::parse(runtime.begin(), runtime.end());
    const auto vocab = bounded_int(metadata, "vocab", 4, 32064);
    const Config cfg{
        bounded_int(metadata, "length", 2944, 4096),
        bounded_int(metadata, "hidden", 2, 4096),
        bounded_int(metadata, "layers", 1, 32),
        bounded_int(metadata, "kv_width", 2, 4096),
        vocab,
        bounded_int(metadata, "bos", 1, 1),
        bounded_int(metadata, "eos", 0, vocab - 1),
        bounded_int(metadata, "image", 0, vocab - 1),
    };
    if (cfg.kv_width > cfg.hidden || cfg.kv_width % 128 != 0)
        throw std::runtime_error("LLaVA-NeXT cache rows must be 256-byte aligned");
    const auto raw_tokens = section(context.reader, "tokenizer.json");
    auto tokenizer = make_tokenizer({raw_tokens.data(), raw_tokens.size()});
    if (!tokenizer || tokenizer->id_for_token("<image>") != cfg.image ||
        tokenizer->id_for_token("</s>") != cfg.eos ||
        tokenizer->vocabulary_size() > static_cast<std::size_t>(cfg.vocab))
        throw std::runtime_error("Invalid LLaVA-NeXT bundle tokenizer");
    const auto raw_newline = section(context.reader, "image_newline.bin");
    std::vector<float> newline(cfg.hidden);
    if (raw_newline.size() != newline.size() * sizeof(float))
        throw std::runtime_error("Invalid LLaVA-NeXT image newline size");
    std::memcpy(newline.data(), raw_newline.data(), raw_newline.size());
    if (!std::all_of(newline.begin(), newline.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("Invalid LLaVA-NeXT image newline values");

    const auto load = [&](const char* key) {
        const auto plan = section(context.reader, key);
        auto module = context.backend.create_module(plan.data(), plan.size(), {});
        if (!module || !module->ok())
            throw std::runtime_error(std::string("Unable to load LLaVA-NeXT plan ") + key);
        return module;
    };
    return new Pipeline(load("vision.plan"), load("decoder.plan"), std::move(tokenizer), cfg,
                        std::move(newline));
}
