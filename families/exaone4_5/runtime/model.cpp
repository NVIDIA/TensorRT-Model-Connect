/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "model.h"

#include "json.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace trtmc::exaone4_5 {
namespace {

using internal::ConfigField;
using internal::ConfigKind;
using Clock = std::chrono::steady_clock;
constexpr ConfigField kFields[] = {
    {"max_new_tokens", ConfigKind::I64, std::nullopt, "Maximum number of generated tokens"},
    {"temperature", ConfigKind::F64, 1.0, "Use temperature 0 or top_k 1 for greedy decoding"},
    {"top_k", ConfigKind::I64, std::int64_t{1}, "Use top_k 1 for greedy decoding"},
    {"top_p", ConfigKind::F64, 1.0, "In (0, 1]. Greedy decoding is unaffected."},
};
constexpr std::string_view image_marker = "<|image_pad|>";

std::vector<char> require_section(const BundleReader& reader, std::string_view name) {
    const auto* section = reader.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error("EXAONE 4.5 bundle has no " + std::string(name));
    return reader.read_section(name);
}

int positive(const nlohmann::json& data, const char* name, int maximum) {
    const auto& value = data.at(name);
    if (!value.is_number_unsigned() || value.get<std::uint64_t>() == 0 ||
        value.get<std::uint64_t>() > static_cast<std::uint64_t>(maximum))
        throw std::invalid_argument("EXAONE 4.5 has an invalid bundle field " + std::string(name));
    return value.get<int>();
}

RuntimeConfig parse_config(const BundleReader& reader) {
    const auto bytes = require_section(reader, "runtime.json");
    const auto data = parse_json({bytes.data(), bytes.size()}, "runtime.json");
    if (positive(data, "version", 1) != 1)
        throw std::invalid_argument("unsupported EXAONE 4.5 bundle version");
    const auto capacity = positive(data, "capacity", 8192);
    const auto hidden = positive(data, "hidden_size", 16384);
    const auto vocab = positive(data, "vocab_size", 1048576);
    ImageConfig image{positive(data, "patch", 32),
                      positive(data, "temporal", 4),
                      positive(data, "merge", 8),
                      positive(data, "window", 128),
                      positive(data, "vision_head_dim", 256),
                      positive(data, "min_pixels", 4096 * 32 * 32),
                      positive(data, "max_pixels", 4096 * 32 * 32)};
    if (image.head_dim % 4 != 0 || image.min_pixels > image.max_pixels ||
        image.max_pixels / (image.patch * image.patch) > 4096)
        throw std::invalid_argument("EXAONE 4.5 has invalid vision geometry");
    return {capacity,
            positive(data, "chunk", std::min(capacity, 64)),
            hidden,
            positive(data, "layers", 128),
            positive(data, "kv_heads", 128),
            positive(data, "head_dim", 256),
            vocab,
            positive(data, "eos_token_id", vocab - 1),
            positive(data, "image_token_id", vocab - 1),
            image};
}

Tokenizer load_tokenizer(const BundleReader& reader) {
    const auto data = require_section(reader, "tokenizer.json");
    return Tokenizer(std::string_view(data.data(), data.size()));
}

std::unique_ptr<ITrtModule> load_engine(const BundleReader& reader, IBackend& backend,
                                        const char* name, cudaStream_t stream) {
    const auto data = require_section(reader, name);
    ModuleCreateOptions options{};
    options.stream = stream;
    auto module = backend.create_module(data.data(), data.size(), options);
    if (module == nullptr || !module->ok())
        throw std::runtime_error("EXAONE 4.5 could not load " + std::string(name));
    return module;
}

void require_profile(const ITrtModule& module, const char* name, DType dtype,
                     const std::vector<int64_t>& minimum, const std::vector<int64_t>& maximum) {
    const bool valid = module.has_input(name) && module.tensor_dtype(name) == dtype &&
                       module.input_profile_shape(name, 0, ProfileShapeSelector::kMin) == minimum &&
                       module.input_profile_shape(name, 0, ProfileShapeSelector::kMax) == maximum;
    if (!valid)
        throw std::runtime_error("EXAONE 4.5 has an incompatible engine input " +
                                 std::string(name));
}

const Tensor& checked_output(const TensorMap& outputs, const char* name, DType dtype,
                             const std::vector<int64_t>& shape) {
    const auto iter = outputs.find(name);
    if (iter == outputs.end() || iter->second.dtype != dtype || iter->second.shape != shape ||
        iter->second.data == nullptr)
        throw std::runtime_error("EXAONE 4.5 has an incompatible engine output " +
                                 std::string(name));
    return iter->second;
}

double milliseconds(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

struct PromptImage {
    internal::ImageView input;
    Grid grid;
};

struct Prompt {
    std::vector<int32_t> ids;
    std::vector<PromptImage> images;
};

Prompt prepare_prompt(const internal::ImagesTextToTextRequest& request, const RuntimeConfig& config,
                      const Tokenizer& tokenizer) {
    using internal::MessageRole;
    if (!request.tools.empty() || request.messages.empty() ||
        request.messages[request.messages.size() - 1].role != MessageRole::User)
        throw std::invalid_argument("EXAONE 4.5 requires a final user message without tools");
    if (request.messages.size() > static_cast<std::size_t>(config.capacity))
        throw std::invalid_argument("EXAONE 4.5 message count exceeds the sequence capacity");

    Prompt prompt;
    std::string text;
    std::size_t image_tokens = 0;
    const auto max_bytes = tokenizer.max_bytes(config.capacity);
    const auto append = [&](std::string_view value) {
        if (value.size() > max_bytes - text.size())
            throw std::invalid_argument("EXAONE 4.5 text exceeds the sequence capacity");
        text.append(value);
    };
    for (const auto& message : request.messages) {
        if (message.role == MessageRole::System && text.empty())
            append("<|system|>\n");
        else if (message.role == MessageRole::User)
            append("<|user|>\n");
        else if (message.role == MessageRole::Assistant)
            append("<|assistant|>\n<think>\n\n</think>\n\n");
        else
            throw std::invalid_argument("EXAONE 4.5 does not support this message role");

        for (const auto& part : message.parts) {
            if (const auto* words = std::get_if<internal::TextPartView>(&part)) {
                for (const std::string_view marker :
                     {image_marker, std::string_view("<|video_pad|>"), std::string_view("<vision>"),
                      std::string_view("</vision>"), std::string_view("<|endofturn|>"),
                      std::string_view("<|assistant|>"), std::string_view("<|user|>"),
                      std::string_view("<|system|>")}) {
                    if (words->text.find(marker) != std::string_view::npos)
                        throw std::invalid_argument("EXAONE 4.5 reserved prompt marker");
                }
                append(words->text);
                continue;
            }
            const auto* image = std::get_if<internal::ImageView>(&part);
            if (image == nullptr || message.role != MessageRole::User)
                throw std::invalid_argument("EXAONE 4.5 supports text and user image parts");
            const auto grid = image_grid(*image, config.image);
            const int count = grid.rows() / (config.image.merge * config.image.merge);
            image_tokens += count;
            if (image_tokens >= static_cast<std::size_t>(config.capacity))
                throw std::invalid_argument("EXAONE 4.5 image tokens exceed the sequence capacity");
            append("<vision>");
            for (int i = 0; i < count; ++i)
                append(image_marker);
            append("</vision>\n");
            prompt.images.push_back({*image, grid});
        }
        append("<|endofturn|>\n");
    }
    if (prompt.images.empty())
        throw std::invalid_argument("EXAONE 4.5 expects at least one image");
    append("<|assistant|>\n<think>\n\n</think>\n\n");
    prompt.ids = tokenizer.encode(text, config.capacity);
    if (prompt.ids.empty())
        throw std::invalid_argument("EXAONE 4.5 prompt encoded to no tokens");
    return prompt;
}
} // namespace

ExaoneModel::ExaoneModel(const BundleReader& reader, IBackend& backend)
    : config_(parse_config(reader)), tokenizer_(load_tokenizer(reader)),
      embedding_(require_section(reader, "embedding.bf16")) {
    const auto& c = config_;
    if (embedding_.size() != static_cast<std::size_t>(c.vocab_size) * c.hidden_size * 2)
        throw std::runtime_error("EXAONE 4.5 token embedding length does not match the vocabulary");
    if (tokenizer_.encode(image_marker, 1) != std::vector<int32_t>{c.image_token} ||
        tokenizer_.encode("<|endofturn|>", 1) != std::vector<int32_t>{c.eos})
        throw std::runtime_error("EXAONE 4.5 special-token metadata does not match the tokenizer");
    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
        throw std::runtime_error("EXAONE 4.5 could not create its CUDA stream");
    stream_.reset(stream);
    vision_ = load_engine(reader, backend, "vision.plan", stream);
    decoder_ = load_engine(reader, backend, "decoder.plan", stream);
    const int minimum = c.image.merge * c.image.merge;
    const int maximum = c.image.max_pixels / (c.image.patch * c.image.patch);
    const int values = c.image.patch_values(), half = c.image.head_dim / 2;
    require_profile(*vision_, "patches", DType::kBFloat16, {minimum, values}, {maximum, values});
    require_profile(*vision_, "vision_cos", DType::kFloat32, {minimum, half}, {maximum, half});
    require_profile(*vision_, "vision_sin", DType::kFloat32, {minimum, half}, {maximum, half});
    require_profile(*vision_, "window_ids", DType::kInt32, {minimum}, {maximum});
    require_profile(*decoder_, "inputs_embeds", DType::kBFloat16, {1, c.hidden_size},
                    {c.chunk, c.hidden_size});
    require_profile(*decoder_, "position_id", DType::kInt32, {1}, {c.chunk});
    require_profile(*decoder_, "key_positions", DType::kInt32, {1}, {c.capacity});
    if (!decoder_->has_output("logits") || decoder_->tensor_dtype("logits") != DType::kFloat32 ||
        decoder_->tensor_shape("logits") != std::vector<int64_t>{1, c.vocab_size} ||
        !vision_->has_output("image_embeds") ||
        vision_->tensor_dtype("image_embeds") != DType::kBFloat16 ||
        vision_->tensor_shape("image_embeds") !=
            std::vector<int64_t>{maximum / minimum, c.hidden_size})
        throw std::runtime_error("EXAONE 4.5 engine output metadata mismatch");
    cache_ = std::make_unique<KvCache>(c.layers, c.kv_heads, c.head_dim, c.capacity,
                                       DType::kBFloat16, stream);
    if (!cache_->ok())
        throw std::runtime_error("EXAONE 4.5 could not allocate its KV cache");
    cache_->bind(*decoder_);
}

std::vector<internal::TaskInstance> ExaoneModel::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, Span<const ConfigField>(kFields))};
}

std::vector<std::uint16_t> ExaoneModel::encode_image(const internal::ImageView& image,
                                                     const Grid& grid) {
    auto prepared = preprocess_image(image, grid, config_.image);
    const auto rows = grid.rows();
    const auto half = config_.image.head_dim / 2;
    const auto out_rows = rows / (config_.image.merge * config_.image.merge);
    TensorMap inputs{
        {"patches",
         {prepared.patches.data(), {rows, config_.image.patch_values()}, DType::kBFloat16}},
        {"vision_cos", {prepared.cos.data(), {rows, half}, DType::kFloat32}},
        {"vision_sin", {prepared.sin.data(), {rows, half}, DType::kFloat32}},
        {"window_ids", {prepared.window_ids.data(), {rows}, DType::kInt32}},
    };
    const auto outputs = vision_->forward(inputs);
    const auto output =
        checked_output(outputs, "image_embeds", DType::kBFloat16, {out_rows, config_.hidden_size});
    const auto* features = static_cast<const std::uint16_t*>(output.data);
    return {features, features + output.numel()};
}

void ExaoneModel::embed(std::int32_t token, std::uint16_t* output) const {
    if (token < 0 || token >= config_.vocab_size)
        throw std::out_of_range("EXAONE 4.5 token id is outside the embedding table");
    const auto row_bytes = static_cast<std::size_t>(config_.hidden_size) * 2;
    std::memcpy(output, embedding_.data() + token * row_bytes, row_bytes);
}

std::int32_t ExaoneModel::step(std::uint16_t* data, int rows) {
    TensorMap inputs{{"inputs_embeds", {data, {rows, config_.hidden_size}, DType::kBFloat16}}};
    cache_->prepare(inputs, rows);
    const auto outputs = decoder_->forward(inputs);
    const auto output = checked_output(outputs, "logits", DType::kFloat32, {1, config_.vocab_size});
    cache_->commit(rows);
    const auto* logits = static_cast<const float*>(output.data);
    const auto* end = logits + config_.vocab_size;
    if (!std::all_of(logits, end, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error("EXAONE 4.5 decoder returned non-finite logits");
    return static_cast<std::int32_t>(std::max_element(logits, end) - logits);
}

TextResult ExaoneModel::run(const internal::ImagesTextToTextRequest& request,
                            internal::ConfigView supplied) {
    const Span<const ConfigField> fields(kFields);
    internal::validate_config(fields, supplied);
    const auto requested = internal::config_get<std::int64_t>(supplied, fields, "max_new_tokens");
    const auto temperature = *internal::config_get<double>(supplied, fields, "temperature");
    const auto top_k = *internal::config_get<std::int64_t>(supplied, fields, "top_k");
    const auto top_p = *internal::config_get<double>(supplied, fields, "top_p");
    if (requested && *requested < 1)
        throw internal::ConfigError("EXAONE 4.5 max_new_tokens must be positive");
    if (!std::isfinite(temperature) || temperature < 0 || top_k < 0 || !(top_p > 0 && top_p <= 1) ||
        (top_k != 1 && temperature != 0))
        throw internal::ConfigError("EXAONE 4.5 supports greedy decoding only");
    std::lock_guard lock(mutex_);
    cache_->reset();
    const auto setup_start = Clock::now();
    const auto prompt = prepare_prompt(request, config_, tokenizer_);
    const auto rows = prompt.ids.size();
    const auto width = static_cast<std::size_t>(config_.hidden_size);
    std::vector<std::uint16_t> embeddings(rows * width);
    std::size_t row = 0;
    for (const auto& image : prompt.images) {
        while (row < rows && prompt.ids[row] != config_.image_token) {
            embed(prompt.ids[row], embeddings.data() + row * width);
            ++row;
        }
        const auto count = static_cast<std::size_t>(image.grid.rows()) /
                           (config_.image.merge * config_.image.merge);
        if (count > rows - row ||
            !std::all_of(prompt.ids.begin() + row, prompt.ids.begin() + row + count,
                         [&](auto id) { return id == config_.image_token; }))
            throw std::runtime_error("EXAONE 4.5 placeholder count does not match image tokens");
        const auto features = encode_image(image.input, image.grid);
        std::copy(features.begin(), features.end(), embeddings.data() + row * width);
        row += count;
    }
    for (; row < rows; ++row) {
        if (prompt.ids[row] == config_.image_token)
            throw std::runtime_error("EXAONE 4.5 found a stray image placeholder");
        embed(prompt.ids[row], embeddings.data() + row * width);
    }
    const double setup_ms = milliseconds(setup_start);

    const auto prefill_start = Clock::now();
    std::int32_t first = 0;
    for (int offset = 0; offset < static_cast<int>(rows);) {
        const int chunk = std::min(config_.chunk, static_cast<int>(rows) - offset);
        first = step(embeddings.data() + offset * width, chunk);
        offset += chunk;
    }
    const double prefill_ms = milliseconds(prefill_start);
    const auto decode_start = Clock::now();
    const auto remaining =
        static_cast<std::int64_t>(config_.capacity) - static_cast<std::int64_t>(rows) + 1;
    const auto limit = static_cast<std::size_t>(std::min(remaining, requested.value_or(remaining)));
    std::vector<std::int32_t> generated{first};
    std::vector<std::uint16_t> embedding(width);
    while (generated.back() != config_.eos && generated.size() < limit) {
        embed(generated.back(), embedding.data());
        generated.push_back(step(embedding.data(), 1));
    }
    const auto decode_ms = milliseconds(decode_start);
    auto text = tokenizer_.decode(generated);
    TextResult result(std::move(text), std::move(generated), prefill_ms, decode_ms);
    result.setup_ms = setup_ms;
    return result;
}

} // namespace trtmc::exaone4_5
