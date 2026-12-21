/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/d1/runtime/decision.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>

namespace trtmc::d1 {
namespace {

const nlohmann::json& field(const nlohmann::json& object, const char* name) {
    if (!object.is_object() || !object.contains(name))
        throw std::invalid_argument(std::string("runtime.json lacks ") + name);
    return object.at(name);
}

// An integer field in [low, high]; floats and booleans are refused, not converted.
std::int64_t integer(const nlohmann::json& object, const char* name, std::int64_t low,
                     std::int64_t high) {
    const auto& value = field(object, name);
    if (!value.is_number_integer())
        throw std::invalid_argument(std::string("runtime.json ") + name + " must be an integer");
    const bool in_range =
        value.is_number_unsigned()
            ? value.get<std::uint64_t>() <= static_cast<std::uint64_t>(high) &&
                  static_cast<std::int64_t>(value.get<std::uint64_t>()) >= low
            : value.get<std::int64_t>() >= low && value.get<std::int64_t>() <= high;
    if (!in_range)
        throw std::invalid_argument(std::string("runtime.json ") + name + " is out of range");
    return value.is_number_unsigned() ? static_cast<std::int64_t>(value.get<std::uint64_t>())
                                      : value.get<std::int64_t>();
}

double number(const nlohmann::json& object, const char* name) {
    const auto& value = field(object, name);
    if (!value.is_number() || !std::isfinite(value.get<double>()) || value.get<double>() <= 0)
        throw std::invalid_argument(std::string("runtime.json ") + name +
                                    " must be a positive number");
    return value.get<double>();
}

void expect(std::int64_t actual, std::int64_t expected, const char* name) {
    if (actual != expected)
        throw std::invalid_argument(std::string("runtime.json ") + name +
                                    " differs from the release");
}

std::string repeat(const std::string& text, std::size_t count) {
    std::string out;
    out.reserve(text.size() * count);
    for (std::size_t i = 0; i < count; ++i)
        out += text;
    return out;
}

// Replace each "<image>" with its image's token markup, as the processor does; the counts must
// agree.
std::string expand(const std::string& text, const std::vector<PreparedImage>& images) {
    static const std::string kImage = "<image>";
    std::string out;
    std::size_t start = 0, used = 0;
    for (auto at = text.find(kImage); at != std::string::npos; at = text.find(kImage, start)) {
        if (used == images.size())
            throw std::invalid_argument("the prompt holds more <image> markers than images");
        out.append(text, start, at - start);
        out += images[used++].markup;
        start = at + kImage.size();
    }
    if (used != images.size())
        throw std::invalid_argument("the prompt holds fewer <image> markers than images");
    out.append(text, start, std::string::npos);
    return out;
}

constexpr std::int64_t kBytesPerPixel = 3 * static_cast<std::int64_t>(sizeof(float));

RequestLimits parse_limits(const nlohmann::json& config) {
    RequestLimits limits;
    limits.max_sequence_length =
        static_cast<std::int32_t>(integer(config, "max_sequence_length", 256, 32768));
    const auto& image = field(config, "image");
    expect(integer(image, "patch_size", 1, 1024), 16, "patch_size");
    expect(integer(image, "downsample", 1, 16), 2, "downsample");
    expect(integer(image, "tile_size", 1, 1 << 16), 512, "tile_size");
    expect(integer(image, "min_image_tokens", 1, 1 << 20), 64, "min_image_tokens");
    expect(integer(image, "max_image_tokens", 1, 1 << 20), 256, "max_image_tokens");
    expect(integer(image, "max_patches", 1, 1 << 20), 1024, "max_patches");
    expect(integer(image, "cap_pixels", 1, std::int64_t{1} << 40), 1024 * 1024, "cap_pixels");
    if (number(image, "max_pixels_tolerance") != 2.0)
        throw std::invalid_argument("runtime.json max_pixels_tolerance differs from the release");
    static const std::vector<std::pair<std::int32_t, std::int32_t>> kReleaseGrids{
        {1, 2}, {2, 1}, {3, 1}, {1, 3}, {2, 2}, {4, 1}, {1, 4},  {5, 1},  {1, 5},
        {1, 6}, {6, 1}, {3, 2}, {2, 3}, {7, 1}, {1, 7}, {4, 2},  {2, 4},  {1, 8},
        {8, 1}, {1, 9}, {3, 3}, {9, 1}, {2, 5}, {5, 2}, {10, 1}, {1, 10},
    };
    const auto& grids = field(image, "grids");
    if (!grids.is_array() || grids.size() != kReleaseGrids.size())
        throw std::invalid_argument("runtime.json grids differs from the release tile grids");
    const auto in_grid_range = [](const nlohmann::json& v) {
        return v.is_number_unsigned() ? v.get<std::uint64_t>() >= 1 && v.get<std::uint64_t>() <= 10
                                      : v.get<std::int64_t>() >= 1 && v.get<std::int64_t>() <= 10;
    };
    for (const auto& grid : grids) {
        if (!grid.is_array() || grid.size() != 2 || !grid[0].is_number_integer() ||
            !grid[1].is_number_integer())
            throw std::invalid_argument("runtime.json grids must hold integer pairs");
        if (!in_grid_range(grid[0]) || !in_grid_range(grid[1]))
            throw std::invalid_argument("runtime.json grids differs from the release tile grids");
        limits.image.grids.emplace_back(static_cast<std::int32_t>(grid[0].get<std::int64_t>()),
                                        static_cast<std::int32_t>(grid[1].get<std::int64_t>()));
    }
    if (limits.image.grids != kReleaseGrids)
        throw std::invalid_argument("runtime.json grids differs from the release tile grids");
    return limits;
}

nlohmann::json parse_config(std::string_view runtime_json) {
    check_json(runtime_json, "runtime.json");
    auto config = nlohmann::json::parse(runtime_json.begin(), runtime_json.end());
    if (field(config, "precision") != "bf16")
        throw std::invalid_argument("runtime.json precision must be bf16");
    return config;
}

} // namespace

RequestLimits request_limits(std::string_view runtime_json) {
    return parse_limits(parse_config(runtime_json));
}

void check_decoded_image_bytes(const std::vector<std::pair<std::int32_t, std::int32_t>>& sizes) {
    std::int64_t total_bytes = 0;
    for (const auto& [height, width] : sizes) {
        if (height <= 0 || width <= 0 ||
            static_cast<std::int64_t>(height) > kMaxDecodedImageBytes / kBytesPerPixel / width)
            throw std::invalid_argument(
                "a d1 image needs positive dimensions within the 512 MiB decoded-byte budget");
        const std::int64_t bytes = static_cast<std::int64_t>(height) * width * kBytesPerPixel;
        if (bytes > kMaxDecodedImageBytes - total_bytes)
            throw std::invalid_argument(
                "the request's images exceed the 512 MiB decoded-byte budget");
        total_bytes += bytes;
    }
}

void check_image_sizes(const std::vector<std::pair<std::int32_t, std::int32_t>>& sizes,
                       const RequestLimits& limits) {
    check_decoded_image_bytes(sizes);
    std::int64_t tokens = 0;
    for (const auto& [height, width] : sizes) {
        tokens += image_token_count(height, width, limits.image);
        if (tokens > limits.max_sequence_length)
            throw std::invalid_argument(
                "the request's images need more tokens than the bundle's sequence capacity of " +
                std::to_string(limits.max_sequence_length) + " tokens");
    }
}

Runtime parse_runtime(std::string_view runtime_json, std::string_view tokenizer_json) {
    const auto config = parse_config(runtime_json);
    const auto limits = parse_limits(config);
    Runtime r;
    r.max_sequence_length = limits.max_sequence_length;
    r.image = limits.image;
    const auto& text = field(config, "text");
    r.text_width = integer(text, "hidden_size", 1, 1 << 16);
    const auto heads = integer(text, "num_attention_heads", 1, 1024);
    if (r.text_width % heads || (r.text_width / heads) % 2)
        throw std::invalid_argument("runtime.json attention geometry is invalid");
    r.head_dim = r.text_width / heads;
    const double theta = number(text, "rope_theta");
    // Mirrors the builder: theta, its inverse frequencies and every angle stay finite in float32.
    if (!(theta > 1.0 && theta <= 1e12))
        throw std::invalid_argument("runtime.json rope_theta must lie in (1, 1e12]");
    r.rope_theta = static_cast<float>(theta);
    for (std::int64_t j = 0; j < r.head_dim / 2; ++j) {
        const float inverse = 1.0F / std::pow(r.rope_theta, static_cast<float>(2 * j) /
                                                                static_cast<float>(r.head_dim));
        if (!std::isfinite(inverse) || inverse <= 0.0F)
            throw std::invalid_argument("runtime.json rope_theta gives a non-finite frequency");
        r.inverse_frequencies.push_back(inverse);
    }
    r.vocab_size = integer(text, "vocab_size", 1, 1 << 24);
    const auto& vision = field(config, "vision");
    r.vision_width = integer(vision, "hidden_size", 1, 1 << 16);
    r.position_side = static_cast<std::int32_t>(integer(vision, "position_side", 1, 1024));
    r.patch_values = integer(vision, "patch_values", 768, 768);
    r.image_token =
        static_cast<std::int32_t>(integer(config, "image_token_id", 0, r.vocab_size - 1));

    // A repeated key would silently replace an earlier value; the builder refuses it too.
    // tokenizer.json is parsed with std::map-backed nlohmann::json (not ordered_json) and holds
    // the full vocabulary object, so disable the ordered_json per-object key cap here.
    check_json(tokenizer_json, "tokenizer.json", 0);
    r.tokenizer = std::make_shared<Tokenizer>(tokenizer_json);
    if (r.tokenizer->id_limit() > r.vocab_size)
        throw std::invalid_argument("the tokenizer produces ids beyond the embedding table");
    std::vector<std::string> required{"<|startoftext|>", "<|im_start|>",  "<|im_end|>",
                                      "<|image_start|>", "<|image_end|>", "<|img_thumbnail|>"};
    for (const auto& [columns, rows] : r.image.grids)
        for (std::int32_t row = 1; row <= rows; ++row)
            for (std::int32_t column = 1; column <= columns; ++column)
                required.push_back("<|img_row_" + std::to_string(row) + "_col_" +
                                   std::to_string(column) + "|>");
    for (const auto& token : required) {
        const auto ids = r.tokenizer->encode(token);
        if (ids.size() != 1 || r.tokenizer->token_id(token) != ids[0])
            throw std::invalid_argument("the tokenizer lacks the special token " + token);
    }
    if (r.tokenizer->encode("<image>") != std::vector<std::int32_t>{r.image_token})
        throw std::invalid_argument("<image> is not the image token of runtime.json");
    return r;
}

PassPlan plan_passes(const Runtime& runtime, const Record& record,
                     const std::vector<PreparedImage>& images) try {
    const auto& tokenizer = *runtime.tokenizer;
    const auto budget = static_cast<std::size_t>(runtime.max_sequence_length);
    const auto max_bytes_per_token = tokenizer.longest_token_bytes();
    auto bytes_for = [&](std::size_t tokens) {
        return tokens <= kMaxRenderedStateBytes / max_bytes_per_token ? tokens * max_bytes_per_token
                                                                      : kMaxRenderedStateBytes;
    };
    const std::size_t state_byte_budget = bytes_for(budget);
    const auto prefix =
        prefix_text(record.state, repeat("<image>", images.size()), state_byte_budget);
    PassPlan plan;
    std::int64_t total = 0;
    // Every pass is checked against the bundle's sequence capacity while it is tokenized.
    if (record.questions.size() == 1) {
        const std::size_t suffix_budget =
            state_byte_budget > prefix.size() ? state_byte_budget - prefix.size() : 0;
        auto text = prefix + suffix_text(tokenizer, record.questions[0], suffix_budget);
        if (!images.empty())
            text = expand(text, images);
        auto ids = tokenizer.encode(text, budget);
        total = static_cast<std::int64_t>(ids.size());
        plan.passes.push_back({std::move(ids), 0});
        plan.passes[0].image_span = plan.passes[0].ids.size();
    } else {
        const auto trunk =
            tokenizer.encode(images.empty() ? prefix : expand(prefix, images), budget);
        total = static_cast<std::int64_t>(trunk.size());
        const std::size_t remaining_tokens = budget - trunk.size();
        const std::size_t suffix_budget = bytes_for(remaining_tokens);
        for (const auto& question : record.questions) {
            const auto suffix = suffix_text(tokenizer, question, suffix_budget);
            if (!images.empty() && suffix.find("<image>") != std::string::npos)
                throw std::invalid_argument("the prompt holds more <image> markers than images");
            const auto branch = tokenizer.encode(suffix, remaining_tokens);
            Pass pass{trunk, trunk.size()};
            pass.ids.insert(pass.ids.end(), branch.begin(), branch.end());
            total += static_cast<std::int64_t>(branch.size());
            plan.passes.push_back(std::move(pass));
        }
    }
    for (const auto& pass : plan.passes)
        for (const auto id : pass.ids)
            if (id < 0 || id >= runtime.vocab_size)
                throw std::invalid_argument("a token id lies outside the embedding table");
    if (total > std::numeric_limits<std::int32_t>::max())
        throw std::invalid_argument("the record is too long");
    plan.input_tokens = static_cast<std::int32_t>(total);
    if (!images.empty()) {
        const auto& first = plan.passes[0];
        for (std::size_t i = 0; i < first.image_span; ++i)
            if (first.ids[i] == runtime.image_token)
                plan.image_positions.push_back(i);
    }
    return plan;
} catch (const TokenBudgetExceeded&) {
    throw std::invalid_argument("a question's prompt exceeds the bundle's sequence capacity of " +
                                std::to_string(runtime.max_sequence_length) + " tokens");
}

namespace {
void check_request_image(const ImageResult& image) {
    if (image.channels != 3 || image.num_frames != 1 || image.height <= 0 || image.width <= 0)
        throw std::invalid_argument("d1 images are single RGB frames with positive dimensions");
    if (static_cast<std::int64_t>(image.height) >
        kMaxDecodedImageBytes / kBytesPerPixel / image.width)
        throw std::invalid_argument(
            "image pixels do not match height x width x 3 within the 512 MiB decoded-byte budget");
    const auto pixels =
        static_cast<std::size_t>(image.height) * static_cast<std::size_t>(image.width);
    if (image.pixels.size() != pixels * 3)
        throw std::invalid_argument(
            "image pixels do not match height x width x 3 within the 512 MiB decoded-byte budget");
}

PreparedImage prepare_request_image(const ImageResult& image, const ImageSettings& settings) {
    std::vector<std::uint8_t> bytes(image.pixels.size());
    for (std::size_t i = 0; i < bytes.size(); ++i) {
        const float value = image.pixels[i];
        if (!std::isfinite(value) || value < 0.0F || value > 255.0F || std::floor(value) != value)
            throw std::invalid_argument("d1 image pixels must be integers from 0 through 255");
        bytes[i] = static_cast<std::uint8_t>(value);
    }
    auto prepared = prepare_image(bytes, image.height, image.width, settings);
    // Every markup token is one <...> tag: the count from the size alone must be exact.
    if (static_cast<std::int64_t>(
            std::count(prepared.markup.begin(), prepared.markup.end(), '<')) !=
        image_token_count(image.height, image.width, settings))
        throw std::logic_error("d1 image markup disagrees with its token count");
    return prepared;
}
} // namespace

std::vector<PreparedImage> prepare_request_images(const std::vector<ImageResult>& images,
                                                  const Runtime& runtime) {
    // An image's prompt tokens follow from its size: refuse images that cannot fit before
    // converting or resizing any of them.
    std::vector<std::pair<std::int32_t, std::int32_t>> sizes;
    for (const auto& image : images) {
        check_request_image(image);
        sizes.emplace_back(image.height, image.width);
    }
    check_image_sizes(sizes, {runtime.image, runtime.max_sequence_length});
    std::vector<PreparedImage> prepared;
    prepared.reserve(images.size());
    for (const auto& image : images)
        prepared.push_back(prepare_request_image(image, runtime.image));
    return prepared;
}

std::vector<std::uint16_t> embed(const Runtime& runtime, const Pass& pass,
                                 const std::vector<std::size_t>& image_positions,
                                 const std::vector<std::uint16_t>& features) {
    const auto width = static_cast<std::size_t>(runtime.text_width);
    if (runtime.embedding.size() != static_cast<std::size_t>(runtime.vocab_size) * width ||
        features.size() != image_positions.size() * width)
        throw std::invalid_argument("embedding or image features have the wrong size");
    const auto is_finite_bf16 = [](std::uint16_t bits) noexcept {
        return (bits & 0x7F80U) != 0x7F80U;
    };
    for (const auto bits : features) {
        if (!is_finite_bf16(bits))
            throw std::runtime_error("the vision encoder returned a non-finite feature");
    }
    std::vector<std::uint16_t> hidden(pass.ids.size() * width);
    for (std::size_t i = 0; i < pass.ids.size(); ++i) {
        const auto* src = runtime.embedding.data() + static_cast<std::size_t>(pass.ids[i]) * width;
        for (std::size_t j = 0; j < width; ++j) {
            if (!is_finite_bf16(src[j]))
                throw std::runtime_error("the embedding table contains a non-finite value");
        }
        std::copy_n(src, width, hidden.data() + i * width);
    }
    for (std::size_t k = 0; k < image_positions.size(); ++k) {
        if (image_positions[k] >= pass.image_span)
            throw std::invalid_argument("an image position lies outside the shared state");
        std::copy_n(features.data() + k * width, width, hidden.data() + image_positions[k] * width);
    }
    return hidden;
}

void rotary_tables(const Runtime& runtime, std::int64_t length, std::vector<float>& cos,
                   std::vector<float>& sin) {
    const auto dim = runtime.head_dim, half = dim / 2;
    const auto& inverse = runtime.inverse_frequencies;
    if (inverse.size() != static_cast<std::size_t>(half))
        throw std::invalid_argument("rotary frequencies do not match the head size");
    cos.assign(static_cast<std::size_t>(length * dim), 0.0F);
    sin.assign(cos.size(), 0.0F);
    for (std::int64_t p = 0; p < length; ++p)
        for (std::int64_t j = 0; j < half; ++j) {
            const float angle = static_cast<float>(p) * inverse[j];
            cos[p * dim + j] = cos[p * dim + j + half] = std::cos(angle);
            sin[p * dim + j] = sin[p * dim + j + half] = std::sin(angle);
        }
}

Decision read_decision(const Runtime& runtime, const Question& question,
                       const std::vector<float>& logits) {
    if (logits.size() != static_cast<std::size_t>(runtime.vocab_size))
        throw std::invalid_argument("logits do not cover the vocabulary");
    float maximum = -std::numeric_limits<float>::infinity();
    for (const auto value : logits) {
        if (!std::isfinite(value))
            throw std::runtime_error("the decoder returned a non-finite logit");
        maximum = std::max(maximum, value);
    }
    double sum = 0.0;
    const double max_logit = static_cast<double>(maximum);
    for (const auto value : logits)
        sum += std::exp(static_cast<double>(value) - max_logit);
    const double log_sum = std::log(sum);
    Decision decision;
    std::vector<float> best_logits;
    for (const auto& group : readout_groups(*runtime.tokenizer, question)) {
        float best_logit = -std::numeric_limits<float>::infinity();
        for (const auto id : group)
            best_logit = std::max(best_logit, logits.at(static_cast<std::size_t>(id)));
        best_logits.push_back(best_logit);
        decision.scores.push_back(
            static_cast<float>((static_cast<double>(best_logit) - max_logit) - log_sum));
    }
    // Option probabilities are computed from the unrounded max-pooled logits (mathematically equal
    // to softmax of the vocabulary-relative log-probabilities, avoiding FP32 rounding collapse when
    // an unrelated token dominates the normalizer). Decision::scores stores the FP32
    // vocabulary-relative log-probabilities required by DecisionScores::logits.
    const double top = *std::max_element(best_logits.begin(), best_logits.end());
    double total = 0.0;
    for (const auto logit : best_logits) {
        decision.probabilities.push_back(std::exp(static_cast<double>(logit) - top));
        total += decision.probabilities.back();
    }
    for (auto& p : decision.probabilities)
        p /= total;
    return decision;
}

DecisionScores to_task_scores(const Question& question, const Decision& decision) {
    DecisionScores scores;
    scores.question_id = question.name;
    scores.option_ids = option_ids(question);
    scores.logits = decision.scores;
    for (const auto p : decision.probabilities)
        scores.probabilities.push_back(static_cast<float>(p));
    return scores;
}

} // namespace trtmc::d1
