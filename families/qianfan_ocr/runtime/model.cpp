/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/qianfan_ocr/runtime/model.h"

#include "families/qianfan_ocr/runtime/prompt.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>

namespace trtmc::qianfan_ocr {
namespace {

using internal::ConfigField;
using internal::ConfigKind;

const ConfigField kFields[] = {
    {"max_new_tokens", ConfigKind::I64, std::nullopt,
     "Cap on generated tokens (at least 1); unset generates until an end-of-sequence token or "
     "the bundle's max_sequence_length"},
    {"temperature", ConfigKind::F64, 1.0,
     "Greedy decoding only: any non-negative value with top_k 1, otherwise 0"},
    {"top_k", ConfigKind::I64, std::int64_t{1},
     "Greedy decoding only: 1, or any value with temperature 0"},
    {"top_p", ConfigKind::F64, 1.0, "In (0, 1]; no effect on greedy decoding"},
};

std::vector<char> require_section(const BundleReader& reader, const char* name) {
    const auto* section = reader.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("qianfan_ocr bundle section is missing or empty: ") +
                                 name);
    return reader.read_section(name);
}

std::unique_ptr<ITrtModule> load_engine(const BundleReader& reader, IBackend& backend,
                                        const char* section, cudaStream_t stream) {
    const auto plan = require_section(reader, section);
    ModuleCreateOptions options{};
    options.stream = stream;
    auto module = backend.create_module(plan.data(), plan.size(), options);
    if (!module || !module->ok())
        throw std::runtime_error(std::string("qianfan_ocr failed to load engine ") + section);
    return module;
}

double milliseconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

int positive(const nlohmann::json& json, const char* key) {
    const auto& field = json.at(key);
    if (!field.is_number_unsigned() || field.get<std::uint64_t>() == 0 ||
        field.get<std::uint64_t>() > static_cast<std::uint64_t>(std::numeric_limits<int>::max()))
        throw std::runtime_error(std::string("qianfan_ocr runtime.json has an invalid ") + key);
    return field.get<int>();
}

std::vector<float> copy_output(const TensorMap& outputs, const char* name, std::size_t count) {
    const auto it = outputs.find(name);
    if (it == outputs.end() || it->second.dtype != DType::kFloat32 || it->second.numel() != count)
        throw std::runtime_error(std::string("qianfan_ocr engine output contract mismatch: ") +
                                 name);
    const auto* data = static_cast<const float*>(it->second.data);
    return std::vector<float>(data, data + count);
}

std::string layer_name(const char* prefix, int layer) {
    return prefix + std::to_string(layer);
}

void require_tensor(const ITrtModule& engine, const std::string& name, DType dtype,
                    const std::vector<std::int64_t>& shape, bool input) {
    const bool exists = input ? engine.has_input(name) : engine.has_output(name);
    if (!exists || engine.tensor_dtype(name) != dtype || engine.tensor_shape(name) != shape)
        throw std::runtime_error("qianfan_ocr engine has an incompatible tensor: " + name);
}

void require_dynamic_input(const ITrtModule& engine, const std::string& name, DType dtype,
                           std::vector<std::int64_t> expected) {
    if (!engine.has_input(name) || !engine.input_is_dynamic(name))
        throw std::runtime_error("qianfan_ocr engine requires a dynamic input: " + name);
    if (engine.input_profile_shape(name, 0, ProfileShapeSelector::kMax) != expected)
        throw std::runtime_error("qianfan_ocr engine has an incompatible profile maximum: " + name);
    const auto opt = engine.input_profile_shape(name, 0, ProfileShapeSelector::kOpt);
    if (opt.size() != expected.size() || opt[0] < 1 || opt[0] > expected[0] ||
        !std::equal(opt.begin() + 1, opt.end(), expected.begin() + 1))
        throw std::runtime_error("qianfan_ocr engine has an incompatible profile optimum: " + name);
    // The backend exposes the initialized optimization-profile shape as the input shape.
    require_tensor(engine, name, dtype, opt, true);
    expected[0] = 1;
    if (engine.input_profile_shape(name, 0, ProfileShapeSelector::kMin) != expected)
        throw std::runtime_error("qianfan_ocr engine has an incompatible profile minimum: " + name);
}

void validate_decoder(const ITrtModule& engine, const RuntimeConfig& config, bool decode) {
    // Backend output buffers are initialized with the maximum profile shape.
    const auto output_rows = decode ? 1 : config.max_sequence_length;
    const auto half = config.head_dim / 2;
    const std::array<std::pair<const char*, int>, 3> inputs{{
        {"inputs_embeds", config.hidden_size},
        {"rotary_cos", half},
        {"rotary_sin", half},
    }};
    for (const auto& [name, width] : inputs) {
        if (decode)
            require_tensor(engine, name, DType::kFloat32, {1, width}, true);
        else
            require_dynamic_input(engine, name, DType::kFloat32,
                                  {config.max_sequence_length, width});
    }
    require_tensor(engine, "logits", DType::kFloat32, {1, config.vocab_size}, false);
    for (int layer = 0; layer < config.num_layers; ++layer) {
        for (const char* kind : {"key_", "value_"}) {
            const auto suffix = layer_name(kind, layer);
            const auto kv = config.num_key_value_heads;
            const auto dim = config.head_dim;
            require_tensor(engine, "present_" + suffix, config.cache_dtype, {output_rows, kv, dim},
                           false);
            if (decode)
                require_dynamic_input(engine, "past_" + suffix, config.cache_dtype,
                                      {config.max_sequence_length - 1, kv, dim});
        }
    }
}

} // namespace

void check_greedy_controls(double temperature, std::int64_t top_k, double top_p) {
    if (!std::isfinite(temperature) || temperature < 0.0)
        throw internal::ConfigError("qianfan_ocr temperature must be a finite value >= 0");
    if (top_k < 0)
        throw internal::ConfigError("qianfan_ocr top_k must be >= 0");
    if (!(top_p > 0.0 && top_p <= 1.0))
        throw internal::ConfigError("qianfan_ocr top_p must be in (0, 1]");
    if (temperature != 0.0 && top_k != 1)
        throw internal::ConfigError("qianfan_ocr decodes greedily: sampling is not supported (use "
                                    "top_k 1 or temperature 0)");
}

RuntimeConfig parse_runtime_config(const std::vector<char>& data) {
    std::vector<std::unordered_set<std::string>> keys;
    const auto unique = [&](int, nlohmann::json::parse_event_t event, nlohmann::json& node) {
        if (event == nlohmann::json::parse_event_t::object_start)
            keys.emplace_back();
        else if (event == nlohmann::json::parse_event_t::object_end)
            keys.pop_back();
        else if (event == nlohmann::json::parse_event_t::key &&
                 !keys.back().insert(node.get<std::string>()).second)
            throw std::runtime_error("qianfan_ocr runtime.json has a duplicate key");
        return true;
    };
    const auto json = nlohmann::json::parse(data.begin(), data.end(), unique);
    if (positive(json, "format") != 1)
        throw std::runtime_error("Unsupported qianfan_ocr runtime.json format");
    RuntimeConfig config;
    const auto precision = json.at("precision").get<std::string>();
    if (precision == "bf16")
        config.cache_dtype = DType::kBFloat16;
    else if (precision != "fp32")
        throw std::runtime_error("Unsupported qianfan_ocr precision");

    const auto& text = json.at("text");
    config.max_sequence_length = positive(json, "max_sequence_length");
    config.hidden_size = positive(text, "hidden_size");
    config.num_layers = positive(text, "num_layers");
    config.num_key_value_heads = positive(text, "num_key_value_heads");
    config.head_dim = positive(text, "head_dim");
    config.vocab_size = positive(text, "vocab_size");
    if (!text.at("rope_theta").is_number())
        throw std::runtime_error("qianfan_ocr runtime.json rope_theta must be numeric");
    config.rope_theta = text.at("rope_theta").get<float>();
    if (config.max_sequence_length < 2 || config.max_sequence_length > 32768 ||
        config.hidden_size > 16384 || config.num_layers > 128 || config.num_key_value_heads > 128 ||
        config.head_dim > 512 || config.head_dim % 2 != 0 || config.vocab_size > 1'000'000 ||
        !std::isfinite(config.rope_theta) || config.rope_theta < std::numeric_limits<float>::min())
        throw std::runtime_error("qianfan_ocr runtime.json text contract is invalid");
    const auto half = config.head_dim / 2;
    for (int j = 0; j < half; ++j) {
        const auto exponent = static_cast<float>(j) / static_cast<float>(half);
        const auto frequency = 1.0F / std::pow(config.rope_theta, exponent);
        if (!std::isfinite(static_cast<float>(config.max_sequence_length - 1) * frequency))
            throw std::runtime_error(
                "qianfan_ocr runtime.json rope_theta overflows position angles");
    }
    const auto row_bytes = static_cast<std::size_t>(config.num_key_value_heads) * config.head_dim *
                           dtype_size(config.cache_dtype);
    if (row_bytes % 256 != 0)
        throw std::runtime_error("qianfan_ocr decode requires a 256-byte aligned KV row");

    const auto& image = json.at("image");
    auto& ic = config.image;
    ic.image_size = positive(image, "image_size");
    ic.patch_size = positive(image, "patch_size");
    ic.tokens_per_tile = positive(image, "tokens_per_tile");
    ic.min_tiles = positive(image, "min_tiles");
    ic.max_tiles = positive(image, "max_tiles");
    if (ic.image_size > 1024 || ic.patch_size > ic.image_size / 2 ||
        ic.image_size % (2 * ic.patch_size) != 0 || ic.min_tiles > ic.max_tiles ||
        ic.max_tiles > 12)
        throw std::runtime_error("qianfan_ocr runtime.json image geometry is invalid");
    const int side = ic.image_size / ic.patch_size / 2;
    if (ic.tokens_per_tile != side * side)
        throw std::runtime_error("qianfan_ocr runtime.json image token count is invalid");
    const auto min_tiles = ic.min_tiles + (ic.min_tiles > 1);
    if (config.max_sequence_length < min_tiles * ic.tokens_per_tile + 2)
        throw std::runtime_error("qianfan_ocr runtime.json context cannot fit the smallest image");

    const auto channels = [&](const char* key, std::array<float, 3>& output, bool positive_only) {
        const auto& values = image.at(key);
        if (!values.is_array() || values.size() != output.size())
            throw std::runtime_error("qianfan_ocr runtime.json image normalization is invalid");
        for (std::size_t i = 0; i < output.size(); ++i) {
            if (!values[i].is_number())
                throw std::runtime_error(
                    "qianfan_ocr runtime.json image normalization requires numbers");
            output[i] = values[i].get<float>();
            if (!std::isfinite(output[i]) ||
                std::abs(output[i]) >= std::numeric_limits<float>::max() / 255 ||
                (positive_only && output[i] < std::numeric_limits<float>::min()))
                throw std::runtime_error("qianfan_ocr runtime.json image normalization is invalid");
        }
    };
    channels("mean", ic.mean, false);
    channels("std", ic.std, true);
    for (std::size_t i = 0; i < ic.std.size(); ++i) {
        const float shift = 255.0F * ic.mean[i];
        const float scale = 255.0F * ic.std[i];
        if (!std::isfinite(-shift / scale) || !std::isfinite((255.0F - shift) / scale))
            throw std::runtime_error("qianfan_ocr runtime.json image normalization would overflow");
    }

    const auto token_id = [&](const nlohmann::json& value) {
        if (!value.is_number_unsigned() ||
            value.get<std::uint64_t>() >= static_cast<std::uint64_t>(config.vocab_size))
            throw std::runtime_error("qianfan_ocr runtime.json has an invalid token id");
        return value.get<std::int32_t>();
    };
    config.image_token_id = token_id(json.at("image_token_id"));
    const auto& eos = json.at("eos_token_ids");
    if (!eos.is_array() || eos.empty())
        throw std::runtime_error("qianfan_ocr runtime.json lacks stop tokens");
    for (const auto& value : eos) {
        if (!config.eos_token_ids.insert(token_id(value)).second)
            throw std::runtime_error("qianfan_ocr runtime.json has a duplicate stop token");
    }
    if (config.eos_token_ids.count(config.image_token_id))
        throw std::runtime_error("qianfan_ocr runtime.json uses the image token as a stop token");
    return config;
}

QianfanOcrModel::QianfanOcrModel(const BundleReader& reader, IBackend& backend) {
    if (reader.info().task != internal::IImagesTextToText::kTask)
        throw std::runtime_error("qianfan_ocr bundle declares an unsupported task: " +
                                 reader.info().task);
    config_ = parse_runtime_config(require_section(reader, "runtime.json"));
    const auto tokenizer_json = require_section(reader, "tokenizer.json");
    tokenizer_ =
        std::make_unique<Tokenizer>(std::string_view(tokenizer_json.data(), tokenizer_json.size()));
    if (tokenizer_->added_token_id("<IMG_CONTEXT>") != config_.image_token_id ||
        tokenizer_->vocab_size() > config_.vocab_size)
        throw std::runtime_error("qianfan_ocr tokenizer.json disagrees with runtime.json");
    for (const auto id : config_.eos_token_ids) {
        if (id >= tokenizer_->vocab_size())
            throw std::runtime_error("qianfan_ocr stop token is outside the tokenizer vocabulary");
    }
    embedding_ = require_section(reader, "token_embedding.bf16");
    if (embedding_.size() != static_cast<std::size_t>(config_.vocab_size) * config_.hidden_size * 2)
        throw std::runtime_error("qianfan_ocr token embedding has the wrong size");

    cudaStream_t stream = nullptr;
    if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess)
        throw std::runtime_error("qianfan_ocr failed to create its CUDA stream");
    stream_.reset(stream); // released by its owner if the rest of the constructor throws
    vision_ = load_engine(reader, backend, "vision.plan", stream_.get());
    prefill_ = load_engine(reader, backend, "prefill.plan", stream_.get());
    decode_ = load_engine(reader, backend, "decode.plan", stream_.get());
    const auto patch = config_.image.patch_size;
    const auto side = config_.image.image_size / patch;
    require_tensor(*vision_, "pixel_patches", DType::kFloat32, {side * side, 3 * patch * patch},
                   true);
    require_tensor(*vision_, "image_embeds", DType::kFloat32,
                   {config_.image.tokens_per_tile, config_.hidden_size}, false);
    validate_decoder(*prefill_, config_, false);
    validate_decoder(*decode_, config_, true);

    const std::vector<std::int64_t> shape{config_.max_sequence_length, config_.num_key_value_heads,
                                          config_.head_dim};
    cache_row_bytes_ = static_cast<std::size_t>(config_.num_key_value_heads) * config_.head_dim *
                       dtype_size(config_.cache_dtype);
    for (int layer = 0; layer < config_.num_layers; ++layer) {
        key_cache_.emplace_back(shape, config_.cache_dtype, stream_.get());
        value_cache_.emplace_back(shape, config_.cache_dtype, stream_.get());
        if (!key_cache_.back().ok() || !value_cache_.back().ok())
            throw std::runtime_error("qianfan_ocr could not allocate its key/value cache");
        // The prefill writes the prompt's rows at the start of each cache.
        prefill_->bind_external(layer_name("present_key_", layer), key_cache_.back().data());
        prefill_->bind_external(layer_name("present_value_", layer), value_cache_.back().data());
    }
}

QianfanOcrModel::~QianfanOcrModel() {
    decode_.reset();
    prefill_.reset();
    vision_.reset();
    key_cache_.clear();
    value_cache_.clear();
    // stream_ is released after the engines and caches, by its owner.
}

std::vector<internal::TaskInstance> QianfanOcrModel::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this, Span<const ConfigField>(kFields))};
}

void QianfanOcrModel::embed_row(std::int32_t token, float* out) const {
    if (token < 0 || token >= config_.vocab_size)
        throw std::out_of_range("qianfan_ocr token id outside the embedding table");
    const auto* row = reinterpret_cast<const unsigned char*>(embedding_.data()) +
                      static_cast<std::size_t>(token) * config_.hidden_size * 2;
    for (int i = 0; i < config_.hidden_size; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(row[2 * i]) |
                                   (static_cast<std::uint32_t>(row[2 * i + 1]) << 8);
        const std::uint32_t wide = bits << 16;
        std::memcpy(out + i, &wide, sizeof(float));
    }
}

std::vector<float> QianfanOcrModel::encode_image(const float* pixels) {
    const auto patch = static_cast<std::int64_t>(config_.image.patch_size);
    const auto grid = config_.image.image_size / patch;
    TensorMap inputs;
    inputs["pixel_patches"] = {
        const_cast<float*>(pixels), {grid * grid, 3 * patch * patch}, DType::kFloat32};
    return copy_output(vision_->forward(inputs), "image_embeds",
                       static_cast<std::size_t>(config_.image.tokens_per_tile) *
                           config_.hidden_size);
}

std::vector<float> QianfanOcrModel::prefill(const std::vector<float>& embeds,
                                            const std::vector<float>& cos,
                                            const std::vector<float>& sin, std::size_t rows) {
    const auto r = static_cast<std::int64_t>(rows);
    const auto half = static_cast<std::int64_t>(config_.head_dim / 2);
    TensorMap inputs;
    inputs["inputs_embeds"] = {
        const_cast<float*>(embeds.data()), {r, config_.hidden_size}, DType::kFloat32};
    inputs["rotary_cos"] = {const_cast<float*>(cos.data()), {r, half}, DType::kFloat32};
    inputs["rotary_sin"] = {const_cast<float*>(sin.data()), {r, half}, DType::kFloat32};
    return copy_output(prefill_->forward(inputs), "logits",
                       static_cast<std::size_t>(config_.vocab_size));
}

std::vector<float> QianfanOcrModel::decode_step(std::int32_t token, std::size_t position) {
    std::vector<float> embed(config_.hidden_size);
    embed_row(token, embed.data());
    std::vector<float> cos, sin;
    text_rotary(position, 1, config_.head_dim, config_.rope_theta, cos, sin);
    const std::vector<std::int64_t> past{static_cast<std::int64_t>(position),
                                         config_.num_key_value_heads, config_.head_dim};
    for (int layer = 0; layer < config_.num_layers; ++layer) {
        auto* key = static_cast<char*>(key_cache_[layer].data());
        auto* value = static_cast<char*>(value_cache_[layer].data());
        decode_->bind_external(layer_name("past_key_", layer), key, past);
        decode_->bind_external(layer_name("past_value_", layer), value, past);
        decode_->bind_external(layer_name("present_key_", layer),
                               key + position * cache_row_bytes_);
        decode_->bind_external(layer_name("present_value_", layer),
                               value + position * cache_row_bytes_);
    }
    const auto half = static_cast<std::int64_t>(config_.head_dim / 2);
    TensorMap inputs;
    inputs["inputs_embeds"] = {embed.data(), {1, config_.hidden_size}, DType::kFloat32};
    inputs["rotary_cos"] = {cos.data(), {1, half}, DType::kFloat32};
    inputs["rotary_sin"] = {sin.data(), {1, half}, DType::kFloat32};
    return copy_output(decode_->forward(inputs), "logits",
                       static_cast<std::size_t>(config_.vocab_size));
}

TextResult QianfanOcrModel::run(const internal::ImagesTextToTextRequest& request,
                                internal::ConfigView supplied) {
    std::lock_guard<std::mutex> lock(mutex_);
    internal::validate_config(Span<const ConfigField>(kFields), supplied);
    const auto requested = internal::config_get<std::int64_t>(
        supplied, Span<const ConfigField>(kFields), "max_new_tokens");
    if (requested && *requested < 1)
        throw internal::ConfigError("qianfan_ocr max_new_tokens must be at least 1");
    const Span<const ConfigField> fields(kFields);
    check_greedy_controls(*internal::config_get<double>(supplied, fields, "temperature"),
                          *internal::config_get<std::int64_t>(supplied, fields, "top_k"),
                          *internal::config_get<double>(supplied, fields, "top_p"));

    const auto start = std::chrono::steady_clock::now();
    const auto capacity = static_cast<std::size_t>(config_.max_sequence_length);
    const auto prompt = render_prompt(request, config_.image, capacity);
    const auto ids = tokenizer_->encode(prompt.text, capacity);
    const std::size_t rows = ids.size();
    const auto hidden = static_cast<std::size_t>(config_.hidden_size);
    const auto tile_values =
        static_cast<std::size_t>(config_.image.image_size) * config_.image.image_size * 3;
    const auto tokens_per_tile = static_cast<std::size_t>(config_.image.tokens_per_tile);
    std::vector<float> embeds(rows * hidden);
    std::size_t row = 0;
    for (const auto& image : prompt.images) {
        while (row < rows && ids[row] != config_.image_token_id) {
            embed_row(ids[row], embeds.data() + row * hidden);
            ++row;
        }
        const auto tiles = static_cast<std::size_t>(image.grid.tiles());
        const auto count = tiles * tokens_per_tile;
        if (count > rows - row ||
            !std::all_of(ids.begin() + row, ids.begin() + row + count,
                         [&](auto id) { return id == config_.image_token_id; }))
            throw std::invalid_argument(
                "qianfan_ocr prompt does not contain the expected image tokens");
        const auto pixels = preprocess_image(image.image, config_.image, image.grid);
        for (std::size_t tile = 0; tile < tiles; ++tile) {
            const auto features = encode_image(pixels.data() + tile * tile_values);
            std::copy(features.begin(), features.end(), embeds.data() + row * hidden);
            row += tokens_per_tile;
        }
    }
    for (; row < rows; ++row) {
        if (ids[row] == config_.image_token_id)
            throw std::invalid_argument("qianfan_ocr prompt contains an extra image token");
        embed_row(ids[row], embeds.data() + row * hidden);
    }
    std::vector<float> cos, sin;
    text_rotary(0, rows, config_.head_dim, config_.rope_theta, cos, sin);
    const double setup_ms = milliseconds_since(start);

    auto stage = std::chrono::steady_clock::now();
    auto logits = prefill(embeds, cos, sin, rows);
    const double prefill_ms = milliseconds_since(stage);

    // The prompt fills `rows` cache rows; each later token needs one more row.
    std::size_t limit = capacity - rows + 1;
    if (requested)
        limit = std::min<std::size_t>(limit, static_cast<std::size_t>(*requested));
    stage = std::chrono::steady_clock::now();
    const auto tokenizer_size = static_cast<std::size_t>(tokenizer_->vocab_size());
    std::vector<std::int32_t> generated{greedy_token(logits, tokenizer_size)};
    std::size_t position = rows;
    while (config_.eos_token_ids.count(generated.back()) == 0 && generated.size() < limit) {
        logits = decode_step(generated.back(), position);
        ++position;
        generated.push_back(greedy_token(logits, tokenizer_size));
    }
    const double decode_ms = milliseconds_since(stage);

    auto text = tokenizer_->decode(generated);
    TextResult result(std::move(text), std::move(generated), prefill_ms, decode_ms);
    result.setup_ms = setup_ms;
    return result;
}

} // namespace trtmc::qianfan_ocr
