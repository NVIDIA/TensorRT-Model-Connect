/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mgp_str/runtime/pipeline.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cuda_runtime_api.h>
#include <limits>
#include <nlohmann/json.hpp>
#include <set>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

namespace trtmc::mgp_str {
namespace {

using Clock = std::chrono::steady_clock;

double elapsed_ms(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double, std::milli>(to - from).count();
}

// Parse JSON rejecting raw NUL bytes and duplicate object keys at every depth.
nlohmann::json parse_strict_json(std::string_view raw, const char* label) {
    if (raw.empty())
        throw std::runtime_error(std::string("mgp_str ") + label + " is empty");
    if (std::memchr(raw.data(), '\0', raw.size()) != nullptr)
        throw std::runtime_error(std::string("mgp_str ") + label + " contains a raw NUL byte");

    std::vector<std::set<std::string>> key_stack;
    nlohmann::json::parser_callback_t callback =
        [&](int /*depth*/, nlohmann::json::parse_event_t event, nlohmann::json& parsed) -> bool {
        if (event == nlohmann::json::parse_event_t::object_start) {
            key_stack.emplace_back();
        } else if (event == nlohmann::json::parse_event_t::object_end) {
            if (!key_stack.empty())
                key_stack.pop_back();
        } else if (event == nlohmann::json::parse_event_t::key) {
            const auto key = parsed.get<std::string>();
            if (key_stack.empty() || !key_stack.back().insert(key).second)
                throw std::runtime_error(std::string("mgp_str ") + label +
                                         " contains duplicate key: " + key);
        }
        return true;
    };

    nlohmann::json root;
    try {
        root = nlohmann::json::parse(raw.begin(), raw.end(), callback);
    } catch (const nlohmann::json::exception& err) {
        throw std::runtime_error(std::string("mgp_str invalid JSON in ") + label + ": " +
                                 err.what());
    }
    if (!root.is_object())
        throw std::runtime_error(std::string("mgp_str ") + label + " must be a JSON object");
    return root;
}

const nlohmann::json& require_field(const nlohmann::json& obj, const char* key, const char* label) {
    const auto it = obj.find(key);
    if (it == obj.end() || it->is_null())
        throw std::runtime_error(std::string("mgp_str ") + label +
                                 " missing or null field: " + key);
    return *it;
}

std::int32_t require_i32_range(const nlohmann::json& obj, const char* key, std::int32_t low,
                               std::int32_t high, const char* label) {
    const auto& field = require_field(obj, key, label);
    if (field.is_boolean() || (!field.is_number_integer() && !field.is_number_unsigned()))
        throw std::runtime_error(std::string("mgp_str ") + label + " field " + key +
                                 " must be an integer");
    if (field.is_number_unsigned()) {
        const auto val = field.get<std::uint64_t>();
        if (high < 0 || val > static_cast<std::uint64_t>(high) ||
            (low > 0 && val < static_cast<std::uint64_t>(low)))
            throw std::runtime_error(std::string("mgp_str ") + label + " field " + key +
                                     " out of range");
        return static_cast<std::int32_t>(val);
    }
    const auto val = field.get<std::int64_t>();
    if (val < low || val > high)
        throw std::runtime_error(std::string("mgp_str ") + label + " field " + key +
                                 " out of range");
    return static_cast<std::int32_t>(val);
}

bool require_bool_field(const nlohmann::json& obj, const char* key, const char* label) {
    const auto& field = require_field(obj, key, label);
    if (!field.is_boolean())
        throw std::runtime_error(std::string("mgp_str ") + label + " field " + key +
                                 " must be a boolean");
    return field.get<bool>();
}

double require_finite_double(const nlohmann::json& obj, const char* key, const char* label) {
    const auto& field = require_field(obj, key, label);
    if (field.is_boolean() || !field.is_number())
        throw std::runtime_error(std::string("mgp_str ") + label + " field " + key +
                                 " must be a number");
    const double val = field.get<double>();
    if (!std::isfinite(val))
        throw std::runtime_error(std::string("mgp_str ") + label + " field " + key +
                                 " must be finite");
    return val;
}

std::array<float, 3> require_float_triple(const nlohmann::json& obj, const char* key,
                                          const char* label) {
    const auto& field = require_field(obj, key, label);
    if (!field.is_array() || field.size() != 3)
        throw std::runtime_error(std::string("mgp_str ") + label + " field " + key +
                                 " must be a 3-element array");
    std::array<float, 3> result{};
    for (std::size_t i = 0; i < 3; ++i) {
        if (field[i].is_boolean() || !field[i].is_number())
            throw std::runtime_error(std::string("mgp_str ") + label + " field " + key +
                                     " elements must be numbers");
        const double d = field[i].get<double>();
        if (!std::isfinite(d) ||
            std::abs(d) > static_cast<double>(std::numeric_limits<float>::max()))
            throw std::runtime_error(std::string("mgp_str ") + label + " field " + key +
                                     " elements must be finite float32");
        const float f = static_cast<float>(d);
        if (!std::isfinite(f))
            throw std::runtime_error(std::string("mgp_str ") + label + " field " + key +
                                     " elements must be finite float32");
        result[i] = f;
    }
    return result;
}

std::vector<std::string> require_string_array(const nlohmann::json& obj, const char* key,
                                              std::size_t expected_size, const char* label) {
    const auto& field = require_field(obj, key, label);
    if (!field.is_array() || field.size() != expected_size)
        throw std::runtime_error(std::string("mgp_str ") + label + " field " + key +
                                 " has unexpected vocabulary length");
    std::vector<std::string> out;
    out.reserve(expected_size);
    for (const auto& item : field) {
        if (!item.is_string())
            throw std::runtime_error(std::string("mgp_str ") + label + " field " + key +
                                     " must contain only strings");
        out.push_back(item.get<std::string>());
    }
    return out;
}

const float* check_output_logits(const TensorMap& outputs, const char* name,
                                 std::int32_t max_token_length, std::int32_t vocab_size) {
    const auto it = outputs.find(name);
    const std::vector<std::int64_t> expected_shape{1, max_token_length, vocab_size};
    if (it == outputs.end() || it->second.data == nullptr || it->second.dtype != DType::kFloat32 ||
        it->second.shape != expected_shape)
        throw std::runtime_error(std::string("mgp_str engine returned invalid ") + name);
    return static_cast<const float*>(it->second.data);
}

} // namespace

RuntimeConfig parse_runtime_config(std::string_view raw_json) {
    if (raw_json.size() > kMaxRuntimeJsonBytes)
        throw std::runtime_error("mgp_str runtime.json exceeds maximum section size");
    const auto json = parse_strict_json(raw_json, "runtime.json");
    const auto& prec_field = require_field(json, "precision", "runtime.json");
    if (!prec_field.is_string())
        throw std::runtime_error("mgp_str runtime.json precision must be a string");
    const auto precision = prec_field.get<std::string>();
    if (precision != "fp32" && precision != "fp16" && precision != "bf16")
        throw std::runtime_error("mgp_str runtime.json unsupported precision: " + precision);

    RuntimeConfig config;
    config.preprocess.height = require_i32_range(json, "image_height", 1, 4096, "runtime.json");
    config.preprocess.width = require_i32_range(json, "image_width", 1, 4096, "runtime.json");
    config.preprocess.resample = require_i32_range(json, "resample", 2, 3, "runtime.json");
    config.preprocess.rescale_factor =
        require_finite_double(json, "rescale_factor", "runtime.json");
    config.preprocess.do_normalize = require_bool_field(json, "do_normalize", "runtime.json");
    config.preprocess.image_mean = require_float_triple(json, "image_mean", "runtime.json");
    config.preprocess.image_std = require_float_triple(json, "image_std", "runtime.json");
    validate_preprocess_config(config.preprocess);

    config.max_token_length = require_i32_range(json, "max_token_length", 2, 512, "runtime.json");
    config.num_character_labels =
        require_i32_range(json, "num_character_labels", 2, 65536, "runtime.json");
    config.num_bpe_labels = require_i32_range(json, "num_bpe_labels", 50257, 50257, "runtime.json");
    config.num_wordpiece_labels =
        require_i32_range(json, "num_wordpiece_labels", 30522, 30522, "runtime.json");
    return config;
}

MultiGranularityDecoder parse_vocabularies(std::string_view raw_json, const RuntimeConfig& config) {
    if (raw_json.size() > kMaxVocabJsonBytes)
        throw std::runtime_error("mgp_str vocabularies.json exceeds maximum section size");
    const auto json = parse_strict_json(raw_json, "vocabularies.json");
    return MultiGranularityDecoder(
        require_string_array(json, "char", static_cast<std::size_t>(config.num_character_labels),
                             "vocabularies.json"),
        require_string_array(json, "bpe", static_cast<std::size_t>(config.num_bpe_labels),
                             "vocabularies.json"),
        require_string_array(json, "wp", static_cast<std::size_t>(config.num_wordpiece_labels),
                             "vocabularies.json"));
}

void validate_bundle_envelope(const BundleInfo& info) {
    if (info.family != "mgp_str")
        throw std::runtime_error("mgp_str plugin received bundle for family: " + info.family);
    if (info.backend != "trt")
        throw std::runtime_error("mgp_str plugin requires backend 'trt', got: " + info.backend);
    if (info.task != internal::IImagesTextToText::kTask)
        throw std::runtime_error("mgp_str bundle declares unsupported task: " + info.task);

    const std::unordered_set<std::string> allowed{
        "model.plan",
        "runtime.json",
        "vocabularies.json",
        "vocabulary_provenance.json",
        "NOTICE",
        "APACHE_LICENSE_2_0.txt",
        "trtmc.provenance.json",
    };
    std::unordered_set<std::string> seen;
    for (const auto& sec : info.sections) {
        if (sec.length == 0 || allowed.count(sec.name) == 0 || !seen.insert(sec.name).second)
            throw std::runtime_error("mgp_str bundle has unexpected or empty section: " + sec.name);
    }
}

void verify_engine_io(const ITrtModule& module, const RuntimeConfig& config) {
    const auto inputs = module.input_info();
    const auto outputs = module.output_info();
    if (inputs.size() != 1 || !module.has_input("pixel_values"))
        throw std::runtime_error("mgp_str engine must declare exactly one input: pixel_values");
    if (outputs.size() != 3 || !module.has_output("char_logits") ||
        !module.has_output("bpe_logits") || !module.has_output("wp_logits"))
        throw std::runtime_error(
            "mgp_str engine must declare exactly char_logits, bpe_logits, and wp_logits outputs");

    const auto check_binding = [&](const char* name, const std::vector<std::int64_t>& shape) {
        if (module.tensor_dtype(name) != DType::kFloat32 || module.tensor_shape(name) != shape)
            throw std::runtime_error(std::string("mgp_str engine tensor ") + name +
                                     " does not match runtime.json");
    };
    check_binding("pixel_values", {1, 3, config.preprocess.height, config.preprocess.width});
    check_binding("char_logits", {1, config.max_token_length, config.num_character_labels});
    check_binding("bpe_logits", {1, config.max_token_length, config.num_bpe_labels});
    check_binding("wp_logits", {1, config.max_token_length, config.num_wordpiece_labels});
}

const internal::ImageView& single_image(const internal::ImagesTextToTextRequest& request) {
    if (!request.tools.empty())
        throw std::invalid_argument("mgp_str does not accept tool definitions");
    if (request.messages.empty())
        throw std::invalid_argument("mgp_str requires one user message containing one image");
    const internal::ImageView* image = nullptr;
    for (const auto& message : request.messages) {
        if (message.role != internal::MessageRole::User)
            throw std::invalid_argument("mgp_str accepts only user messages");
        for (const auto& part : message.parts) {
            if (const auto* text = std::get_if<internal::TextPartView>(&part)) {
                if (!text->text.empty())
                    throw std::invalid_argument("mgp_str transcribes scene text without an "
                                                "instruction; text must be empty");
            } else if (const auto* view = std::get_if<internal::ImageView>(&part)) {
                if (image != nullptr)
                    throw std::invalid_argument("mgp_str accepts exactly one image per request");
                image = view;
            } else {
                throw std::invalid_argument("mgp_str accepts only an image and an empty text part");
            }
        }
    }
    if (image == nullptr)
        throw std::invalid_argument("mgp_str requires one image");
    return *image;
}

void validate_run_config(internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError("mgp_str takes no runtime generation parameters");
}

MgpstrPipeline::MgpstrPipeline(RuntimeConfig config, std::unique_ptr<ITrtModule> engine,
                               MultiGranularityDecoder decoder)
    : config_(std::move(config)), engine_(std::move(engine)), decoder_(std::move(decoder)) {
    if (!engine_ || !engine_->ok())
        throw std::runtime_error("mgp_str pipeline requires a valid TensorRT module");
}

const char* MgpstrPipeline::task() const noexcept {
    return internal::IImagesTextToText::kTask.data();
}

std::vector<internal::TaskInstance> MgpstrPipeline::task_bindings() {
    return {internal::bind<internal::IImagesTextToText>(*this)};
}

internal::TextResult MgpstrPipeline::run(const internal::ImagesTextToTextRequest& request,
                                         internal::ConfigView config) {
    const auto started = Clock::now();
    validate_run_config(config);
    const auto& image = single_image(request);
    auto pixels = preprocess(image, config_.preprocess);
    const auto preprocessed = Clock::now();

    std::lock_guard<std::mutex> lock(mutex_);
    const auto infer_start = Clock::now();
    TensorMap inputs;
    inputs["pixel_values"] = Tensor{pixels.data(),
                                    {1, 3, config_.preprocess.height, config_.preprocess.width},
                                    DType::kFloat32};
    TensorMap outputs;
    try {
        outputs = engine_->forward(inputs);
    } catch (...) {
        if (engine_->stream() != nullptr)
            (void)cudaStreamSynchronize(engine_->stream());
        throw;
    }
    if (engine_->stream() != nullptr) {
        const auto sync_status = cudaStreamSynchronize(engine_->stream());
        if (sync_status != cudaSuccess)
            throw std::runtime_error(std::string("mgp_str CUDA stream sync failed: ") +
                                     cudaGetErrorString(sync_status));
    }
    const auto infer_done = Clock::now();

    const float* char_logits = check_output_logits(outputs, "char_logits", config_.max_token_length,
                                                   config_.num_character_labels);
    const float* bpe_logits = check_output_logits(outputs, "bpe_logits", config_.max_token_length,
                                                  config_.num_bpe_labels);
    const float* wp_logits = check_output_logits(outputs, "wp_logits", config_.max_token_length,
                                                 config_.num_wordpiece_labels);
    auto decoded =
        decoder_.decode_logits(char_logits, bpe_logits, wp_logits, config_.max_token_length);
    const auto finished = Clock::now();

    internal::TextResult result(std::move(decoded.generated_text), {},
                                elapsed_ms(infer_start, infer_done),
                                elapsed_ms(infer_done, finished));
    result.setup_ms = elapsed_ms(started, preprocessed);
    return result;
}

} // namespace trtmc::mgp_str
