/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/aria/runtime/engine_io.h"
#include "families/aria/runtime/image_preprocess.h"
#include "families/aria/runtime/prompt.h"
#include "families/aria/runtime/sampler.h"
#include "families/aria/runtime/state.h"
#include "families/aria/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc::aria {
namespace {

using Json = nlohmann::json;
using Clock = std::chrono::steady_clock;

constexpr const char* kTask = "images_text_to_text";
constexpr std::string_view kStopTurn = "<|im_end|>";

std::vector<char> require_section(const BundleReader& bundle, std::string_view name) {
    const auto* sec = bundle.find_section(name);
    if (sec == nullptr || sec->length == 0)
        throw std::runtime_error("Aria bundle section is missing or empty: " + std::string(name));
    return bundle.read_section(name);
}

std::string text_section(const BundleReader& bundle, std::string_view name) {
    const auto bytes = require_section(bundle, name);
    return {bytes.begin(), bytes.end()};
}

double elapsed_ms(Clock::time_point begin, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - begin).count();
}

int32_t require_uint(const Json& obj, const char* key, uint64_t low, uint64_t high) {
    if (!obj.contains(key) || !obj.at(key).is_number_unsigned())
        throw std::runtime_error(std::string("Aria runtime.json invalid unsigned integer: ") + key);
    const uint64_t val = obj.at(key).get<uint64_t>();
    if (val < low || val > high || val > static_cast<uint64_t>(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error(std::string("Aria runtime.json out-of-range integer: ") + key);
    return static_cast<int32_t>(val);
}

std::array<float, 3> require_triplet(const Json& obj, const char* key, bool positive) {
    if (!obj.contains(key) || !obj.at(key).is_array() || obj.at(key).size() != 3)
        throw std::runtime_error(std::string("Aria runtime.json invalid 3-float array: ") + key);
    std::array<float, 3> out{};
    for (std::size_t i = 0; i < 3; ++i) {
        const auto& item = obj.at(key).at(i);
        if (!item.is_number())
            throw std::runtime_error(std::string("Aria runtime.json non-numeric element in ") +
                                     key);
        const double v = item.get<double>();
        if (!std::isfinite(v) || (positive && v <= 0.0))
            throw std::runtime_error(std::string("Aria runtime.json invalid float value in ") +
                                     key);
        const auto f = static_cast<float>(v);
        if (!std::isfinite(f) || (positive && (f <= 0.0F || !std::isfinite(1.0F / f))))
            throw std::runtime_error(std::string("Aria runtime.json float32 overflow in ") + key);
        out[i] = f;
    }
    return out;
}

struct RuntimeConfig {
    DType work{DType::kBFloat16};
    int32_t capacity{0};
    int32_t hidden_size{0};
    int32_t vocab_size{0};
    int32_t num_layers{0};
    int32_t kv_width{0};
    int32_t image_token_id{9};
    int32_t fim_prefix_id{39};
    int32_t fim_suffix_id{41};
    std::vector<int32_t> eos_token_ids;
    ImageProcessorConfig processor;
};

RuntimeConfig parse_runtime(const BundleReader& bundle) {
    const auto json = Json::parse(text_section(bundle, "runtime.json"));
    if (!json.is_object())
        throw std::runtime_error("Aria runtime.json must be a JSON object");
    if (require_uint(json, "schema_version", 1, 1) != 1)
        throw std::runtime_error("Aria runtime.json unsupported schema_version");

    RuntimeConfig cfg;
    if (!json.contains("precision") || !json.at("precision").is_string())
        throw std::runtime_error("Aria runtime.json missing precision");
    const std::string precision = json.at("precision").get<std::string>();
    if (precision != "bf16" && precision != "fp32")
        throw std::runtime_error("Aria runtime.json invalid precision: " + precision);
    cfg.work = precision == "bf16" ? DType::kBFloat16 : DType::kFloat32;
    cfg.processor.bf16_coords = (precision == "bf16");

    cfg.capacity = require_uint(json, "capacity", 16, 131072);
    cfg.hidden_size = require_uint(json, "hidden_size", 2, 32768);
    cfg.vocab_size = require_uint(json, "vocab_size", 1, 512000);
    cfg.num_layers = require_uint(json, "num_hidden_layers", 1, 256);
    cfg.kv_width = require_uint(json, "kv_width", 2, 32768);

    if (!json.contains("eos_token_ids") || !json.at("eos_token_ids").is_array() ||
        json.at("eos_token_ids").empty())
        throw std::runtime_error("Aria runtime.json requires non-empty eos_token_ids");
    for (const auto& elem : json.at("eos_token_ids")) {
        if (!elem.is_number_unsigned())
            throw std::runtime_error("Aria runtime.json eos_token_ids must be unsigned integers");
        const uint64_t id = elem.get<uint64_t>();
        if (id >= static_cast<uint64_t>(cfg.vocab_size))
            throw std::runtime_error("Aria runtime.json eos_token_id out of vocab range");
        cfg.eos_token_ids.push_back(static_cast<int32_t>(id));
    }

    if (!json.contains("token_ids") || !json.at("token_ids").is_object())
        throw std::runtime_error("Aria runtime.json missing token_ids");
    const auto& tids = json.at("token_ids");
    cfg.image_token_id =
        require_uint(tids, "image_token_id", 0, static_cast<uint64_t>(cfg.vocab_size - 1));
    cfg.fim_prefix_id =
        require_uint(tids, "fim_prefix_id", 0, static_cast<uint64_t>(cfg.vocab_size - 1));
    cfg.fim_suffix_id =
        require_uint(tids, "fim_suffix_id", 0, static_cast<uint64_t>(cfg.vocab_size - 1));

    if (!json.contains("vision") || !json.at("vision").is_object())
        throw std::runtime_error("Aria runtime.json missing vision");
    const auto& vis = json.at("vision");
    cfg.processor.patch_size = require_uint(vis, "patch_size", 1, 128);
    cfg.processor.patches_per_side = require_uint(vis, "patches_per_side", 1, 512);
    cfg.processor.max_image_size = require_uint(vis, "max_image_size", 1, 4096);
    cfg.processor.min_image_size =
        require_uint(vis, "min_image_size", 1, static_cast<uint64_t>(cfg.processor.max_image_size));
    cfg.processor.patch_grid_side = require_uint(vis, "patch_grid_side", 1, 512);
    cfg.processor.tokens_per_image = require_uint(vis, "tokens_per_image", 1, 4096);
    const int32_t num_patches = require_uint(vis, "num_patches", 1, 262144);
    if (cfg.processor.patch_grid_side * cfg.processor.patch_size != cfg.processor.max_image_size ||
        cfg.processor.patch_grid_side * cfg.processor.patch_grid_side != num_patches)
        throw std::runtime_error("Aria runtime.json vision patch geometry is inconsistent");
    cfg.processor.mean = require_triplet(vis, "image_mean", false);
    cfg.processor.stddev = require_triplet(vis, "image_std", true);
    for (std::size_t c = 0; c < 3; ++c) {
        const float inv = 1.0F / cfg.processor.stddev[c];
        const float lo = (0.0F - cfg.processor.mean[c]) * inv;
        const float hi = (1.0F - cfg.processor.mean[c]) * inv;
        if (!std::isfinite(lo) || !std::isfinite(hi) ||
            (cfg.work == DType::kBFloat16 &&
             (!std::isfinite(round_to_bf16(lo)) || !std::isfinite(round_to_bf16(hi)))))
            throw std::runtime_error(
                "Aria runtime.json image normalization overflows engine dtype");
    }
    return cfg;
}

class Model final : public internal::IModel, public internal::IImagesTextToText {
  public:
    explicit Model(const FamilyContext& context)
        : config_(parse_runtime(context.reader)), task_(context.reader.info().task) {
        if (task_ != kTask)
            throw std::runtime_error("Aria bundle task must be images_text_to_text");

        const auto vision_plan = require_section(context.reader, "vision.plan");
        vision_ = context.backend.create_module(vision_plan.data(), vision_plan.size(), {});
        if (!vision_ || !vision_->ok())
            throw std::runtime_error("Aria vision engine failed to load");
        vision_->set_timing_label("aria vision");

        const int64_t img_size = config_.processor.max_image_size;
        const int64_t num_patches = static_cast<int64_t>(config_.processor.patch_grid_side) *
                                    config_.processor.patch_grid_side;
        require_engine_io(
            *vision_,
            {
                {"pixel_values", true, DType::kFloat32, {1, 3, img_size, img_size}},
                {"position_ids", true, DType::kInt32, {num_patches}},
                {"patch_attention_mask", true, DType::kFloat32, {1, 1, 1, num_patches}},
                {"image_features",
                 false,
                 DType::kFloat32,
                 {config_.processor.tokens_per_image, config_.hidden_size}},
            },
            "vision");

        const auto decoder_plan = require_section(context.reader, "decoder.plan");
        decoder_ = context.backend.create_module(decoder_plan.data(), decoder_plan.size(), {});
        if (!decoder_ || !decoder_->ok())
            throw std::runtime_error("Aria decoder engine failed to load");
        decoder_->set_timing_label("aria decoder");

        std::vector<ExpectedTensor> decoder_expected{
            {"token_id", true, DType::kInt32, {1}},
            {"position_id", true, DType::kInt32, {1}},
            {"attention_mask",
             true,
             DType::kFloat32,
             {1, static_cast<int64_t>(config_.capacity) + 1}},
            {"visual_embedding", true, DType::kFloat32, {1, config_.hidden_size}},
            {"use_visual_embedding", true, DType::kInt32, {1, 1}},
            {"logits", false, DType::kFloat32, {1, config_.vocab_size}},
        };
        for (int32_t i = 0; i < config_.num_layers; ++i) {
            const std::string idx = std::to_string(i);
            decoder_expected.push_back(
                {"cache_k_" + idx, true, config_.work, {config_.capacity, config_.kv_width}});
            decoder_expected.push_back(
                {"cache_v_" + idx, true, config_.work, {config_.capacity, config_.kv_width}});
            decoder_expected.push_back(
                {"present_k_" + idx, false, config_.work, {1, config_.kv_width}});
            decoder_expected.push_back(
                {"present_v_" + idx, false, config_.work, {1, config_.kv_width}});
        }
        require_engine_io(*decoder_, decoder_expected, "decoder");

        StateGeometry geom;
        geom.capacity = config_.capacity;
        geom.num_layers = config_.num_layers;
        geom.kv_width = config_.kv_width;
        geom.cache_dtype = config_.work;
        state_ = std::make_unique<DecoderState>(geom, decoder_->stream());
        state_->bind(*decoder_);

        const auto tok_bytes = require_section(context.reader, "tokenizer.json");
        tokenizer_ = CreateTokenizer(tok_bytes.data(), tok_bytes.size());
        if (!tokenizer_)
            throw std::runtime_error("Aria tokenizer construction failed");
        sample_vocab_size_ =
            std::min(static_cast<std::size_t>(config_.vocab_size), tokenizer_->total_vocab_size());
        if (sample_vocab_size_ == 0)
            throw std::runtime_error("Aria tokenizer vocabulary is empty");
        for (const int32_t eos_id : config_.eos_token_ids) {
            if (eos_id < 0 || static_cast<std::size_t>(eos_id) >= sample_vocab_size_)
                throw std::runtime_error(
                    "Aria runtime.json eos_token_id is outside decodable vocab");
        }
        if (tokenizer_->id_for_token("<|img|>") != config_.image_token_id ||
            tokenizer_->id_for_token("<fim_prefix>") != config_.fim_prefix_id ||
            tokenizer_->id_for_token("<fim_suffix>") != config_.fim_suffix_id)
            throw std::runtime_error("Aria tokenizer disagrees with runtime.json token IDs");
        zero_row_.assign(static_cast<std::size_t>(config_.hidden_size), 0.0F);
    }

    const char* task() const noexcept override { return task_.c_str(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImagesTextToText>(*this, request_config_fields())};
    }

    TextResult run(const internal::ImagesTextToTextRequest& request,
                   internal::ConfigView supplied) override {
        const auto setup_begin = Clock::now();
        auto prepared = prepare_request(request, supplied,
                                        {config_.processor, *tokenizer_, config_.capacity,
                                         config_.vocab_size, config_.image_token_id});
        const auto& ids = prepared.input_ids;
        const int64_t max_new = prepared.max_new_tokens;

        std::lock_guard<std::mutex> lock(mutex_);
        std::vector<float> visual_features;
        visual_features.reserve(prepared.images.size() *
                                static_cast<std::size_t>(config_.processor.tokens_per_image) *
                                static_cast<std::size_t>(config_.hidden_size));
        for (auto& img : prepared.images)
            encode_image(img, visual_features);

        const std::size_t hidden = static_cast<std::size_t>(config_.hidden_size);
        const auto setup_end = Clock::now();

        state_->reset();
        std::vector<float> logits;
        std::size_t visual_cursor = 0;
        for (std::size_t i = 0; i < ids.size(); ++i) {
            const bool is_visual = (ids[i] == config_.image_token_id);
            const float* row = zero_row_.data();
            if (is_visual) {
                if (visual_cursor + hidden > visual_features.size())
                    throw std::logic_error("Aria visual feature buffer underrun");
                row = visual_features.data() + visual_cursor;
                visual_cursor += hidden;
            }
            step(ids[i], row, is_visual, logits);
        }
        if (visual_cursor != visual_features.size())
            throw std::logic_error("Aria visual features were not fully consumed");
        const auto prefill_end = Clock::now();

        std::vector<int32_t> generated;
        std::string decoded_so_far;
        while (true) {
            const int32_t token = prepared.sampler.sample(logits);
            generated.push_back(token);
            const bool is_eos =
                std::find(config_.eos_token_ids.begin(), config_.eos_token_ids.end(), token) !=
                config_.eos_token_ids.end();
            if (is_eos)
                break;
            // Check the raw decode before special-token stripping so turn markers work even if
            // marked special in a compatible tokenizer.
            decoded_so_far = tokenizer_->decode(generated, /*skip_special_tokens=*/false);
            if (decoded_so_far.find(kStopTurn) != std::string::npos)
                break;
            if (static_cast<int64_t>(generated.size()) >= max_new)
                break;
            step(token, zero_row_.data(), false, logits);
        }
        const auto decode_end = Clock::now();

        std::vector<int32_t> visible = generated;
        if (!visible.empty() &&
            std::find(config_.eos_token_ids.begin(), config_.eos_token_ids.end(), visible.back()) !=
                config_.eos_token_ids.end()) {
            visible.pop_back();
        }
        std::string text = tokenizer_->decode(visible, /*skip_special_tokens=*/true);
        const std::size_t stop_pos = text.find(kStopTurn);
        if (stop_pos != std::string::npos)
            text.erase(stop_pos);
        TextResult result{std::move(text), std::move(generated), elapsed_ms(setup_end, prefill_end),
                          elapsed_ms(prefill_end, decode_end)};
        result.setup_ms = elapsed_ms(setup_begin, setup_end);
        return result;
    }

  private:
    void encode_image(PreprocessedImage& img, std::vector<float>& out) {
        const int64_t side = config_.processor.max_image_size;
        const int64_t num_patches = static_cast<int64_t>(config_.processor.patch_grid_side) *
                                    config_.processor.patch_grid_side;
        TensorMap inputs{
            {"pixel_values", {img.pixel_values.data(), {1, 3, side, side}, DType::kFloat32}},
            {"position_ids", {img.position_ids.data(), {num_patches}, DType::kInt32}},
            {"patch_attention_mask",
             {img.patch_attention_mask.data(), {1, 1, 1, num_patches}, DType::kFloat32}},
        };
        const auto outputs = vision_->forward(inputs);
        const auto& feats = outputs.at("image_features");
        if (feats.dtype != DType::kFloat32 ||
            feats.shape !=
                std::vector<int64_t>{config_.processor.tokens_per_image, config_.hidden_size})
            throw std::runtime_error("Aria vision engine returned unexpected feature geometry");
        const auto* ptr = static_cast<const float*>(feats.data);
        const std::size_t count = static_cast<std::size_t>(config_.processor.tokens_per_image) *
                                  static_cast<std::size_t>(config_.hidden_size);
        out.insert(out.end(), ptr, ptr + count);
    }

    void step(int32_t token, const float* visual_row, bool use_visual, std::vector<float>& logits) {
        token_input_ = token;
        use_visual_ = use_visual ? 1 : 0;
        TensorMap inputs;
        inputs["token_id"] = Tensor{&token_input_, {1}, DType::kInt32};
        inputs["visual_embedding"] =
            Tensor{const_cast<float*>(visual_row), {1, config_.hidden_size}, DType::kFloat32};
        inputs["use_visual_embedding"] = Tensor{&use_visual_, {1, 1}, DType::kInt32};
        state_->prepare(inputs);
        decoder_->forward_async(inputs);
        decoder_->sync();
        if (logits_ptr_ == nullptr)
            logits_ptr_ = decoder_->device_ptr("logits");
        if (logits_ptr_ == nullptr)
            throw std::runtime_error("Aria decoder exposes no logits device buffer");
        logits.resize(static_cast<std::size_t>(config_.vocab_size));
        const auto status = cudaMemcpy(logits.data(), logits_ptr_, logits.size() * sizeof(float),
                                       cudaMemcpyDeviceToHost);
        if (status != cudaSuccess)
            throw std::runtime_error(std::string("Aria logits copy failed: ") +
                                     cudaGetErrorString(status));
        // Restrict sampling to token IDs defined by both the embedding table and the tokenizer.
        logits.resize(sample_vocab_size_);
        state_->advance();
    }

    RuntimeConfig config_;
    std::string task_;
    std::unique_ptr<ITrtModule> vision_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<DecoderState> state_;
    std::unique_ptr<ITokenizer> tokenizer_;
    std::size_t sample_vocab_size_{0};
    std::vector<float> zero_row_;
    void* logits_ptr_{nullptr};
    int32_t token_input_{0};
    int32_t use_visual_{0};
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::aria

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("aria does not support --kv-cache-size");
    return new trtmc::aria::Model(context);
}
