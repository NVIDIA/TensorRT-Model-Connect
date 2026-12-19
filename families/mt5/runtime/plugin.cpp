/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// MT5Plugin: handles "mt5_text_to_text" strategy.
// Encoder-decoder pipeline with text input for seq2seq tasks (translation, etc.).
//
// Pipeline:
//   1. Tokenize input text
//   2. Run encoder on input tokens -> encoder_hidden_states
//   3. Run decoder autoregressively with cross-attention to encoder output
//   4. Detokenize output

#include "families/mt5/runtime/device_buffer.h"
#include "families/mt5/runtime/kv_cache.h"
#include "families/mt5/runtime/plugin_helpers.h"
#include "families/mt5/runtime/runtime_config.h"
#include "families/mt5/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_module.h"
#include "trtmc/task.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <cuda_runtime_api.h>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace trtmc {

namespace {

struct MT5RuntimeConfig {
    int32_t hidden_size;
    int32_t encoder_layers;
    int32_t decoder_layers;
    int32_t max_cache_length;
    int32_t num_attention_heads;
    int32_t num_key_value_heads;
    int32_t head_dim;
    int32_t max_source_positions;
    int32_t max_target_positions;
    int32_t d_ff;
    int32_t relative_attention_num_buckets;
    int32_t vocab_size;
    int32_t decoder_start_token_id;
    int32_t eos_token_id;
    int32_t pad_token_id;
    bool has_vision_engine;
    bool is_encoder_decoder;
    std::string precision;
    int32_t tensor_parallel_size;
    std::string tensor_parallel_mode;
    std::string decoder_engine_layout;
};

// Raw byte admission is separate from the token limit because normalization can discard input.
constexpr std::uint64_t kSourceBytesPerEncoderPosition = 64;

constexpr std::array<std::string_view, 20> kRuntimeFields = {
    "vocab_size",
    "hidden_size",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "encoder_layers",
    "decoder_layers",
    "max_source_positions",
    "max_target_positions",
    "has_vision_engine",
    "is_encoder_decoder",
    "d_kv",
    "num_attention_heads",
    "d_ff",
    "relative_attention_num_buckets",
    "precision",
    "max_cache_length",
    "decoder_engine_layout",
    "tensor_parallel_size",
    "tensor_parallel_mode",
};

MT5RuntimeConfig parse_runtime_config(const std::string& text) {
    nlohmann::json json;
    try {
        json = nlohmann::json::parse(text);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error("mt5 invalid runtime.json: " + std::string(error.what()));
    }
    if (!json.is_object() || json.size() != kRuntimeFields.size())
        throw std::runtime_error("mt5 runtime.json has an unexpected field set");
    for (const auto field : kRuntimeFields) {
        if (!json.contains(std::string(field)))
            throw std::runtime_error("mt5 runtime.json missing '" + std::string(field) + "'");
    }
    const int32_t hidden_size = json.at("hidden_size").get<int32_t>();
    const int32_t head_dim = json.at("d_kv").get<int32_t>();
    if (hidden_size <= 0 || head_dim <= 0 || json.at("num_attention_heads").get<int32_t>() <= 0)
        throw std::runtime_error("mt5 runtime.json has invalid attention geometry");
    MT5RuntimeConfig config{
        hidden_size,
        json.at("encoder_layers").get<int32_t>(),
        json.at("decoder_layers").get<int32_t>(),
        json.at("max_cache_length").get<int32_t>(),
        json.at("num_attention_heads").get<int32_t>(),
        json.at("num_attention_heads").get<int32_t>(),
        head_dim,
        json.at("max_source_positions").get<int32_t>(),
        json.at("max_target_positions").get<int32_t>(),
        json.at("d_ff").get<int32_t>(),
        json.at("relative_attention_num_buckets").get<int32_t>(),
        json.at("vocab_size").get<int32_t>(),
        json.at("pad_token_id").get<int32_t>(),
        json.at("eos_token_id").get<int32_t>(),
        json.at("pad_token_id").get<int32_t>(),
        json.at("has_vision_engine").get<bool>(),
        json.at("is_encoder_decoder").get<bool>(),
        json.at("precision").get<std::string>(),
        json.at("tensor_parallel_size").get<int32_t>(),
        json.at("tensor_parallel_mode").get<std::string>(),
        json.at("decoder_engine_layout").get<std::string>(),
    };
    if (config.hidden_size <= 0 || config.encoder_layers <= 0 || config.decoder_layers <= 0 ||
        config.max_cache_length <= 0 || config.num_attention_heads <= 0 ||
        config.num_key_value_heads <= 0 || config.head_dim <= 0 ||
        config.max_source_positions <= 0 || config.vocab_size <= 0 || config.eos_token_id < 0 ||
        config.eos_token_id >= config.vocab_size || config.pad_token_id < 0 ||
        config.pad_token_id >= config.vocab_size || config.max_target_positions <= 0 ||
        config.d_ff <= 0 || config.relative_attention_num_buckets <= 0 ||
        config.tensor_parallel_size != 1 || !config.has_vision_engine ||
        !config.is_encoder_decoder || config.decoder_engine_layout != "single" ||
        config.tensor_parallel_mode != "single" ||
        (config.precision != "fp16" && config.precision != "fp32")) {
        throw std::runtime_error("mt5 runtime.json contains invalid dimensions");
    }
    return config;
}

int32_t dim_at(const std::vector<int64_t>& shape, int32_t dim) {
    if (dim < 0 || static_cast<std::size_t>(dim) >= shape.size())
        return -1;
    const auto value = shape[static_cast<std::size_t>(dim)];
    if (value <= 0 || value > std::numeric_limits<int32_t>::max())
        return -1;
    return static_cast<int32_t>(value);
}

int32_t decoder_cache_row_width(const ITrtModule& module, const MT5RuntimeConfig& config) {
    const int32_t from_engine = dim_at(module.tensor_shape("cache_k_0"), 1);
    return from_engine > 0 ? from_engine : config.num_key_value_heads * config.head_dim;
}

} // namespace

namespace mt5 {

void validate_runtime_config_json(std::string_view json) {
    (void)parse_runtime_config(std::string(json));
}

} // namespace mt5

// ---------------------------------------------------------------------------
// MT5Pipeline: encoder-decoder text generation
// ---------------------------------------------------------------------------

class MT5Pipeline final : public internal::IModel, public internal::IConditionalTextGeneration {
  public:
    MT5Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                std::unique_ptr<MT5KvCache> cache, int32_t hidden_size, int32_t num_decoder_layers,
                int32_t max_enc_seq_len, int32_t vocab_size, int32_t decoder_start_token_id,
                int32_t eos_token_id, cudaStream_t stream, std::shared_ptr<ITokenizer> tokenizer,
                std::string model_id_str)
        : default_max_new_tokens_(std::min(128, cache->max_length())), encoder_(std::move(encoder)),
          decoder_(std::move(decoder)), cache_(std::move(cache)), hidden_size_(hidden_size),
          num_decoder_layers_(num_decoder_layers), max_enc_seq_len_(max_enc_seq_len),
          vocab_size_(vocab_size), decoder_start_token_id_(decoder_start_token_id),
          eos_token_id_(eos_token_id), stream_(stream), tokenizer_(std::move(tokenizer)),
          model_id_(std::move(model_id_str)) {
        // Allocate cross-attention device buffers (one per decoder layer)
        cross_kv_bytes_ = static_cast<size_t>(max_enc_seq_len_) *
                          static_cast<size_t>(hidden_size_) * sizeof(float);
        mt5::allocate_cross_kv(cross_k_ptrs_, cross_v_ptrs_, num_decoder_layers_, cross_kv_bytes_);
    }

    const char* task() const noexcept override { return IConditionalTextGeneration::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IConditionalTextGeneration>(*this, fields_)};
    }

    TextResult run(const internal::ConditionalTextGenerationRequest& request,
                   internal::ConfigView config) override {
        internal::validate_config(fields_, config);
        if (internal::config_get<bool>(config, fields_, "use_chat_template").value())
            throw internal::ConfigError("mt5 does not support chat templates");
        if (internal::config_get<std::int64_t>(config, fields_, "top_k") != 1 ||
            internal::config_get<double>(config, fields_, "temperature") != 1.0 ||
            internal::config_get<double>(config, fields_, "top_p") != 1.0 ||
            internal::config_get<double>(config, fields_, "min_p") != 0.0)
            throw internal::ConfigError("mt5 supports greedy generation only");
        const auto limit =
            internal::config_get<std::int64_t>(config, fields_, "max_new_tokens").value();
        if (limit < std::numeric_limits<std::int32_t>::min() || limit > cache_->max_length())
            throw internal::ConfigError("mt5 output length exceeds decoder cache capacity");
        const auto max_new = limit > 0 ? static_cast<std::int32_t>(limit) : default_max_new_tokens_;
        const auto eos = internal::config_get<std::int64_t>(config, fields_, "eos_token_id")
                             .value_or(eos_token_id_);
        if (eos < -1 || eos >= vocab_size_)
            throw internal::ConfigError("mt5 eos_token_id must be -1 or a vocabulary token");

        std::vector<int32_t> input_ids;
        if (const auto* text = std::get_if<std::string_view>(&request.source)) {
            if (text->size() > kSourceBytesPerEncoderPosition * max_enc_seq_len_)
                throw internal::ConfigError("mt5 source text exceeds the encoder input byte limit");
            input_ids = tokenizer_->encode(std::string(*text));
        } else {
            const auto ids = std::get<Span<const std::int32_t>>(request.source);
            if (ids.size() > static_cast<std::size_t>(max_enc_seq_len_))
                throw internal::ConfigError("mt5 input length exceeds encoder capacity");
            if (!ids.empty())
                input_ids.assign(ids.begin(), ids.end());
        }
        if (std::any_of(input_ids.begin(), input_ids.end(),
                        [this](int32_t id) { return id < 0 || id >= vocab_size_; }))
            throw std::invalid_argument("mt5 input token ID outside the vocabulary");
        if (input_ids.empty() || input_ids.back() != eos_token_id_)
            input_ids.push_back(eos_token_id_);

        // 2. Run encoder
        run_encoder(input_ids);

        // 3. Setup cross-attention (copy encoder output to per-layer buffers)
        setup_cross_attention();

        // 4. Run decoder autoregressively
        auto output_ids = run_decoder(max_new, eos < 0 ? eos_token_id_ : static_cast<int32_t>(eos));

        // 5. Detokenize
        std::string text = tokenizer_->decode(output_ids);
        return TextResult{std::move(text), std::move(output_ids)};
    }

  private:
    const int32_t default_max_new_tokens_;
    const internal::ConfigField fields_[7] = {
        {"max_new_tokens", internal::ConfigKind::I64, std::int64_t{default_max_new_tokens_},
         "Maximum target tokens. Nonpositive selects min(128, decoder cache capacity)."},
        {"eos_token_id", internal::ConfigKind::I64, std::nullopt,
         "Target EOS token. Omitted or -1 selects the bundle EOS."},
        {"use_chat_template", internal::ConfigKind::Bool, false,
         "Raw source input requires false."},
        {"top_k", internal::ConfigKind::I64, std::int64_t{1}, "Greedy decoding requires 1."},
        {"temperature", internal::ConfigKind::F64, 1.0, "Greedy decoding requires 1."},
        {"top_p", internal::ConfigKind::F64, 1.0, "Greedy decoding requires 1."},
        {"min_p", internal::ConfigKind::F64, 0.0, "Greedy decoding requires 0."},
    };

    void run_encoder(const std::vector<int32_t>& input_ids) {
        if (input_ids.size() > static_cast<std::size_t>(max_enc_seq_len_))
            throw internal::ConfigError("mt5 input length exceeds encoder capacity");
        // Pad input_ids to the encoder profile.
        std::vector<int32_t> padded(static_cast<size_t>(max_enc_seq_len_), 0);
        size_t copy_len = std::min(input_ids.size(), static_cast<size_t>(max_enc_seq_len_));
        std::memcpy(padded.data(), input_ids.data(), copy_len * sizeof(int32_t));
        actual_enc_len_ = static_cast<int32_t>(copy_len);

        // Build encoder attention mask: 0.0 for valid, -1e9 for padding
        std::vector<float> enc_mask(static_cast<size_t>(max_enc_seq_len_), -1e9f);
        for (int32_t i = 0; i < actual_enc_len_; ++i)
            enc_mask[static_cast<size_t>(i)] = 0.0f;

        Tensor ids_tensor;
        ids_tensor.data = padded.data();
        ids_tensor.shape = {max_enc_seq_len_};
        ids_tensor.dtype = DType::kInt32;

        Tensor mask_tensor;
        mask_tensor.data = enc_mask.data();
        mask_tensor.shape = {max_enc_seq_len_};
        mask_tensor.dtype = DType::kFloat32;

        TensorMap inputs;
        inputs["input_ids"] = ids_tensor;
        inputs["attention_mask"] = mask_tensor;

        auto outputs = encoder_->forward(inputs);

        auto it = outputs.find("encoder_output");
        if (it == outputs.end())
            throw std::runtime_error("MT5Pipeline: encoder has no 'encoder_output'");

        // Copy encoder output to host
        const auto& enc_out = it->second;
        if (!enc_out.data || enc_out.dtype != DType::kFloat32 ||
            enc_out.shape != std::vector<std::int64_t>{max_enc_seq_len_, hidden_size_})
            throw std::runtime_error("mt5 encoder output does not match the bundle profile");
        encoder_output_host_.resize(cross_kv_bytes_ / sizeof(float));
        std::memcpy(encoder_output_host_.data(), enc_out.data, cross_kv_bytes_);
    }

    void setup_cross_attention() {
        // Keep both host sources alive until every queued upload has drained,
        // including when a later upload fails.
        std::vector<float> enc_mask_host(static_cast<size_t>(max_enc_seq_len_), -1e9f);
        for (int32_t i = 0; i < actual_enc_len_; ++i)
            enc_mask_host[static_cast<size_t>(i)] = 0.0f;
        auto check = [](cudaError_t error) {
            if (error != cudaSuccess)
                throw std::runtime_error(std::string("mT5 cross-attention upload failed: ") +
                                         cudaGetErrorString(error));
        };
        try {
            for (int32_t i = 0; i < num_decoder_layers_; ++i) {
                check(cudaMemcpyAsync(cross_k_ptrs_[static_cast<size_t>(i)].get(),
                                      encoder_output_host_.data(), cross_kv_bytes_,
                                      cudaMemcpyHostToDevice, stream_));
                check(cudaMemcpyAsync(cross_v_ptrs_[static_cast<size_t>(i)].get(),
                                      encoder_output_host_.data(), cross_kv_bytes_,
                                      cudaMemcpyHostToDevice, stream_));
            }
            const auto mask_bytes = static_cast<size_t>(max_enc_seq_len_) * sizeof(float);
            mt5::ensure_encoder_mask(enc_mask_device_, mask_bytes);
            check(cudaMemcpyAsync(enc_mask_device_.get(), enc_mask_host.data(), mask_bytes,
                                  cudaMemcpyHostToDevice, stream_));
            check(cudaStreamSynchronize(stream_));
        } catch (...) {
            (void)cudaStreamSynchronize(stream_);
            throw;
        }

        // Bind cross-attention buffers to decoder
        for (int32_t i = 0; i < num_decoder_layers_; ++i) {
            std::string ck_name = "cross_k_" + std::to_string(i);
            std::string cv_name = "cross_v_" + std::to_string(i);
            decoder_->bind_external(ck_name, cross_k_ptrs_[static_cast<size_t>(i)].get());
            decoder_->bind_external(cv_name, cross_v_ptrs_[static_cast<size_t>(i)].get());
        }
        // Bind encoder mask
        decoder_->bind_external("encoder_mask", enc_mask_device_.get());
    }

    std::vector<int32_t> run_decoder(int32_t max_new_tokens, int32_t eos_id) {
        cache_->reset();
        cache_->bind_to(*decoder_);

        std::vector<float> logits;
        std::vector<int32_t> output_ids;

        // First token: decoder_start_token_id
        int32_t current_token = decoder_start_token_id_;
        run_decoder_step(current_token, logits);

        for (int32_t step = 0; step < max_new_tokens; ++step) {
            int32_t next_token = argmax(logits);
            output_ids.push_back(next_token);

            if (next_token == eos_id || step + 1 == max_new_tokens)
                break;

            // A full KV cache ends decoding, as max_new_tokens does; the cache never
            // drops rows to make room.
            if (cache_->position() >= cache_->max_length())
                break;
            run_decoder_step(next_token, logits);
        }

        return output_ids;
    }

    void run_decoder_step(int32_t token_id, std::vector<float>& logits) {
        Tensor token_tensor;
        token_tensor.data = &token_id;
        token_tensor.shape = {1};
        token_tensor.dtype = DType::kInt32;

        TensorMap inputs;
        inputs["token_id"] = token_tensor;
        cache_->prepare_step(inputs);

        TensorMap outputs = decoder_->forward(inputs);

        auto it = outputs.find("logits");
        if (it == outputs.end())
            throw std::runtime_error("MT5Pipeline: no 'logits' output");

        const auto& logits_tensor = it->second;
        if (!logits_tensor.data || logits_tensor.dtype != DType::kFloat32 ||
            logits_tensor.shape != std::vector<std::int64_t>{1, vocab_size_})
            throw std::runtime_error("mt5 decoder logits do not match the bundle profile");
        logits.resize(static_cast<size_t>(vocab_size_));
        std::memcpy(logits.data(), logits_tensor.data, logits.size() * sizeof(float));

        cache_->advance();
    }

    static int32_t argmax(const std::vector<float>& logits) {
        if (logits.empty())
            return 0;
        return static_cast<int32_t>(
            std::distance(logits.begin(), std::max_element(logits.begin(), logits.end())));
    }

    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<MT5KvCache> cache_;
    int32_t hidden_size_;
    int32_t num_decoder_layers_;
    int32_t max_enc_seq_len_;
    int32_t vocab_size_;
    int32_t decoder_start_token_id_;
    int32_t eos_token_id_;
    cudaStream_t stream_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::string model_id_;

    // Cross-attention device buffers
    std::vector<mt5::DeviceBuffer> cross_k_ptrs_;
    std::vector<mt5::DeviceBuffer> cross_v_ptrs_;
    size_t cross_kv_bytes_{0};

    // Encoder output (host copy)
    std::vector<float> encoder_output_host_;
    int32_t actual_enc_len_{0};
    // Encoder attention mask (device)
    mt5::DeviceBuffer enc_mask_device_;
};

ITask* create_mt5(const FamilyContext& context) {
    const MT5RuntimeConfig config =
        parse_runtime_config(mt5::require_text_section(context.reader, "runtime.json"));
    auto encoder = mt5::load_engine(
        context.backend, mt5::require_section(context.reader, "encoder.plan"), "mt5 encoder");
    ModuleCreateOptions decoder_options;
    const auto& decoder_plan = mt5::require_section(context.reader, "engine.plan");
    auto decoder =
        context.backend.create_module(decoder_plan.data(), decoder_plan.size(), decoder_options);
    if (decoder == nullptr || !decoder->ok())
        throw std::runtime_error("mt5 failed to load decoder");
    decoder->set_timing_label("mt5 decoder");

    cudaStream_t stream = decoder->stream();
    const int32_t kv_dim = decoder_cache_row_width(*decoder, config);
    auto cache = std::make_unique<MT5KvCache>(config.decoder_layers, config.max_cache_length,
                                              kv_dim, stream);
    if (!cache->ok())
        throw std::runtime_error("mt5 failed to create KV cache");
    auto tokenizer = mt5::create_tokenizer(context.reader);

    return new MT5Pipeline(std::move(encoder), std::move(decoder), std::move(cache),
                           config.hidden_size, config.decoder_layers, config.max_source_positions,
                           config.vocab_size, config.decoder_start_token_id, config.eos_token_id,
                           stream, std::move(tokenizer), std::string{});
}

} // namespace trtmc

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("mt5 does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IConditionalTextGeneration::kTask)
        throw std::invalid_argument("mt5 requires a conditional_text_generation bundle");
    return trtmc::create_mt5(context);
}
