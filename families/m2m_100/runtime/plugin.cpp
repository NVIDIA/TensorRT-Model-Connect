/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// M2M100Plugin: handles "m2m_100_seq2seq_encoder_decoder" strategy.
// Encoder-decoder text-to-text pipeline for M2M-100 and NLLB models.

#include "families/m2m_100/runtime/decode_runtime.h"
#include "families/m2m_100/runtime/device_buffer.h"
#include "families/m2m_100/runtime/kv_cache.h"
#include "families/m2m_100/runtime/plugin_helpers.h"
#include "families/m2m_100/runtime/request_tokens.h"
#include "families/m2m_100/runtime/runtime_config.h"
#include "families/m2m_100/runtime/tokenizer.h"
#include "families/m2m_100/runtime/translation.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"

#include <algorithm>
#include <array>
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

struct M2M100RuntimeConfig {
    int32_t hidden_size;
    int32_t encoder_layers;
    int32_t decoder_layers;
    int32_t max_cache_length;
    int32_t num_attention_heads;
    int32_t num_key_value_heads;
    int32_t head_dim;
    int32_t max_source_length;
    int32_t vocab_size;
    int32_t decoder_start_token_id;
    int32_t eos_token_id;
    int32_t bos_token_id;
    int32_t pad_token_id;
    bool scale_embedding;
    bool has_vision_engine;
    bool is_encoder_decoder;
    std::string precision;
    std::string decoder_engine_layout;
};

constexpr std::array<std::string_view, 17> kRuntimeFields = {
    "vocab_size",
    "hidden_size",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "num_attention_heads",
    "num_key_value_heads",
    "encoder_layers",
    "decoder_layers",
    "max_source_length",
    "decoder_start_token_id",
    "scale_embedding",
    "has_vision_engine",
    "is_encoder_decoder",
    "precision",
    "max_cache_length",
    "decoder_engine_layout",
};

M2M100RuntimeConfig parse_runtime_config(const std::string& text) {
    nlohmann::json json;
    try {
        json = nlohmann::json::parse(text);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error("m2m_100 invalid runtime.json: " + std::string(error.what()));
    }
    if (!json.is_object() || json.size() != kRuntimeFields.size())
        throw std::runtime_error("m2m_100 runtime.json has an unexpected field set");
    for (const auto field : kRuntimeFields) {
        if (!json.contains(std::string(field)))
            throw std::runtime_error("m2m_100 runtime.json missing '" + std::string(field) + "'");
    }
    const int32_t hidden_size = json.at("hidden_size").get<int32_t>();
    const int32_t num_attention_heads = json.at("num_attention_heads").get<int32_t>();
    if (hidden_size <= 0 || num_attention_heads <= 0 || hidden_size % num_attention_heads != 0)
        throw std::runtime_error("m2m_100 runtime.json has invalid attention geometry");
    M2M100RuntimeConfig config{
        hidden_size,
        json.at("encoder_layers").get<int32_t>(),
        json.at("decoder_layers").get<int32_t>(),
        json.at("max_cache_length").get<int32_t>(),
        num_attention_heads,
        json.at("num_key_value_heads").get<int32_t>(),
        hidden_size / num_attention_heads,
        json.at("max_source_length").get<int32_t>(),
        json.at("vocab_size").get<int32_t>(),
        json.at("decoder_start_token_id").get<int32_t>(),
        json.at("eos_token_id").get<int32_t>(),
        json.at("bos_token_id").get<int32_t>(),
        json.at("pad_token_id").get<int32_t>(),
        json.at("scale_embedding").get<bool>(),
        json.at("has_vision_engine").get<bool>(),
        json.at("is_encoder_decoder").get<bool>(),
        json.at("precision").get<std::string>(),
        json.at("decoder_engine_layout").get<std::string>(),
    };
    if (config.hidden_size <= 0 || config.encoder_layers <= 0 || config.decoder_layers <= 0 ||
        config.max_cache_length <= 0 || config.num_attention_heads <= 0 ||
        config.hidden_size % config.num_attention_heads != 0 || config.num_key_value_heads <= 0 ||
        config.head_dim <= 0 || config.max_source_length < 2 || config.vocab_size <= 0 ||
        !config.has_vision_engine || !config.is_encoder_decoder ||
        config.decoder_engine_layout != "single" ||
        (config.precision != "fp16" && config.precision != "fp32")) {
        throw std::runtime_error("m2m_100 runtime.json contains invalid dimensions");
    }
    for (const auto id :
         {config.decoder_start_token_id, config.eos_token_id, config.pad_token_id}) {
        if (id < 0 || id >= config.vocab_size)
            throw std::runtime_error("m2m_100 runtime special token outside vocabulary");
    }
    if (config.bos_token_id >= config.vocab_size)
        throw std::runtime_error("m2m_100 runtime BOS token outside vocabulary");
    return config;
}

void check_float_binding(const ITrtModule& module, std::string_view name,
                         const std::vector<std::int64_t>& shape, bool input) {
    const std::string tensor(name);
    if (!(input ? module.has_input(tensor) : module.has_output(tensor)) ||
        module.tensor_dtype(tensor) != DType::kFloat32 || module.tensor_shape(tensor) != shape)
        throw std::runtime_error("m2m_100 incompatible binding: " + tensor);
}

void check_cross_and_cache_bindings(const ITrtModule& encoder, const ITrtModule& decoder,
                                    const M2M100RuntimeConfig& config) {
    const std::vector<std::int64_t> cross{config.max_source_length, config.hidden_size};
    check_float_binding(encoder, "encoder_output", cross, false);
    for (int i = 0; i < config.decoder_layers; ++i) {
        for (const char* kv : {"k", "v"}) {
            const auto key = std::string(kv) + "_" + std::to_string(i);
            check_float_binding(decoder, "cross_" + key, cross, true);
            check_float_binding(decoder, "cache_" + key,
                                {config.max_cache_length, config.hidden_size}, true);
            check_float_binding(decoder, "present_" + key, {1, config.hidden_size}, false);
        }
    }
}

} // namespace

namespace m2m_100 {

void validate_runtime_config_json(std::string_view json) {
    (void)parse_runtime_config(std::string(json));
}

} // namespace m2m_100

class M2M100Pipeline final : public internal::IModel,
                             public internal::ITextTranslation,
                             public internal::IConditionalTextGeneration {
  public:
    M2M100Pipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<M2m100InferenceState> state, int32_t hidden_size,
                   int32_t num_decoder_layers, int32_t max_source_length,
                   int32_t decoder_start_token_id, int32_t eos_token_id, int32_t bos_token_id,
                   int32_t pad_token_id, std::shared_ptr<ITokenizer> tokenizer,
                   bool source_language_is_prefix, int32_t vocabulary, m2m_100::Languages languages)
        : encoder_(std::move(encoder)), decoder_(std::move(decoder)), state_(std::move(state)),
          num_decoder_layers_(num_decoder_layers), max_source_length_(max_source_length),
          decoder_start_token_id_(decoder_start_token_id), eos_token_id_(eos_token_id),
          bos_token_id_(bos_token_id), pad_token_id_(pad_token_id),
          tokenizer_(std::move(tokenizer)), source_language_is_prefix_(source_language_is_prefix),
          vocabulary_(vocabulary), languages_(std::move(languages)) {
        if (!encoder_ || !encoder_->ok())
            throw std::runtime_error("M2M100Pipeline: invalid encoder");
        if (!decoder_ || !decoder_->ok())
            throw std::runtime_error("M2M100Pipeline: invalid decoder");
        if (!state_ || !state_->ok())
            throw std::runtime_error("M2M100Pipeline: invalid state");

        cross_kv_bytes_ = static_cast<std::size_t>(max_source_length_) *
                          static_cast<std::size_t>(hidden_size) * sizeof(float);
        m2m_100::allocate_cross_kv(cross_k_ptrs_, cross_v_ptrs_, num_decoder_layers_,
                                   cross_kv_bytes_);
    }

    const char* task() const noexcept override { return internal::ITextTranslation::kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextTranslation>(*this, m2m_100::fields),
                internal::bind<internal::IConditionalTextGeneration>(*this, m2m_100::fields)};
    }
    TextResult run(const internal::TextTranslationRequest& request,
                   internal::ConfigView config) override {
        auto options = m2m_100::translation_options(config, vocabulary_);
        options.source =
            languages_.select(request.source_language, options.source, languages_.source_default);
        options.target =
            languages_.select(request.target_language, options.target, languages_.target_default);
        return translate(encode(request.source_text, options.source), options);
    }
    TextResult run(const internal::ConditionalTextGenerationRequest& request,
                   internal::ConfigView config) override {
        const auto options = m2m_100::translation_options(config, vocabulary_);
        if (const auto* text = std::get_if<std::string_view>(&request.source))
            return translate(encode(*text, options.source), options);
        const auto ids = std::get<Span<const int32_t>>(request.source);
        if (!ids.empty() &&
            (!ids.data() || reinterpret_cast<std::uintptr_t>(ids.data()) % alignof(int32_t)))
            throw std::invalid_argument("m2m_100 source token storage must be aligned");
        if (options.source >= 0)
            throw internal::ConfigError(
                "preframed source IDs cannot take a source language override");
        if (ids.empty() || ids.size() > static_cast<std::size_t>(max_source_length_))
            throw std::invalid_argument("m2m_100 requires a complete, nonempty source frame");
        return translate({ids.begin(), ids.end()}, options);
    }

  private:
    std::vector<int32_t> encode(std::string_view text, int32_t source_language_token_id) const {
        if (text.size() > 256 * 1024 || (!text.empty() && !text.data()))
            throw std::invalid_argument("m2m_100 requires valid source text up to 256 KiB");
        auto ids = source_language_token_id >= 0 ? tokenizer_->encode(std::string(text), false)
                                                 : tokenizer_->encode(std::string(text));
        if (source_language_token_id >= 0) {
            // Reserve both language and EOS positions when truncating a source.
            const auto content_limit = static_cast<std::size_t>(max_source_length_ - 2);
            if (ids.size() > content_limit)
                ids.resize(content_limit);
            m2m_100_apply_source_language_token(ids, eos_token_id_, source_language_token_id,
                                                source_language_is_prefix_);
        } else if (!ids.empty()) {
            if (bos_token_id_ >= 0 && ids.front() != bos_token_id_)
                ids.insert(ids.begin(), bos_token_id_);
            if (eos_token_id_ >= 0 && ids.back() != eos_token_id_)
                ids.push_back(eos_token_id_);
        }
        return ids;
    }

    TextResult translate(std::vector<int32_t> ids, const m2m_100::TranslationOptions& options) {
        if (ids.empty())
            return TextResult{"[empty input]", {}};
        if (ids.size() > static_cast<std::size_t>(max_source_length_))
            ids.resize(max_source_length_);
        if (std::any_of(ids.begin(), ids.end(),
                        [this](int32_t t) { return t < 0 || t >= vocabulary_; }))
            throw std::invalid_argument("m2m_100 source token ID outside vocabulary");
        const auto length = static_cast<int32_t>(ids.size());
        ids.resize(max_source_length_, pad_token_id_);
        run_encoder(ids, length);
        setup_cross_attention();
        auto output = run_decoder(options.limit, options.target);
        auto text = output.empty() ? std::string{} : tokenizer_->decode(output);
        return {std::move(text), std::move(output)};
    }

    void run_encoder(const std::vector<int32_t>& padded_ids, int32_t actual_len) {
        // Build attention mask: 0.0 for valid positions, -1e9 for padding
        encoder_attention_mask_.assign(static_cast<std::size_t>(max_source_length_), -1e9f);
        for (int32_t i = 0; i < actual_len; ++i)
            encoder_attention_mask_[static_cast<std::size_t>(i)] = 0.0f;

        TensorMap inputs;
        Tensor ids_tensor;
        ids_tensor.data = const_cast<int32_t*>(padded_ids.data());
        ids_tensor.shape = {max_source_length_};
        ids_tensor.dtype = DType::kInt32;
        inputs["input_ids"] = ids_tensor;

        // Provide attention mask if the encoder expects it
        Tensor mask_tensor;
        if (encoder_->has_input("attention_mask")) {
            mask_tensor.data = encoder_attention_mask_.data();
            mask_tensor.shape = {max_source_length_};
            mask_tensor.dtype = DType::kFloat32;
            inputs["attention_mask"] = mask_tensor;
        }

        encoder_->forward_async(inputs);
        encoder_->sync();
    }

    void setup_cross_attention() {
        void* enc_out = encoder_->device_ptr("encoder_output");
        if (!enc_out)
            throw std::runtime_error("M2M100Pipeline: no encoder_output");
        for (int32_t i = 0; i < num_decoder_layers_; ++i) {
            auto idx = static_cast<std::size_t>(i);
            if (cudaMemcpy(cross_k_ptrs_[idx].get(), enc_out, cross_kv_bytes_,
                           cudaMemcpyDeviceToDevice) != cudaSuccess ||
                cudaMemcpy(cross_v_ptrs_[idx].get(), enc_out, cross_kv_bytes_,
                           cudaMemcpyDeviceToDevice) != cudaSuccess)
                throw std::runtime_error("m2m_100 failed to copy encoder state to the decoder");
        }
        for (int32_t i = 0; i < num_decoder_layers_; ++i) {
            std::string s = "_" + std::to_string(i);
            decoder_->bind_external("cross_k" + s,
                                    cross_k_ptrs_[static_cast<std::size_t>(i)].get());
            decoder_->bind_external("cross_v" + s,
                                    cross_v_ptrs_[static_cast<std::size_t>(i)].get());
        }
    }

    std::vector<int32_t> run_decoder(int32_t max_new_tokens, int32_t forced_bos_token_id) {
        state_->reset();
        state_->bind_to(*decoder_);
        std::vector<int32_t> output_ids;
        std::vector<float> logits;
        int32_t current_token = decoder_start_token_id_;
        for (int32_t step = 0; step < max_new_tokens; ++step) {
            // A full KV cache ends decoding, as max_new_tokens does; the cache never
            // drops rows to make room.
            if (state_->position() >= state_->max_length())
                break;
            run_decoder_step(current_token, logits);
            int32_t next = m2m_100_apply_forced_bos_token(m2m_100_select_argmax_token(logits), step,
                                                          forced_bos_token_id);
            if (next == eos_token_id_)
                break;
            output_ids.push_back(next);
            current_token = next;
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
        Tensor cross_mask_tensor;
        if (decoder_->has_input("cross_attention_mask")) {
            cross_mask_tensor.data = encoder_attention_mask_.data();
            cross_mask_tensor.shape = {max_source_length_};
            cross_mask_tensor.dtype = DType::kFloat32;
            inputs["cross_attention_mask"] = cross_mask_tensor;
        }
        state_->prepare_step(inputs);
        TensorMap outputs = decoder_->forward(inputs);
        auto it = outputs.find("logits");
        if (it == outputs.end())
            throw std::runtime_error("M2M100Pipeline: no logits output");
        if (!it->second.data || it->second.dtype != DType::kFloat32 ||
            it->second.shape != std::vector<std::int64_t>{1, vocabulary_})
            throw std::runtime_error("m2m_100 invalid decoder logits");
        const auto* scores = static_cast<const float*>(it->second.data);
        logits.assign(scores, scores + vocabulary_);
        state_->advance();
    }

    std::unique_ptr<ITrtModule> encoder_;
    std::unique_ptr<ITrtModule> decoder_;
    std::unique_ptr<M2m100InferenceState> state_;
    int32_t num_decoder_layers_;
    int32_t max_source_length_;
    int32_t decoder_start_token_id_;
    int32_t eos_token_id_;
    int32_t bos_token_id_;
    int32_t pad_token_id_;
    std::shared_ptr<ITokenizer> tokenizer_;
    bool source_language_is_prefix_;
    int32_t vocabulary_;
    m2m_100::Languages languages_;
    std::vector<m2m_100::DeviceBuffer> cross_k_ptrs_;
    std::vector<m2m_100::DeviceBuffer> cross_v_ptrs_;
    std::vector<float> encoder_attention_mask_;
    std::size_t cross_kv_bytes_{0};
};

ITask* create_m2m_100(const FamilyContext& context) {
    const M2M100RuntimeConfig config =
        parse_runtime_config(m2m_100::require_text_section(context.reader, "runtime.json"));
    auto encoder = m2m_100::load_engine(context.backend,
                                        m2m_100::require_section(context.reader, "encoder.plan"),
                                        "m2m_100 encoder");
    auto decoder = m2m_100::load_engine(context.backend,
                                        m2m_100::require_section(context.reader, "engine.plan"),
                                        "m2m_100 decoder");

    cudaStream_t stream = decoder->stream();
    check_cross_and_cache_bindings(*encoder, *decoder, config);
    const int32_t kv_dim = config.hidden_size;
    auto state = std::make_unique<M2m100KvCache>(config.decoder_layers, config.max_cache_length,
                                                 kv_dim, stream);
    if (!state->ok())
        throw std::runtime_error("m2m_100 failed to create KV cache");
    auto tokenizer = m2m_100::create_tokenizer(context.reader);
    const auto* tokenizer_config = context.reader.find_section("tokenizer_config.json");
    const auto metadata =
        tokenizer_config ? m2m_100::require_text_section(context.reader, "tokenizer_config.json")
                         : std::string{};
    const bool language_prefix = m2m_100::source_language_is_prefix(metadata);
    auto languages =
        m2m_100::load_languages(context.reader, *tokenizer, metadata, config.vocab_size);

    return new M2M100Pipeline(std::move(encoder), std::move(decoder), std::move(state),
                              config.hidden_size, config.decoder_layers, config.max_source_length,
                              config.decoder_start_token_id, config.eos_token_id,
                              config.bos_token_id, config.pad_token_id, std::move(tokenizer),
                              language_prefix, config.vocab_size, std::move(languages));
}

} // namespace trtmc

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("m2m_100 does not support --kv-cache-size");
    return trtmc::create_m2m_100(context);
}
