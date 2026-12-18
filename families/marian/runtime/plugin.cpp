/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

// MarianPlugin: handles "marian_translation" strategy for Marian MT models.
// Encoder-decoder pipeline for machine translation.
//
// Pipeline:
//   1. Tokenize input text
//   2. Run encoder on input tokens -> encoder_hidden_states
//   3. Run decoder autoregressively with cross-attention to encoder output
//   4. Detokenize output

#include "families/marian/runtime/device_buffer.h"
#include "families/marian/runtime/distributed_runtime.h"
#include "families/marian/runtime/kv_cache.h"
#include "families/marian/runtime/plugin_helpers.h"
#include "families/marian/runtime/runtime_config.h"
#include "families/marian/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_module.h"

#include <algorithm>
#include <array>
#include <cmath>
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

using internal::ConfigKind;
const internal::ConfigField fields[] = {
    {"max_new_tokens", ConfigKind::I64, std::int64_t{128},
     "Maximum target tokens; nonpositive uses 128"},
    {"eos_token_id", ConfigKind::I64, std::nullopt,
     "Stop token; omitted or negative uses checkpoint EOS"},
    {"temperature", ConfigKind::F64, 1.0, "Nonnegative temperature; Marian selects argmax"},
    {"top_k", ConfigKind::I64, std::int64_t{1},
     "Use one candidate or temperature zero for greedy decoding"},
    {"top_p", ConfigKind::F64, 1.0, "Nucleus cutoff in [0,1]; decoding remains greedy"},
    {"min_p", ConfigKind::F64, 0.0, "Probability cutoff in [0,1]; decoding remains greedy"},
    {"seed", ConfigKind::I64, std::int64_t{-1},
     "Signed int32 seed; greedy decoding does not sample"},
    {"repetition_penalty", ConfigKind::F64, 1.0, "Only the neutral penalty of one is supported"},
    {"use_chat_template", ConfigKind::Bool, false, "Raw source translation requires false."},
    {"generation_mode", ConfigKind::String, std::string_view{"auto"},
     "Raw encoder-decoder translation (auto or raw)"},
};

std::int32_t integer_option(internal::ConfigView config, std::string_view name) {
    const auto v = *internal::config_get<std::int64_t>(config, fields, name);
    if (v < INT32_MIN || v > INT32_MAX)
        throw internal::ConfigError(std::string(name) + " must fit signed int32");
    return static_cast<std::int32_t>(v);
}

struct MarianRuntimeConfig {
    int32_t hidden_size;
    int32_t encoder_layers;
    int32_t decoder_layers;
    int32_t max_cache_length;
    int32_t encoder_attention_heads;
    int32_t decoder_attention_heads;
    int32_t head_dim;
    int32_t max_source_positions;
    int32_t encoder_ffn_dim;
    int32_t decoder_ffn_dim;
    int32_t vocab_size;
    int32_t decoder_start_token_id;
    int32_t eos_token_id;
    int32_t pad_token_id;
    bool has_vision_engine;
    bool scale_embedding;
    std::string activation_function;
    std::string precision;
    int32_t tensor_parallel_size;
    std::string tensor_parallel_mode;
    std::string decoder_engine_layout;
};

constexpr std::array<std::string_view, 21> kRuntimeFields = {
    "vocab_size",
    "hidden_size",
    "bos_token_id",
    "eos_token_id",
    "pad_token_id",
    "max_source_positions",
    "encoder_layers",
    "decoder_layers",
    "encoder_ffn_dim",
    "decoder_ffn_dim",
    "encoder_attention_heads",
    "decoder_attention_heads",
    "has_vision_engine",
    "decoder_start_token_id",
    "scale_embedding",
    "activation_function",
    "precision",
    "max_cache_length",
    "decoder_engine_layout",
    "tensor_parallel_size",
    "tensor_parallel_mode",
};

MarianRuntimeConfig parse_runtime_config(const std::string& text) {
    nlohmann::json json;
    try {
        json = nlohmann::json::parse(text);
    } catch (const nlohmann::json::exception& error) {
        throw std::runtime_error("marian invalid runtime.json: " + std::string(error.what()));
    }
    if (!json.is_object() || json.size() != kRuntimeFields.size())
        throw std::runtime_error("marian runtime.json has an unexpected field set");
    for (const auto field : kRuntimeFields) {
        if (!json.contains(std::string(field)))
            throw std::runtime_error("marian runtime.json missing '" + std::string(field) + "'");
    }
    const int32_t hidden_size = json.at("hidden_size").get<int32_t>();
    const int32_t decoder_heads = json.at("decoder_attention_heads").get<int32_t>();
    if (hidden_size <= 0 || decoder_heads <= 0 || hidden_size % decoder_heads != 0)
        throw std::runtime_error("marian runtime.json has invalid attention geometry");
    MarianRuntimeConfig config{
        hidden_size,
        json.at("encoder_layers").get<int32_t>(),
        json.at("decoder_layers").get<int32_t>(),
        json.at("max_cache_length").get<int32_t>(),
        json.at("encoder_attention_heads").get<int32_t>(),
        decoder_heads,
        hidden_size / decoder_heads,
        json.at("max_source_positions").get<int32_t>(),
        json.at("encoder_ffn_dim").get<int32_t>(),
        json.at("decoder_ffn_dim").get<int32_t>(),
        json.at("vocab_size").get<int32_t>(),
        json.at("decoder_start_token_id").get<int32_t>(),
        json.at("eos_token_id").get<int32_t>(),
        json.at("pad_token_id").get<int32_t>(),
        json.at("has_vision_engine").get<bool>(),
        json.at("scale_embedding").get<bool>(),
        json.at("activation_function").get<std::string>(),
        json.at("precision").get<std::string>(),
        json.at("tensor_parallel_size").get<int32_t>(),
        json.at("tensor_parallel_mode").get<std::string>(),
        json.at("decoder_engine_layout").get<std::string>(),
    };
    if (config.hidden_size <= 0 || config.encoder_layers <= 0 || config.decoder_layers <= 0 ||
        config.max_cache_length <= 0 || config.encoder_attention_heads <= 0 ||
        config.decoder_attention_heads <= 0 || config.head_dim <= 0 ||
        config.max_source_positions <= 0 || config.vocab_size <= 0 || config.encoder_ffn_dim <= 0 ||
        config.decoder_ffn_dim <= 0 || config.tensor_parallel_size <= 0 ||
        !config.has_vision_engine || config.decoder_engine_layout != "single" ||
        config.tensor_parallel_mode !=
            (config.tensor_parallel_size > 1 ? "tensor_parallel" : "single") ||
        (config.precision != "fp16" && config.precision != "fp32")) {
        throw std::runtime_error("marian runtime.json contains invalid dimensions");
    }
    for (const auto id :
         {config.pad_token_id, config.eos_token_id, config.decoder_start_token_id}) {
        if (id < 0 || id >= config.vocab_size)
            throw std::runtime_error("marian runtime token ID outside vocabulary");
    }
    return config;
}

std::string tp_engine_section_name(int32_t rank) {
    return "engine.rank" + std::to_string(rank) + ".plan";
}

void check_bound_tensor(const ITrtModule& module, const std::string& name,
                        const std::vector<std::int64_t>& shape, bool input) {
    if (!(input ? module.has_input(name) : module.has_output(name)) ||
        module.tensor_dtype(name) != DType::kFloat32 || module.tensor_shape(name) != shape)
        throw std::runtime_error("marian incompatible external buffer: " + name);
}

int32_t decoder_cache_row_width(const ITrtModule& decoder, const MarianRuntimeConfig& config) {
    if (config.hidden_size % config.tensor_parallel_size != 0)
        throw std::runtime_error("marian KV width is not divisible by tensor parallel size");
    const auto width = config.hidden_size / config.tensor_parallel_size;
    check_bound_tensor(decoder, "encoder_mask", {config.max_source_positions}, true);
    for (int i = 0; i < config.decoder_layers; ++i) {
        for (const char* kv : {"k", "v"}) {
            const auto key = std::string(kv) + "_" + std::to_string(i);
            check_bound_tensor(decoder, "cross_" + key,
                               {config.max_source_positions, config.hidden_size}, true);
            check_bound_tensor(decoder, "cache_" + key, {config.max_cache_length, width}, true);
            check_bound_tensor(decoder, "present_" + key, {1, width}, false);
        }
    }
    return width;
}

void check_cuda(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("marian cross-attention upload failed: ") +
                                 cudaGetErrorString(status));
}

} // namespace

namespace marian {

void validate_runtime_config_json(std::string_view json) {
    (void)parse_runtime_config(std::string(json));
}

} // namespace marian

// ---------------------------------------------------------------------------
// MarianPipeline: encoder-decoder machine translation
// ---------------------------------------------------------------------------

class MarianPipeline final : public internal::IModel, public internal::IConditionalTextGeneration {
  public:
    MarianPipeline(std::unique_ptr<ITrtModule> encoder, std::unique_ptr<ITrtModule> decoder,
                   std::unique_ptr<MarianKvCache> cache, int32_t hidden_size,
                   int32_t num_decoder_layers, int32_t max_enc_seq_len, int32_t vocab_size,
                   int32_t decoder_start_token_id, int32_t eos_token_id, int32_t pad_token_id,
                   cudaStream_t stream, std::shared_ptr<ITokenizer> tokenizer,
                   std::string model_id_str)
        : encoder_(std::move(encoder)), decoder_(std::move(decoder)), cache_(std::move(cache)),
          hidden_size_(hidden_size), num_decoder_layers_(num_decoder_layers),
          max_enc_seq_len_(max_enc_seq_len), vocab_size_(vocab_size),
          decoder_start_token_id_(decoder_start_token_id), eos_token_id_(eos_token_id),
          pad_token_id_(pad_token_id), stream_(stream), tokenizer_(std::move(tokenizer)),
          model_id_(std::move(model_id_str)) {
        cross_kv_bytes_ = static_cast<size_t>(max_enc_seq_len_) *
                          static_cast<size_t>(hidden_size_) * sizeof(float);
        marian::allocate_cross_kv(cross_k_ptrs_, cross_v_ptrs_, num_decoder_layers_,
                                  cross_kv_bytes_);
    }

    const char* task() const noexcept override { return kTask.data(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IConditionalTextGeneration>(*this, fields)};
    }

    TextResult run(const internal::ConditionalTextGenerationRequest& request,
                   internal::ConfigView config) override {
        using internal::config_get;
        internal::validate_config(fields, config);
        if (*config_get<bool>(config, fields, "use_chat_template"))
            throw internal::ConfigError("Marian translation expects an unformatted source");
        const auto requested = integer_option(config, "max_new_tokens");
        const auto max_new = requested > 0 ? requested : 128;
        const auto requested_eos =
            config_get<std::int64_t>(config, fields, "eos_token_id").value_or(-1);
        if (requested_eos < INT32_MIN || requested_eos >= vocab_size_)
            throw internal::ConfigError("marian EOS token is outside the configured vocabulary");
        const auto eos =
            requested_eos < 0 ? eos_token_id_ : static_cast<std::int32_t>(requested_eos);
        (void)integer_option(config, "seed");
        const auto temperature = *config_get<double>(config, fields, "temperature");
        const auto top_p = *config_get<double>(config, fields, "top_p");
        const auto min_p = *config_get<double>(config, fields, "min_p");
        const auto penalty = *config_get<double>(config, fields, "repetition_penalty");
        const auto mode = *config_get<std::string_view>(config, fields, "generation_mode");
        const auto top_k = integer_option(config, "top_k");
        if (!std::isfinite(temperature) || temperature < 0 || top_k < 0 ||
            (temperature > 0 && top_k != 1) || !(top_p >= 0 && top_p <= 1) ||
            !(min_p >= 0 && min_p <= 1) || penalty != 1.0 || (mode != "auto" && mode != "raw"))
            throw internal::ConfigError("marian requires valid raw greedy generation controls");

        std::vector<std::int32_t> input_ids;
        if (const auto* text = std::get_if<std::string_view>(&request.source)) {
            if (text->size() > 256 * 1024 || (!text->empty() && !text->data()))
                throw std::invalid_argument("Marian requires valid source text up to 256 KiB");
            input_ids = tokenizer_->encode(std::string(*text));
        } else {
            const auto ids = std::get<Span<const std::int32_t>>(request.source);
            if (!ids.empty() && (!ids.data() || reinterpret_cast<std::uintptr_t>(ids.data()) %
                                                    alignof(std::int32_t)))
                throw std::invalid_argument("marian source token storage must be aligned");
            // The fixed encoder consumes the same source prefix as the text path.
            const auto count = std::min(ids.size(), static_cast<std::size_t>(max_enc_seq_len_));
            if (count)
                input_ids.assign(ids.data(), ids.data() + count);
        }
        if (input_ids.size() > static_cast<std::size_t>(max_enc_seq_len_))
            input_ids.resize(max_enc_seq_len_);
        if (std::any_of(input_ids.begin(), input_ids.end(),
                        [this](auto id) { return id < 0 || id >= vocab_size_; }))
            throw std::invalid_argument("marian source token is outside the vocabulary");
        if (input_ids.size() < static_cast<std::size_t>(max_enc_seq_len_) &&
            (input_ids.empty() || input_ids.back() != eos_token_id_))
            input_ids.push_back(eos_token_id_);

        run_encoder(input_ids);
        setup_cross_attention();
        auto output_ids = run_decoder(max_new, eos);
        auto text = tokenizer_->decode(output_ids);
        return {std::move(text), std::move(output_ids)};
    }

  private:
    void run_encoder(const std::vector<int32_t>& input_ids) {
        std::vector<int32_t> padded(static_cast<size_t>(max_enc_seq_len_), pad_token_id_);
        size_t copy_len = std::min(input_ids.size(), static_cast<size_t>(max_enc_seq_len_));
        std::memcpy(padded.data(), input_ids.data(), copy_len * sizeof(int32_t));
        actual_enc_len_ = static_cast<int32_t>(copy_len);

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
            throw std::runtime_error("MarianPipeline: encoder has no 'encoder_output'");

        auto& enc_out = it->second;
        if (!enc_out.data || enc_out.dtype != DType::kFloat32 ||
            enc_out.shape != std::vector<int64_t>{max_enc_seq_len_, hidden_size_})
            throw std::runtime_error("MarianPipeline: malformed encoder hidden states");
        encoder_output_host_.resize(cross_kv_bytes_ / sizeof(float));
        std::memcpy(encoder_output_host_.data(), enc_out.data, cross_kv_bytes_);
    }

    void setup_cross_attention() {
        for (int32_t i = 0; i < num_decoder_layers_; ++i) {
            check_cuda(cudaMemcpyAsync(cross_k_ptrs_[static_cast<size_t>(i)].get(),
                                       encoder_output_host_.data(), cross_kv_bytes_,
                                       cudaMemcpyHostToDevice, stream_));
            check_cuda(cudaMemcpyAsync(cross_v_ptrs_[static_cast<size_t>(i)].get(),
                                       encoder_output_host_.data(), cross_kv_bytes_,
                                       cudaMemcpyHostToDevice, stream_));
        }
        check_cuda(cudaStreamSynchronize(stream_));

        std::vector<float> enc_mask_host(static_cast<size_t>(max_enc_seq_len_), -1e9f);
        for (int32_t i = 0; i < actual_enc_len_; ++i)
            enc_mask_host[static_cast<size_t>(i)] = 0.0f;
        size_t mask_bytes = static_cast<size_t>(max_enc_seq_len_) * sizeof(float);
        marian::ensure_encoder_mask(enc_mask_device_, mask_bytes);
        check_cuda(cudaMemcpyAsync(enc_mask_device_.get(), enc_mask_host.data(), mask_bytes,
                                   cudaMemcpyHostToDevice, stream_));
        check_cuda(cudaStreamSynchronize(stream_));

        for (int32_t i = 0; i < num_decoder_layers_; ++i) {
            std::string ck_name = "cross_k_" + std::to_string(i);
            std::string cv_name = "cross_v_" + std::to_string(i);
            decoder_->bind_external(ck_name, cross_k_ptrs_[static_cast<size_t>(i)].get());
            decoder_->bind_external(cv_name, cross_v_ptrs_[static_cast<size_t>(i)].get());
        }
        decoder_->bind_external("encoder_mask", enc_mask_device_.get());
    }

    std::vector<int32_t> run_decoder(int32_t max_new_tokens, int32_t eos_id) {
        cache_->reset();
        cache_->bind_to(*decoder_);

        std::vector<float> logits;
        std::vector<int32_t> output_ids;

        int32_t current_token = decoder_start_token_id_;
        run_decoder_step(current_token, logits);

        for (int32_t step = 0; step < max_new_tokens; ++step) {
            int32_t next_token = argmax(logits);
            output_ids.push_back(next_token);

            if (next_token == eos_id)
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
            throw std::runtime_error("MarianPipeline: no 'logits' output");

        const auto& logits_tensor = it->second;
        if (!logits_tensor.data || logits_tensor.dtype != DType::kFloat32 ||
            logits_tensor.shape != std::vector<int64_t>{1, vocab_size_})
            throw std::runtime_error("MarianPipeline: malformed decoder logits");
        const auto* scores = static_cast<const float*>(logits_tensor.data);
        logits.assign(scores, scores + vocab_size_);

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
    std::unique_ptr<MarianKvCache> cache_;
    int32_t hidden_size_;
    int32_t num_decoder_layers_;
    int32_t max_enc_seq_len_;
    int32_t vocab_size_;
    int32_t decoder_start_token_id_;
    int32_t eos_token_id_;
    int32_t pad_token_id_;
    cudaStream_t stream_;
    std::shared_ptr<ITokenizer> tokenizer_;
    std::string model_id_;

    std::vector<marian::DeviceBuffer> cross_k_ptrs_;
    std::vector<marian::DeviceBuffer> cross_v_ptrs_;
    size_t cross_kv_bytes_{0};

    std::vector<float> encoder_output_host_;
    int32_t actual_enc_len_{0};
    marian::DeviceBuffer enc_mask_device_;
};

ITask* create_marian(const FamilyContext& context) {
    const MarianRuntimeConfig config =
        parse_runtime_config(marian::require_text_section(context.reader, "runtime.json"));
    marian::DistributedRuntimeGroup group =
        marian::initialize_tensor_parallel_group(config.tensor_parallel_size);

    auto encoder = marian::load_engine(
        context.backend, marian::require_section(context.reader, "encoder.plan"), "marian encoder");
    ModuleCreateOptions decoder_options;
    if (config.tensor_parallel_size > 1) {
        decoder_options.distributed_communicator = group.communicator;
        decoder_options.distributed_owner = group.owner;
    }
    const std::string decoder_section = config.tensor_parallel_size > 1
                                            ? tp_engine_section_name(group.rank)
                                            : std::string("engine.plan");
    const auto& decoder_plan = marian::require_section(context.reader, decoder_section);
    auto decoder =
        context.backend.create_module(decoder_plan.data(), decoder_plan.size(), decoder_options);
    if (decoder == nullptr || !decoder->ok())
        throw std::runtime_error("marian failed to load decoder");
    decoder->set_timing_label("marian decoder");

    cudaStream_t stream = decoder->stream();
    const int32_t kv_dim = decoder_cache_row_width(*decoder, config);
    auto cache = std::make_unique<MarianKvCache>(config.decoder_layers, config.max_cache_length,
                                                 kv_dim, stream);
    if (!cache->ok())
        throw std::runtime_error("marian failed to create KV cache");
    auto tokenizer = marian::create_tokenizer(context.reader);

    return new MarianPipeline(std::move(encoder), std::move(decoder), std::move(cache),
                              config.hidden_size, config.decoder_layers,
                              config.max_source_positions, config.vocab_size,
                              config.decoder_start_token_id, config.eos_token_id,
                              config.pad_token_id, stream, std::move(tokenizer), std::string{});
}

} // namespace trtmc

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("marian does not support --kv-cache-size");
    return trtmc::create_marian(context);
}
