/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/molmo2/runtime/preprocess.h"
#include "families/molmo2/runtime/task_inputs.h"
#include "families/molmo2/runtime/tokenizer.h"
#include "trtmc/internal/config.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace trtmc::molmo2 {
namespace {
constexpr std::size_t kMaxTaskTextBytes = 256 * 1024;
void checked(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string("Molmo2 CUDA: ") + cudaGetErrorString(status));
}
class DeviceBuffer {
  public:
    explicit DeviceBuffer(std::size_t bytes) { checked(cudaMalloc(&ptr_, bytes)); }
    ~DeviceBuffer() {
        if (ptr_)
            cudaFree(ptr_);
    }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    void* data() const { return ptr_; }

  private:
    void* ptr_{nullptr};
};
std::vector<char> section(const BundleReader& reader, const char* name) {
    const auto* entry = reader.find_section(name);
    if (!entry || !entry->length)
        throw std::runtime_error(std::string("Molmo2 bundle is missing ") + name);
    return reader.read_section(name);
}
std::unique_ptr<ITrtModule> module(const FamilyContext& context, const char* name) {
    const auto plan = section(context.reader, name);
    auto result = context.backend.create_module(plan.data(), plan.size(), {});
    if (!result || !result->ok())
        throw std::runtime_error(std::string("Molmo2 failed to load ") + name);
    return result;
}
double milliseconds(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
        .count();
}

class Pipeline final : public ITextGeneration,
                       public IVisionLanguageGeneration,
                       public internal::IModel,
                       public internal::ITextContinuation,
                       public internal::IImagesTextToText {
  public:
    explicit Pipeline(const FamilyContext& context) : primary_(context.reader.info().task) {
        if (primary_ != IVisionLanguageGeneration::kTask &&
            primary_ != internal::IImagesTextToText::kTask)
            throw std::invalid_argument("unsupported Molmo2 bundle Task");
        const auto bytes = section(context.reader, "runtime.json");
        const auto config = nlohmann::json::parse(bytes.begin(), bytes.end());
        layers_ = positive(config, "num_layers");
        hidden_ = positive(config, "hidden_size");
        kv_dim_ = positive(config, "kv_dim");
        max_length_ = positive(config, "max_sequence_length");
        vocab_ = positive(config, "vocab_size");
        embedding_rows_ = positive(config, "embedding_rows");
        bos_ = integer(config, "bos_token_id", 0);
        eos_ = integer(config, "eos_token_id", 0);
        const auto precision = config.at("precision").get<std::string>();
        if (precision != "bf16" && precision != "fp32")
            throw std::runtime_error("Molmo2 invalid precision");
        if (bos_ >= embedding_rows_ || eos_ >= vocab_ || vocab_ > embedding_rows_ ||
            layers_ > INT32_MAX / 2 || max_length_ > INT32_MAX / 2 || config.at("max_crops") != 8)
            throw std::runtime_error("Molmo2 invalid tokenizer or crop contract");
        cache_dtype_ = precision == "bf16" ? DType::kBFloat16 : DType::kFloat32;
        element_bytes_ = dtype_size(cache_dtype_);
        const auto embedding_bytes =
            static_cast<std::uint64_t>(embedding_rows_) * hidden_ * sizeof(float);
        const auto* embedding_info = context.reader.find_section("embedding.f32");
        if (!embedding_info || embedding_bytes > static_cast<std::uint64_t>(PTRDIFF_MAX) ||
            embedding_info->length != embedding_bytes)
            throw std::runtime_error("Molmo2 embedding table size mismatch");
        auto embedding = section(context.reader, "embedding.f32");
        embedding_.resize(embedding.size() / sizeof(float));
        std::memcpy(embedding_.data(), embedding.data(), embedding.size());
        embedding.clear();
        embedding.shrink_to_fit();
        const auto tokenizer = section(context.reader, "tokenizer.json");
        tokenizer_ = CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false);
        // Two-profile engines serve prompts with profile 0 and one-row decode
        // steps with profile 1; older single-profile bundles use one context.
        const auto profiles =
            config.contains("decoder_profiles") ? positive(config, "decoder_profiles") : 1;
        if (profiles != 1 && profiles != 2)
            throw std::runtime_error("Molmo2 expects one or two decoder profiles");
        if (profiles == 2) {
            const auto plan = section(context.reader, "engine.plan");
            auto dual = context.backend.create_dual_profile_modules(plan.data(), plan.size(), {});
            if (!dual.prefill || !dual.prefill->ok() || !dual.decode || !dual.decode->ok())
                throw std::runtime_error("Molmo2 failed to load the two-profile decoder");
            decoder_ = std::move(dual.prefill);
            decode_ = std::move(dual.decode);
        } else {
            decoder_ = module(context, "engine.plan");
        }
        vision_ = module(context, "vision.plan");
        check_decoder(*decoder_);
        if (decode_)
            check_decoder(*decode_);
        for (int i = 0; i < layers_; ++i)
            for (int which = 0; which < 2; ++which) {
                auto buffer = std::make_unique<DeviceBuffer>(cache_capacity());
                caches_.push_back(std::move(buffer));
            }
    }
    const char* task() const noexcept override { return primary_.c_str(); }
    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImagesTextToText>(*this, fields),
                internal::bind<internal::ITextContinuation>(*this, fields)};
    }
    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView options) override {
        auto cfg = task_config(options, max_length_);
        if (auto* prompt = std::get_if<std::string_view>(&request.prefix)) {
            if (prompt->empty() || !prompt->data() || prompt->size() > kMaxTaskTextBytes)
                throw std::invalid_argument("Molmo2 expects nonempty text up to 256 KiB");
            tokenizer_->validate_prompt_size(prompt->size(), max_length_);
            return generate_text(std::string(*prompt), cfg, true);
        }
        const auto ids = std::get<Span<const std::int32_t>>(request.prefix);
        if (ids.empty())
            throw std::invalid_argument("Molmo2 requires at least one input token ID");
        validate_length(ids.size(), cfg.max_new_tokens);
        if (!aligned(ids.data()) || !std::all_of(ids.begin(), ids.end(), [&](int id) {
                return id >= 0 && id < embedding_rows_ && !media_id(id);
            }))
            throw std::invalid_argument("Molmo2 requires input IDs in the embedding vocabulary");
        std::lock_guard<std::mutex> lock(mutex_);
        return generate_ids({ids.begin(), ids.end()}, {}, cfg);
    }
    TextResult run(const internal::ImagesTextToTextRequest& request,
                   internal::ConfigView options) override {
        const auto cfg = task_config(options, max_length_);
        if (!request.tools.empty() || request.messages.size() != 1 ||
            !aligned(request.messages.data()))
            throw std::invalid_argument("Molmo2 expects a single image and user prompt");
        const auto& msg = request.messages[0];
        if (msg.role != internal::MessageRole::User || msg.parts.size() != 2 ||
            !aligned(msg.parts.data()))
            throw std::invalid_argument("Molmo2 expects one user image followed by text");
        const auto* image = std::get_if<internal::ImageView>(&msg.parts[0]);
        const auto* text = std::get_if<internal::TextPartView>(&msg.parts[1]);
        if (!image || !image->data || !image->height || !image->width || image->height > 32768 ||
            image->width > 32768 || image->channels != 3 || !text || text->text.empty() ||
            !text->text.data() || text->text.size() > kMaxTaskTextBytes)
            throw std::invalid_argument("Molmo2 expects contiguous RGB and a nonempty user prompt");
        const auto count = static_cast<std::size_t>(image->height) * image->width * 3;
        tokenizer_->validate_prompt_size(text->text.size(), max_length_);
        if (image->format == internal::ImageFormat::Float32 &&
            image->byte_size == count * sizeof(float) &&
            aligned(static_cast<const float*>(image->data)))
            return generate_image(std::string(text->text), static_cast<const float*>(image->data),
                                  image->height, image->width, cfg, true);
        if (image->format != internal::ImageFormat::UInt8 || image->byte_size != count)
            throw std::invalid_argument("Molmo2 expects contiguous RGB bytes or normalized FP32");
        return generate_image(std::string(text->text),
                              static_cast<const std::uint8_t*>(image->data), image->height,
                              image->width, cfg, true);
    }
    std::int32_t default_max_new_tokens() const override { return 128; }

    TextResult generate(const std::string& prompt, const TextGenerationConfig& cfg) override {
        return generate_text(prompt, cfg, false);
    }

    TextResult generate(const std::string& prompt, const float* pixels, int height, int width,
                        const TextGenerationConfig& cfg) override {
        return generate_image(prompt, pixels, height, width, cfg);
    }

  private:
    TextResult generate_text(const std::string& prompt, const TextGenerationConfig& cfg,
                             bool semantic) {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_generation(cfg);
        if (prompt.empty())
            throw std::invalid_argument("Molmo2 requires a nonempty prompt");
        tokenizer_->validate_prompt_size(prompt.size(), max_length_);
        auto ids = tokenizer_->encode(cfg.use_chat_template ? chat(prompt) : prompt);
        if (semantic)
            validate_text_media(ids);
        if (ids.empty() || ids.front() != bos_)
            ids.insert(ids.begin(), bos_);
        return generate_ids(ids, {}, cfg);
    }

    template <class Pixel>
    TextResult generate_image(const std::string& prompt, const Pixel* pixels, int height, int width,
                              const TextGenerationConfig& cfg, bool semantic = false) {
        std::lock_guard<std::mutex> lock(mutex_);
        validate_generation(cfg);
        if (prompt.empty())
            throw std::invalid_argument("Molmo2 requires a nonempty prompt");
        const auto started = std::chrono::steady_clock::now();
        tokenizer_->validate_prompt_size(prompt.size(), max_length_);
        const auto formatted = chat(prompt);
        if (semantic)
            validate_text_media(tokenizer_->encode(formatted));
        auto image = preprocess(pixels, height, width);
        auto ids = tokenizer_->encode(image_prompt(image) + formatted);
        ids.insert(ids.begin(), bos_);
        validate_length(ids.size(), cfg.max_new_tokens);
        const int pooled = static_cast<int>(image.pooling.size() / 4);
        TensorMap inputs{
            {"pixels", {image.pixels.data(), {image.crops, 729, 588}, DType::kFloat32}},
            {"pooling", {image.pooling.data(), {pooled, 4}, DType::kInt32}},
        };
        const auto outputs = vision_->forward(inputs);
        const auto& value = outputs.at("features");
        if (!aligned(static_cast<const float*>(value.data)) || value.dtype != DType::kFloat32 ||
            value.shape != std::vector<std::int64_t>{pooled, hidden_})
            throw std::runtime_error("Molmo2 invalid vision feature tensor");
        const auto* begin = static_cast<const float*>(value.data);
        std::vector<float> features(begin, begin + static_cast<std::size_t>(pooled) * hidden_);
        auto result = generate_ids(ids, features, cfg);
        result.setup_ms = milliseconds(started) - result.prefill_ms - result.decode_ms;
        return result;
    }

    static bool media_id(int id) { return is_image_token(id) || id == 151941 || id == 151945; }
    static void validate_text_media(const std::vector<std::int32_t>& ids) {
        if (std::any_of(ids.begin(), ids.end(), media_id))
            throw std::invalid_argument("Molmo2 inserts its media tokens from the supplied image");
    }
    static int integer(const nlohmann::json& config, const char* name, int minimum) {
        const auto& value = config.at(name);
        if (!value.is_number_integer() || value < minimum || value > INT32_MAX)
            throw std::runtime_error(std::string("Molmo2 invalid runtime dimension: ") + name);
        return value.get<int>();
    }
    static int positive(const nlohmann::json& config, const char* name) {
        return integer(config, name, 1);
    }
    bool valid_logits(const ITrtModule& decoder) const {
        const auto shape = decoder.tensor_shape("logits");
        return decoder.has_output("logits") && decoder.tensor_dtype("logits") == DType::kFloat32 &&
               (shape == std::vector<std::int64_t>{vocab_} ||
                shape == std::vector<std::int64_t>{1, vocab_});
    }
    void check_decoder(const ITrtModule& decoder) const {
        if (!valid_logits(decoder))
            throw std::runtime_error("Molmo2 decoder logits contract mismatch");
        for (int i = 0; i < layers_; ++i)
            for (const auto* suffix : {"k_", "v_"}) {
                const auto tail = std::string(suffix) + std::to_string(i);
                const auto past = "past_" + tail, next = "new_" + tail;
                const auto input = decoder.tensor_shape(past), output = decoder.tensor_shape(next);
                if (!decoder.has_input(past) || decoder.tensor_dtype(past) != cache_dtype_ ||
                    !decoder.has_output(next) || decoder.tensor_dtype(next) != cache_dtype_ ||
                    input.size() != 2 || input[0] < 1 || input[0] > max_length_ + 1 ||
                    input[1] != kv_dim_ || output.size() != 2 || output[0] < 1 ||
                    output[1] != kv_dim_)
                    throw std::runtime_error("Molmo2 decoder KV contract mismatch");
            }
    }
    static std::string chat(const std::string& prompt) {
        return "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n";
    }
    static void validate_generation(const TextGenerationConfig& cfg) {
        if (cfg.max_new_tokens < 1 || cfg.top_k != 1 || cfg.top_p != 1 || cfg.min_p != 0 ||
            cfg.temperature < 0 || cfg.repetition_penalty != 1 || !cfg.system_prompt.empty() ||
            !cfg.lora_adapter_id.empty())
            throw std::invalid_argument(
                "Molmo2 currently supports greedy generation without system or LoRA overrides");
    }
    void validate_length(std::size_t size, int generated) const {
        if (generated <= 0 || generated >= max_length_ || size == 0 ||
            size > static_cast<std::size_t>(max_length_ - generated))
            throw internal::ConfigError(
                "Molmo2 prompt plus max_new_tokens exceeds the bundle sequence limit");
    }
    std::size_t cache_capacity() const {
        return static_cast<std::size_t>(max_length_ + 1) * kv_dim_ * element_bytes_;
    }
    std::vector<float> step(const std::vector<std::int32_t>& ids,
                            const std::vector<float>& features, int past) {
        const int n = static_cast<int>(ids.size());
        auto& decoder = n == 1 && decode_ ? *decode_ : *decoder_;
        std::vector<float> embeds(static_cast<std::size_t>(n) * hidden_);
        std::size_t feature = 0;
        for (int i = 0; i < n; ++i) {
            if (ids[i] < 0 || ids[i] >= embedding_rows_)
                throw std::invalid_argument("Molmo2 token ID outside embedding table");
            auto* destination = embeds.data() + static_cast<std::size_t>(i) * hidden_;
            std::copy_n(embedding_.data() + static_cast<std::size_t>(ids[i]) * hidden_, hidden_,
                        destination);
            if (ids[i] == 151938 && !features.empty()) {
                if (feature + hidden_ > features.size())
                    throw std::runtime_error("Molmo2 missing image features");
                for (int j = 0; j < hidden_; ++j)
                    destination[j] += features[feature++];
            }
        }
        if (feature != features.size())
            throw std::runtime_error("Molmo2 unused image features");
        std::vector<std::int32_t> positions(n);
        std::iota(positions.begin(), positions.end(), past);
        auto mask = attention_mask(ids, past);
        for (int layer = 0; layer < layers_; ++layer)
            for (int which = 0; which < 2; ++which) {
                const auto name = (which == 0 ? "past_k_" : "past_v_") + std::to_string(layer);
                const std::vector<std::int64_t> expected{past + 1, kv_dim_};
                if (decoder.input_is_dynamic(name)) {
                    const auto low = decoder.input_profile_shape(name, decoder.profile_idx(),
                                                                 ProfileShapeSelector::kMin);
                    const auto high = decoder.input_profile_shape(name, decoder.profile_idx(),
                                                                  ProfileShapeSelector::kMax);
                    if (low.size() != 2 || high.size() != 2 || low[1] != kv_dim_ ||
                        high[1] != kv_dim_ || low[0] < 1 || low[0] > past + 1 || high[0] < past + 1)
                        throw std::runtime_error("Molmo2 past KV extent exceeds decoder profile");
                } else if (decoder.tensor_shape(name) != expected) {
                    throw std::runtime_error(
                        "Molmo2 static past KV tensor has an incompatible extent");
                }
                decoder.bind_external(name, caches_[2 * layer + which]->data(),
                                      {past + 1, kv_dim_});
            }
        TensorMap inputs{
            {"embeddings", {embeds.data(), {n, hidden_}, DType::kFloat32}},
            {"positions", {positions.data(), {n}, DType::kInt32}},
            {"attention_mask", {mask.data(), {1, n, past + 1 + n}, DType::kFloat32}},
        };
        std::vector<float> logits(vocab_);
        try {
            decoder.forward_async(inputs);
            for (int layer = 0; layer < layers_; ++layer)
                for (int which = 0; which < 2; ++which) {
                    const auto name = (which == 0 ? "new_k_" : "new_v_") + std::to_string(layer);
                    auto* destination =
                        static_cast<char*>(caches_[2 * layer + which]->data()) +
                        static_cast<std::size_t>(past + 1) * kv_dim_ * element_bytes_;
                    auto* source = decoder.device_ptr(name);
                    const auto shape = decoder.tensor_shape(name);
                    if (!source || !decoder.has_output(name) ||
                        decoder.tensor_dtype(name) != cache_dtype_ || shape.size() != 2 ||
                        shape[0] < n || shape[1] != kv_dim_)
                        throw std::runtime_error("Molmo2 insufficient new KV storage");
                    checked(cudaMemcpyAsync(destination, source,
                                            static_cast<std::size_t>(n) * kv_dim_ * element_bytes_,
                                            cudaMemcpyDeviceToDevice, decoder.stream()));
                }
            auto* source = decoder.device_ptr("logits");
            if (!source || !valid_logits(decoder))
                throw std::runtime_error("Molmo2 invalid logits storage");
            checked(cudaMemcpyAsync(logits.data(), source, logits.size() * sizeof(float),
                                    cudaMemcpyDeviceToHost, decoder.stream()));
            checked(cudaStreamSynchronize(decoder.stream()));
        } catch (...) {
            // Keep host inputs and outputs alive until outstanding copies have completed.
            (void)cudaStreamSynchronize(decoder.stream());
            throw;
        }
        if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("Molmo2 produced nonfinite logits");
        return logits;
    }
    TextResult generate_ids(const std::vector<std::int32_t>& ids,
                            const std::vector<float>& features, const TextGenerationConfig& cfg) {
        validate_length(ids.size(), cfg.max_new_tokens);
        decoder_->reset_execution_context();
        if (decode_)
            decode_->reset_execution_context();
        for (const auto& buffer : caches_)
            checked(cudaMemsetAsync(buffer->data(), 0, cache_capacity(), decoder_->stream()));
        auto started = std::chrono::steady_clock::now();
        auto logits = step(ids, features, 0);
        TextResult result;
        result.prefill_ms = milliseconds(started);
        int past = static_cast<int>(ids.size());
        const int eos = cfg.eos_token_id >= 0 ? cfg.eos_token_id : eos_;
        started = std::chrono::steady_clock::now();
        for (int i = 0; i < cfg.max_new_tokens; ++i) {
            const auto token = static_cast<std::int32_t>(
                std::max_element(logits.begin(), logits.end()) - logits.begin());
            result.token_ids.push_back(token);
            if (token == eos || i + 1 == cfg.max_new_tokens)
                break;
            logits = step({token}, {}, past++);
        }
        result.decode_ms = milliseconds(started);
        auto decoded = result.token_ids;
        if (!decoded.empty() && decoded.back() == eos)
            decoded.pop_back();
        result.text = tokenizer_->decode(decoded);
        return result;
    }
    int layers_{0}, hidden_{0}, kv_dim_{0}, max_length_{0}, vocab_{0}, embedding_rows_{0}, bos_{0},
        eos_{0};
    std::size_t element_bytes_{0};
    std::string primary_;
    DType cache_dtype_{DType::kFloat32};
    std::vector<float> embedding_;
    std::unique_ptr<ITokenizer> tokenizer_;
    std::unique_ptr<ITrtModule> decoder_, decode_, vision_;
    std::vector<std::unique_ptr<DeviceBuffer>> caches_;
    std::mutex mutex_;
};
} // namespace
ITask* create(const FamilyContext& context) {
    return new Pipeline(context);
}
} // namespace trtmc::molmo2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("molmo2 does not support --kv-cache-size");
    return trtmc::molmo2::create(context);
}
