/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/deepseek_v32/runtime/tokenizer.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc::deepseek_v32 {
namespace {

using Bytes = std::vector<char>;
using Json = nlohmann::json;
using Names = std::unordered_map<std::string, std::string>;

template <class T>
T read(const char* source) {
    T value;
    std::memcpy(&value, source, sizeof(T));
    return value;
}

template <class T>
void write(char* target, T value) {
    std::memcpy(target, &value, sizeof(T));
}

float expand_bf16(std::uint16_t value) {
    const auto bits = static_cast<std::uint32_t>(value) << 16;
    float result;
    std::memcpy(&result, &bits, sizeof(result));
    return result;
}

float bf16(const char* source) {
    return expand_bf16(read<std::uint16_t>(source));
}

std::uint16_t round_bf16(float value) {
    std::uint32_t bits;
    std::memcpy(&bits, &value, sizeof(bits));
    return static_cast<std::uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

float fp8(unsigned char bits) {
    const auto exponent = (bits & 0x78U) >> 3;
    const auto mantissa = bits & 0x07U;
    if (exponent == 15 && mantissa == 7)
        return std::numeric_limits<float>::quiet_NaN();
    const float sign = (bits & 0x80U) ? -1.0F : 1.0F;
    if (exponent == 0)
        return sign * std::ldexp(static_cast<float>(mantissa), -9);
    return sign *
           std::ldexp(1.0F + static_cast<float>(mantissa) * 0.125F, static_cast<int>(exponent) - 7);
}

struct HostTensor {
    Bytes bytes;
    std::vector<std::int64_t> shape;
    DType dtype{DType::kFloat32};

    Tensor view() { return {bytes.data(), shape, dtype}; }

    void append(const Tensor& rows) {
        if (rows.data == nullptr || rows.nbytes() == 0 || rows.shape.empty())
            throw std::runtime_error("empty DeepSeek engine output");
        const auto* data = static_cast<const char*>(rows.data);
        if (shape.empty()) {
            shape = rows.shape;
            dtype = rows.dtype;
        } else {
            if (dtype != rows.dtype || shape.size() != rows.shape.size() ||
                !std::equal(shape.begin() + 1, shape.end(), rows.shape.begin() + 1))
                throw std::runtime_error("DeepSeek cache tensor layout changed between calls");
            shape.front() += rows.shape.front();
        }
        bytes.insert(bytes.end(), data, data + rows.nbytes());
    }
};

HostTensor copy(const Tensor& tensor) {
    HostTensor result;
    result.append(tensor);
    return result;
}

struct Weight {
    std::string shard;
    std::uint64_t offset;
    std::uint64_t length;
    std::vector<std::int64_t> shape;
    std::string dtype;
};

struct Layer {
    Names projection;
    Names attention;
    Names mlp;
    std::vector<Names> experts;
};

struct Cache {
    HostTensor latent;
    HostTensor rope;
    HostTensor index;
};

class Decoder final : public ITextGeneration, public ITextGenerationRequestDefaults {
  public:
    explicit Decoder(const FamilyContext& context) : bundle_(context.reader) {
        const auto bytes = bundle_.read_section("runtime.json");
        const auto meta = Json::parse(bytes.begin(), bytes.end());
        capacity_ = dimension(meta, "capacity", 4096);
        chunk_ = dimension(meta, "prefill_rows", 64);
        topk_ = dimension(meta, "topk", 4096);
        rope_width_ = dimension(meta, "rope_width", 256);
        hidden_ = dimension(meta, "hidden", 16384);
        vocab_ = dimension(meta, "vocab", 262144);
        routed_ = dimension(meta, "routed", 32);
        bos_ = meta.at("bos").get<int>();
        eos_ = meta.at("eos").get<int>();
        if (bos_ < 0 || bos_ >= vocab_ || eos_ < 0 || eos_ >= vocab_)
            throw std::runtime_error("invalid DeepSeek stop token metadata");
        const auto block = meta.at("block").get<std::array<int, 2>>();
        block_rows_ = block[0];
        block_cols_ = block[1];
        if (block_rows_ <= 0 || block_cols_ <= 0 || block_rows_ > 256 || block_cols_ > 256)
            throw std::runtime_error("invalid DeepSeek FP8 block geometry");
        for (const auto& [name, value] : meta.at("weights").items()) {
            Weight item{value.at("shard"), value.at("offset"), value.at("length"),
                        value.at("shape"), value.at("dtype")};
            const auto* part = bundle_.find_section(item.shard);
            if (!part || item.offset > part->length || item.length > part->length - item.offset ||
                item.shape.empty() || item.shape.size() > 2 ||
                std::any_of(item.shape.begin(), item.shape.end(),
                            [](auto d) { return d <= 0 || d > 262144; }))
                throw std::runtime_error("invalid DeepSeek weight view " + name);
            weights_.emplace(name, std::move(item));
        }
        for (const auto& value : meta.at("layers")) {
            layers_.push_back(
                {value.at("project"), value.at("attention"), value.at("mlp"), value.at("experts")});
        }
        if (layers_.empty() || layers_.size() > 128)
            throw std::runtime_error("invalid DeepSeek layer inventory");
        for (const std::string name :
             {"project", "attention", "sparse", "dense", "router", "expert", "head"}) {
            if (name == "sparse" && capacity_ <= topk_)
                continue;
            const auto serialized = bundle_.read_section(name + ".plan");
            auto module = context.backend.create_module(serialized.data(), serialized.size(), {});
            if (!module || !module->ok())
                throw std::runtime_error("could not load DeepSeek engine " + name);
            modules_.emplace(name, std::move(module));
        }
        cos_ = bundle_.read_section("cos.bin");
        sin_ = bundle_.read_section("sin.bin");
        const auto rotary_bytes = static_cast<std::size_t>(capacity_) * rope_width_ * sizeof(float);
        if (cos_.size() != rotary_bytes || sin_.size() != rotary_bytes)
            throw std::runtime_error("invalid DeepSeek rotary table length");
        const auto tokenizer = bundle_.read_section("tokenizer.json");
        tokenizer_ = CreateBpeTokenizer(tokenizer.data(), tokenizer.size(), false);
        for (unsigned value = 0; value < fp8_table_.size(); ++value)
            fp8_table_[value] = fp8(static_cast<unsigned char>(value));
    }

    std::int32_t default_max_new_tokens() const override { return 128; }

    TextResult generate(const std::string& prompt, const TextGenerationConfig& config) override {
        return generate_impl(prompt, config, false);
    }

    TextResult generate_with_default_limit(const std::string& prompt,
                                           TextGenerationConfig config) override {
        return generate_impl(prompt, config, true);
    }

  private:
    TextResult generate_impl(const std::string& prompt, const TextGenerationConfig& config,
                             bool use_default_limit) {
        std::scoped_lock lock(mutex_);
        if (config.top_k != 1 || config.top_p != 1.0F || config.min_p != 0.0F ||
            config.repetition_penalty != 1.0F || config.use_chat_template ||
            !config.system_prompt.empty() || !config.lora_adapter_id.empty() ||
            config.max_new_tokens <= 0)
            throw std::invalid_argument(
                "DeepSeek V3.2 supports greedy continuation with a raw prompt");
        const auto stop = config.eos_token_id >= 0 ? config.eos_token_id : eos_;
        auto tokens = tokenizer_->encode(prompt);
        if (tokens.empty() || tokens.front() != bos_)
            tokens.insert(tokens.begin(), bos_);
        if (tokens.size() >= static_cast<std::size_t>(capacity_))
            throw std::invalid_argument("DeepSeek request exceeds the bundle's context capacity");
        const auto room = capacity_ - static_cast<int>(tokens.size());
        const auto limit =
            use_default_limit ? std::min(default_max_new_tokens(), room) : config.max_new_tokens;
        if (limit > room)
            throw std::invalid_argument("DeepSeek request exceeds the bundle's context capacity");

        std::vector<Cache> cache(layers_.size());
        TextResult result;
        HostTensor last;
        int position = 0;
        for (std::size_t first = 0; first < tokens.size(); first += chunk_) {
            const auto end = std::min(first + static_cast<std::size_t>(chunk_), tokens.size());
            last = run_rows(tokens.data() + first, static_cast<int>(end - first), position, cache);
            position += static_cast<int>(end - first);
        }
        for (int i = 0; i < limit; ++i) {
            const auto next = next_token(last);
            if (next == stop)
                break;
            result.token_ids.push_back(next);
            if (i + 1 < limit)
                last = run_rows(&next, 1, position++, cache);
        }
        result.text = tokenizer_->decode(result.token_ids);
        return result;
    }

    static int dimension(const Json& meta, const char* name, int maximum) {
        const auto value = meta.at(name).get<int>();
        if (value <= 0 || value > maximum)
            throw std::runtime_error(std::string("invalid DeepSeek dimension ") + name);
        return value;
    }

    Bytes raw(const Weight& item) const {
        return bundle_.read_section_range(item.shard, item.offset, item.length);
    }

    float scale_at(const Weight& item, const Bytes& bytes, std::size_t index) const {
        if (item.dtype == "F32") {
            if (index >= bytes.size() / sizeof(float))
                throw std::runtime_error("DeepSeek FP8 scale array is truncated");
            return read<float>(bytes.data() + index * sizeof(float));
        }
        if ((item.dtype == "F8_E8M0" || item.dtype == "F8_E8M0FNU") && index < bytes.size())
            return std::ldexp(1.0F, static_cast<unsigned char>(bytes[index]) - 127);
        throw std::runtime_error("unsupported DeepSeek FP8 inverse scale representation");
    }

    HostTensor load_weight(const std::string& name, const TensorInfo& binding) const {
        const auto& item = weights_.at(name);
        if (item.shape != binding.shape)
            throw std::runtime_error("DeepSeek weight shape mismatch for " + name);
        auto raw_bytes = raw(item);
        Tensor shape{nullptr, item.shape, binding.dtype};
        const auto count = shape.numel();
        if (item.dtype == "BF16" && binding.dtype == DType::kBFloat16 &&
            raw_bytes.size() == count * 2)
            return {std::move(raw_bytes), item.shape, binding.dtype};
        if (item.dtype == "F32" && binding.dtype == DType::kFloat32 &&
            raw_bytes.size() == count * 4)
            return {std::move(raw_bytes), item.shape, binding.dtype};

        Bytes output(shape.nbytes());
        if (item.dtype == "F8_E4M3" && item.shape.size() == 2 && raw_bytes.size() == count &&
            binding.dtype == DType::kBFloat16) {
            const auto& scales = weights_.at(name + "_scale_inv");
            const auto scale_bytes = raw(scales);
            const auto height = static_cast<std::size_t>(item.shape[0]);
            const auto width = static_cast<std::size_t>(item.shape[1]);
            const auto scale_cols = (width + block_cols_ - 1) / block_cols_;
            const auto scale_rows = (height + block_rows_ - 1) / block_rows_;
            if (scales.shape != std::vector<std::int64_t>{static_cast<std::int64_t>(scale_rows),
                                                          static_cast<std::int64_t>(scale_cols)})
                throw std::runtime_error("unexpected DeepSeek FP8 inverse scale grid");
            for (std::size_t row = 0; row < height; ++row) {
                for (std::size_t column = 0; column < width; column += block_cols_) {
                    const auto scale =
                        scale_at(scales, scale_bytes,
                                 (row / block_rows_) * scale_cols + column / block_cols_);
                    if (!std::isfinite(scale) || scale <= 0.0F)
                        throw std::runtime_error("invalid DeepSeek FP8 inverse scale");
                    const auto end = std::min(column + block_cols_, width);
                    for (auto col = column; col < end; ++col) {
                        const auto index = row * width + col;
                        const auto code = static_cast<unsigned char>(raw_bytes[index]);
                        write(output.data() + index * 2, round_bf16(fp8_table_[code] * scale));
                    }
                }
            }
        } else if (item.dtype == "F32" && raw_bytes.size() == count * 4 &&
                   binding.dtype == DType::kBFloat16) {
            for (std::size_t i = 0; i < count; ++i)
                write(output.data() + i * 2, round_bf16(read<float>(raw_bytes.data() + i * 4)));
        } else if (item.dtype == "BF16" && raw_bytes.size() == count * 2 &&
                   binding.dtype == DType::kFloat32) {
            for (std::size_t i = 0; i < count; ++i)
                write(output.data() + i * 4, bf16(raw_bytes.data() + i * 2));
        } else {
            throw std::runtime_error("unsupported DeepSeek weight dtype for " + name);
        }
        return {std::move(output), item.shape, binding.dtype};
    }

    TensorMap forward(const std::string& engine, const Names& names, TensorMap input) {
        auto& module = *modules_.at(engine);
        std::vector<HostTensor> storage;
        storage.reserve(names.size());
        for (const auto& binding : module.input_info()) {
            const auto found = names.find(binding.name);
            if (found != names.end()) {
                storage.push_back(load_weight(found->second, binding));
                input.emplace(found->first, storage.back().view());
            }
        }
        return module.forward(input);
    }

    HostTensor embed(const int* ids, int count) const {
        const auto& item = weights_.at("model.embed_tokens.weight");
        const auto row_bytes = static_cast<std::size_t>(hidden_) * 2;
        if (item.dtype != "BF16" || item.shape != std::vector<std::int64_t>{vocab_, hidden_})
            throw std::runtime_error("invalid DeepSeek embeddings");
        HostTensor result{Bytes(count * row_bytes), {count, hidden_}, DType::kBFloat16};
        for (int i = 0; i < count; ++i) {
            if (ids[i] < 0 || ids[i] >= vocab_)
                throw std::invalid_argument("DeepSeek input token out of range");
            const auto offset = static_cast<std::size_t>(ids[i]) * row_bytes;
            if (offset > item.length || row_bytes > item.length - offset)
                throw std::runtime_error("DeepSeek embeddings are truncated");
            const auto row =
                bundle_.read_section_range(item.shard, item.offset + offset, row_bytes);
            std::memcpy(result.bytes.data() + i * row_bytes, row.data(), row_bytes);
        }
        return result;
    }

    HostTensor run_rows(const int* ids, int count, int position, std::vector<Cache>& cache) {
        auto hidden = embed(ids, count);
        const auto offset = static_cast<std::size_t>(position) * rope_width_ * sizeof(float);
        const int keys = position + count;
        std::vector<std::int32_t> mask(static_cast<std::size_t>(count) * keys);
        for (int row = 0; row < count; ++row)
            std::fill_n(mask.data() + row * keys, position + row + 1, 1);
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            const auto& layer = layers_[i];
            const auto projected =
                forward("project", layer.projection,
                        {
                            {"hidden", hidden.view()},
                            {"cos", {cos_.data() + offset, {count, rope_width_}, DType::kFloat32}},
                            {"sin", {sin_.data() + offset, {count, rope_width_}, DType::kFloat32}},
                        });
            auto& context = cache[i];
            context.latent.append(projected.at("latent"));
            context.rope.append(projected.at("rope_k"));
            context.index.append(projected.at("ix_k_out"));
            TensorMap input{
                {"hidden", hidden.view()},
                {"content_q", projected.at("content_q")},
                {"rope_q", projected.at("rope_q")},
                {"latent", context.latent.view()},
                {"rope_k", context.rope.view()},
                {"valid_mask", {mask.data(), {count, keys}, DType::kInt32}},
            };
            const auto sparse = keys > topk_;
            if (sparse) {
                input.emplace("ix_q", projected.at("ix_q_out"));
                input.emplace("ix_k", context.index.view());
                input.emplace("coefficient", projected.at("coefficient"));
            }
            hidden =
                copy(forward(sparse ? "sparse" : "attention", layer.attention, std::move(input))
                         .at("next_hidden"));
            if (layer.experts.empty()) {
                hidden = copy(
                    forward("dense", layer.mlp, {{"hidden", hidden.view()}}).at("next_hidden"));
            } else {
                mix_experts(hidden, layer);
            }
        }
        return hidden;
    }

    void mix_experts(HostTensor& hidden, const Layer& layer) {
        const auto routing = forward("router", layer.mlp, {{"hidden", hidden.view()}});
        const auto& ids = routing.at("ids");
        const auto& probabilities = routing.at("probabilities");
        const auto& normalized = routing.at("normalized");
        const auto& shared = routing.at("shared");
        const auto count = static_cast<std::size_t>(hidden.shape.front());
        const auto row_bytes = static_cast<std::size_t>(hidden_) * 2;
        if (ids.numel() != count * routed_ || ids.dtype != DType::kInt32 ||
            probabilities.numel() != ids.numel() || probabilities.dtype != DType::kFloat32 ||
            normalized.nbytes() != hidden.bytes.size() || shared.nbytes() != hidden.bytes.size())
            throw std::runtime_error("invalid DeepSeek router output");
        using Route = std::pair<std::size_t, float>;
        std::vector<std::vector<Route>> expert_rows(layer.experts.size());
        for (std::size_t row = 0; row < count; ++row) {
            for (int rank = 0; rank < routed_; ++rank) {
                const auto index = row * routed_ + rank;
                const auto id = read<std::int32_t>(static_cast<const char*>(ids.data) + index * 4);
                const auto probability =
                    read<float>(static_cast<const char*>(probabilities.data) + index * 4);
                if (id < 0 || static_cast<std::size_t>(id) >= layer.experts.size() ||
                    !std::isfinite(probability))
                    throw std::runtime_error("invalid DeepSeek expert assignment");
                expert_rows[id].emplace_back(row, probability);
            }
        }
        std::vector<std::uint16_t> mixture(count * hidden_, 0);
        for (std::size_t id = 0; id < expert_rows.size(); ++id) {
            const auto& rows = expert_rows[id];
            if (rows.empty())
                continue;
            Bytes activation(rows.size() * row_bytes);
            for (std::size_t j = 0; j < rows.size(); ++j) {
                const auto* source =
                    static_cast<const char*>(normalized.data) + rows[j].first * row_bytes;
                std::memcpy(activation.data() + j * row_bytes, source, row_bytes);
            }
            const auto output = forward("expert", layer.experts[id],
                                        {
                                            {"hidden",
                                             {activation.data(),
                                              {static_cast<std::int64_t>(rows.size()), hidden_},
                                              DType::kBFloat16}},
                                        })
                                    .at("value");
            if (output.dtype != DType::kBFloat16 || output.nbytes() != activation.size())
                throw std::runtime_error("invalid DeepSeek expert result");
            for (std::size_t j = 0; j < rows.size(); ++j) {
                const auto [row, weight] = rows[j];
                const auto* value = static_cast<const char*>(output.data) + j * row_bytes;
                for (int k = 0; k < hidden_; ++k) {
                    auto& current = mixture[row * hidden_ + k];
                    const auto weighted = expand_bf16(round_bf16(weight * bf16(value + k * 2)));
                    current = round_bf16(expand_bf16(current) + weighted);
                }
            }
        }
        for (std::size_t i = 0; i < mixture.size(); ++i) {
            auto* out = hidden.bytes.data() + i * 2;
            const auto summed = expand_bf16(round_bf16(
                expand_bf16(mixture[i]) + bf16(static_cast<const char*>(shared.data) + i * 2)));
            write(out, round_bf16(bf16(out) + summed));
        }
    }

    int next_token(HostTensor& last) {
        const auto width = static_cast<std::size_t>(hidden_) * 2;
        const auto output =
            forward("head", {{"norm", "model.norm.weight"}, {"weight", "lm_head.weight"}},
                    {
                        {"hidden",
                         {last.bytes.data() + last.bytes.size() - width,
                          {1, hidden_},
                          DType::kBFloat16}},
                    })
                .at("logits");
        if (output.dtype != DType::kFloat32 || output.numel() != static_cast<std::size_t>(vocab_))
            throw std::runtime_error("invalid DeepSeek logits");
        const auto* values = static_cast<const char*>(output.data);
        int token = -1;
        float maximum = -std::numeric_limits<float>::infinity();
        for (int i = 0; i < vocab_; ++i) {
            const float score = read<float>(values + i * sizeof(float));
            if (score > maximum) {
                token = i;
                maximum = score;
            }
        }
        if (token < 0 || !std::isfinite(maximum))
            throw std::runtime_error("nonfinite DeepSeek logits");
        return token;
    }

    BundleReader bundle_;
    std::unique_ptr<ITokenizer> tokenizer_;
    int capacity_, chunk_, topk_, rope_width_, hidden_, vocab_, routed_, bos_, eos_, block_rows_,
        block_cols_;
    std::unordered_map<std::string, Weight> weights_;
    std::unordered_map<std::string, std::unique_ptr<ITrtModule>> modules_;
    std::vector<Layer> layers_;
    std::array<float, 256> fp8_table_{};
    Bytes cos_, sin_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::deepseek_v32

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("deepseek_v32 does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::ITextGeneration::kTask)
        throw std::invalid_argument("unsupported DeepSeek V3.2 task");
    return new trtmc::deepseek_v32::Decoder(context);
}
