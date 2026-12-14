/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/inkling/runtime/tokenizer.h"
#include "trtmc/internal/language.h"
#include "trtmc/internal/model.h"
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
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace trtmc::inkling {
namespace {

using Bytes = std::vector<char>;
using Json = nlohmann::json;
using Names = std::unordered_map<std::string, std::string>;

const internal::ConfigField kFields[] = {
    {"max_new_tokens", internal::ConfigKind::I64, std::nullopt,
     "Maximum greedy continuation tokens."},
};

template <typename T>
T read(const char* data) {
    T result;
    std::memcpy(&result, data, sizeof(result));
    return result;
}

struct HostTensor {
    Bytes bytes;
    std::vector<std::int64_t> shape;
    DType dtype{DType::kFloat32};

    Tensor view() { return {bytes.data(), shape, dtype}; }
};

HostTensor copy(const Tensor& source) {
    if (!source.data || source.nbytes() == 0)
        throw std::runtime_error("empty Inkling engine output");
    const auto* begin = static_cast<const char*>(source.data);
    return {{begin, begin + source.nbytes()}, source.shape, source.dtype};
}

struct Weight {
    std::string shard;
    std::uint64_t offset;
    std::uint64_t length;
    std::vector<std::int64_t> shape;
    std::string dtype;
};

struct Layer {
    Names attention;
    Names mlp;
    Names experts;
    std::string residual;
    bool local;
};

struct State {
    HostTensor keys;
    HostTensor values;
    HostTensor key_history;
    HostTensor value_history;
    HostTensor attn_history;
    HostTensor mlp_history;
};

struct MediaInput {
    const internal::ImageView* image{nullptr};
    const internal::AudioView* audio{nullptr};
    std::string_view text;
};

class Model final : public internal::IModel, public internal::IImageAudioTextToText {
  public:
    explicit Model(const FamilyContext& context) : bundle_(context.reader) {
        const auto bytes = bundle_.read_section("runtime.json");
        const auto meta = Json::parse(bytes.begin(), bytes.end());
        capacity_ = dimension(meta, "rows", 4096);
        hidden_ = dimension(meta, "hidden", 16384);
        vocab_ = dimension(meta, "vocab", 262144);
        result_vocab_ = dimension(meta, "out_vocab", vocab_);
        chunk_ = dimension(meta, "prefill_rows", 64);
        routed_ = dimension(meta, "routed", 32);
        patch_ = dimension(meta, "patch", 160);
        height_ = dimension(meta, "height", 512);
        width_ = dimension(meta, "width", 512);
        image_rows_ = dimension(meta, "image_rows", 512);
        rate_ = dimension(meta, "sample_rate", 48000);
        hop_ = dimension(meta, "hop", 2048);
        audio_pad_ = dimension(meta, "audio_pad", 4096);
        max_samples_ = dimension(meta, "max_samples", 60 * 48000);
        mean_ = meta.at("image_mean").get<std::array<float, 3>>();
        deviation_ = meta.at("image_std").get<std::array<float, 3>>();
        stops_ = meta.at("stops").get<std::vector<int>>();
        fragments_ = meta.at("prompt_fragments").get<std::array<std::string, 4>>();
        if (image_rows_ != ((height_ + patch_ - 1) / patch_) * (width_ / patch_ + 1) ||
            std::any_of(deviation_.begin(), deviation_.end(),
                        [](float x) { return !std::isfinite(x) || x <= 0; }))
            throw std::runtime_error("invalid Inkling image preprocessing metadata");

        const auto vocab = bundle_.read_section("tokenizer.json");
        tokenizer_ = std::make_unique<Tokenizer>(std::string_view(vocab.data(), vocab.size()));
        names_ = meta.at("tail").get<Names>();
        for (const auto& [key, item] : meta.at("weights").items()) {
            Weight weight{item.at("shard"), item.at("offset"), item.at("length"), item.at("shape"),
                          item.at("dtype")};
            const auto* part = bundle_.find_section(weight.shard);
            if (!part || weight.offset > part->length ||
                weight.length > part->length - weight.offset || weight.shape.empty() ||
                weight.shape.size() > 3 ||
                std::any_of(weight.shape.begin(), weight.shape.end(),
                            [](auto n) { return n <= 0 || n > 262144; }))
                throw std::runtime_error("invalid Inkling tensor view " + key);
            weights_.emplace(key, std::move(weight));
        }
        for (const auto& entry : meta.at("layers")) {
            layers_.push_back({entry.at("attention"), entry.at("mlp"), entry.at("experts"),
                               entry.at("residual"), entry.at("local")});
        }
        if (layers_.empty() || layers_.size() > 128)
            throw std::runtime_error("invalid Inkling layer inventory");
        for (const std::string name : {"media", "embed", "local", "global", "route", "expert",
                                       "residual", "dense", "head"}) {
            const auto plan = bundle_.read_section(name + ".plan");
            auto module = context.backend.create_module(plan.data(), plan.size(), {});
            if (!module || !module->ok())
                throw std::runtime_error("could not load Inkling engine " + name);
            engines_.emplace(name, std::move(module));
        }
    }

    const char* task() const noexcept override {
        return internal::IImageAudioTextToText::kTask.data();
    }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageAudioTextToText>(*this, kFields)};
    }

    TextResult run(const internal::ImageAudioTextToTextRequest& request,
                   internal::ConfigView config) override {
        std::scoped_lock lock(mutex_);
        const auto input = media_request(request);
        const auto bodies = condition(*input.image, *input.audio);
        const auto before_image = tokenizer_->encode(fragments_[0]);
        const auto before_audio = tokenizer_->encode(fragments_[1]);
        const auto instruction =
            tokenizer_->encode(fragments_[2] + std::string(input.text) + fragments_[3]);
        const auto count = before_image.size() + before_audio.size() + instruction.size() +
                           static_cast<std::size_t>(bodies.first.shape.front()) +
                           static_cast<std::size_t>(bodies.second.shape.front());
        if (count >= static_cast<std::size_t>(capacity_))
            throw std::invalid_argument("Inkling input exceeds context capacity");
        const auto room = capacity_ - static_cast<int>(count);
        const auto requested =
            internal::config_get<std::int64_t>(config, kFields, "max_new_tokens");
        if (requested && (*requested <= 0 || *requested > room))
            throw internal::ConfigError("max_new_tokens exceeds Inkling's remaining context");
        const auto limit = requested.value_or(std::min(128, room));
        Bytes prompt;
        prompt.reserve(count * row_bytes());
        append_text(prompt, before_image);
        prompt.insert(prompt.end(), bodies.second.bytes.begin(), bodies.second.bytes.end());
        append_text(prompt, before_audio);
        prompt.insert(prompt.end(), bodies.first.bytes.begin(), bodies.first.bytes.end());
        append_text(prompt, instruction);

        std::vector<State> states(layers_.size());
        HostTensor last;
        std::int64_t position = 0;
        while (position < static_cast<std::int64_t>(count)) {
            const auto rows = std::min<std::int64_t>(chunk_, count - position);
            const auto* first = prompt.data() + position * row_bytes();
            last =
                evaluate({{first, first + rows * row_bytes()}, {rows, hidden_}, DType::kBFloat16},
                         static_cast<int>(position), states);
            position += rows;
        }
        TextResult result;
        for (int i = 0; i < limit; ++i) {
            const auto token = choose(last);
            if (std::find(stops_.begin(), stops_.end(), token) != stops_.end())
                break;
            result.token_ids.push_back(token);
            if (i + 1 < limit)
                last = evaluate(embed({token}), static_cast<int>(position++), states);
        }
        result.text = tokenizer_->decode(result.token_ids);
        return result;
    }

  private:
    static int dimension(const Json& json, const std::string& key, int maximum) {
        const auto value = json.at(key).get<int>();
        if (value <= 0 || value > maximum)
            throw std::runtime_error("invalid Inkling dimension " + key);
        return value;
    }

    static MediaInput media_request(const internal::ImageAudioTextToTextRequest& request) {
        if (request.messages.size() != 1 || request.messages[0].role != internal::MessageRole::User)
            throw std::invalid_argument("Inkling expects one user turn");
        const auto& parts = request.messages[0].parts;
        if (parts.size() != 3)
            throw std::invalid_argument("Inkling expects an image, audio and a text instruction");
        const auto* image = std::get_if<internal::ImageView>(&parts[0]);
        const auto* audio = std::get_if<internal::AudioView>(&parts[1]);
        const auto* text = std::get_if<internal::TextPartView>(&parts[2]);
        if (!image || !audio || !text || text->text.empty())
            throw std::invalid_argument(
                "Inkling expects image, audio and text parts in that order");
        return {image, audio, text->text};
    }

    std::size_t row_bytes() const { return static_cast<std::size_t>(hidden_) * 2; }

    std::pair<HostTensor, HostTensor> condition(const internal::ImageView& image,
                                                const internal::AudioView& audio) {
        if (image.height != static_cast<std::uint32_t>(height_) ||
            image.width != static_cast<std::uint32_t>(width_) || image.channels != 3 || !image.data)
            throw std::invalid_argument("Inkling takes an 80 by 120 RGB image");
        const auto unit = image.format == internal::ImageFormat::UInt8 ? 1U : sizeof(float);
        if (image.byte_size != static_cast<std::size_t>(height_) * width_ * 3 * unit)
            throw std::invalid_argument("Inkling image byte count differs from the profile");
        const int columns = width_ / patch_ + 1;
        const auto* pixels = static_cast<const char*>(image.data);
        std::vector<float> patches(static_cast<std::size_t>(image_rows_) * 2 * patch_ * patch_ * 3);
        for (int index = 0; index < image_rows_; ++index) {
            const auto top = index / columns * patch_, left = index % columns * patch_;
            for (int frame = 0; frame < 2; ++frame) {
                for (int y = 0; y < patch_; ++y) {
                    for (int x = 0; x < patch_; ++x) {
                        for (int c = 0; c < 3; ++c) {
                            float value = -1.0F / 255.0F;
                            if (top + y < height_ && left + x < width_) {
                                const auto offset = ((top + y) * width_ + left + x) * 3 + c;
                                if (image.format == internal::ImageFormat::UInt8)
                                    value = static_cast<unsigned char>(pixels[offset]) / 255.0F;
                                else
                                    value = read<float>(pixels + offset * sizeof(float));
                                if (!std::isfinite(value) || value < 0.0F || value > 1.0F)
                                    throw std::invalid_argument(
                                        "Inkling RGB values must lie in [0, 1]");
                            }
                            const auto target =
                                (((index * 2 + frame) * patch_ + y) * patch_ + x) * 3 + c;
                            patches[target] = (value - mean_[c]) / deviation_[c];
                        }
                    }
                }
            }
        }

        const auto channels = audio.channels ? audio.channels : 1;
        if (audio.sample_rate.value_or(rate_) != static_cast<std::uint32_t>(rate_) ||
            audio.samples.empty() || audio.samples.size() % channels != 0 ||
            audio.samples.size() / channels > static_cast<std::size_t>(max_samples_))
            throw std::invalid_argument(
                "Inkling requires a nonempty 16 kHz clip of at most 20 seconds");
        const auto samples = audio.samples.size() / channels;
        const auto frames = (samples + hop_ - 1) / hop_;
        std::vector<float> padded(audio_pad_ + frames * hop_, 0.0F);
        for (std::size_t frame = 0; frame < samples; ++frame) {
            double value = 0.0;
            for (std::size_t channel = 0; channel < channels; ++channel) {
                const auto sample = audio.samples[frame * channels + channel];
                if (!std::isfinite(sample))
                    throw std::invalid_argument("Inkling audio samples must be finite");
                value += sample;
            }
            padded[audio_pad_ + frame] = static_cast<float>(value / channels);
        }
        const auto encoded = engines_.at("media")->forward({
            {"padded_wave",
             {padded.data(), {1, 1, static_cast<std::int64_t>(padded.size())}, DType::kFloat32}},
            {"patches", {patches.data(), {image_rows_, 2, patch_, patch_, 3}, DType::kFloat32}},
        });
        auto audio_result = copy(encoded.at("audio"));
        auto image_result = copy(encoded.at("image"));
        if (audio_result.dtype != DType::kBFloat16 || image_result.dtype != DType::kBFloat16 ||
            audio_result.bytes.size() != frames * row_bytes() ||
            image_result.bytes.size() != static_cast<std::size_t>(image_rows_) * row_bytes())
            throw std::runtime_error("Inkling media output shape differs from token layout");
        return {std::move(audio_result), std::move(image_result)};
    }

    HostTensor weight(const std::string& name, const TensorInfo& info, int slice = -1) const {
        const auto& source = weights_.at(name);
        auto shape = source.shape;
        auto offset = source.offset;
        auto length = source.length;
        if (slice >= 0) {
            if (shape.size() != info.shape.size() + 1 || slice >= shape.front() ||
                length % shape.front())
                throw std::runtime_error("invalid Inkling expert index");
            length /= shape.front();
            offset += static_cast<std::uint64_t>(slice) * length;
            shape.erase(shape.begin());
        }
        if (shape != info.shape)
            throw std::runtime_error("Inkling engine weight shape mismatch " + name);
        const Tensor tensor{nullptr, shape, info.dtype};
        if (tensor.nbytes() != length || (source.dtype != "BF16" && source.dtype != "F32") ||
            (source.dtype == "BF16" && info.dtype != DType::kBFloat16) ||
            (source.dtype == "F32" && info.dtype != DType::kFloat32))
            throw std::runtime_error("Inkling engine weight type mismatch " + name);
        return {bundle_.read_section_range(source.shard, offset, length), std::move(shape),
                info.dtype};
    }

    TensorMap forward(const std::string& name, const Names& names, TensorMap input,
                      int slice = -1) {
        auto& engine = *engines_.at(name);
        std::vector<HostTensor> storage;
        storage.reserve(names.size());
        for (const auto& info : engine.input_info()) {
            const auto found = names.find(info.name);
            if (found != names.end()) {
                storage.push_back(weight(found->second, info, slice));
                input.emplace(info.name, storage.back().view());
            }
        }
        return engine.forward(input);
    }

    HostTensor embed(const std::vector<int>& tokens) {
        const auto& data = weights_.at(names_.at("embed"));
        if (data.shape != std::vector<std::int64_t>{vocab_, hidden_} || data.dtype != "BF16")
            throw std::runtime_error("invalid Inkling token embeddings");
        const auto count = static_cast<std::int64_t>(tokens.size());
        Bytes embeddings(tokens.size() * row_bytes());
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            if (tokens[i] < 0 || tokens[i] >= vocab_)
                throw std::invalid_argument("Inkling input token is outside the vocabulary");
            const auto offset = static_cast<std::size_t>(tokens[i]) * row_bytes();
            if (offset + row_bytes() > data.length)
                throw std::runtime_error("truncated Inkling token embedding table");
            const auto raw =
                bundle_.read_section_range(data.shard, data.offset + offset, row_bytes());
            std::memcpy(embeddings.data() + i * row_bytes(), raw.data(), row_bytes());
        }
        return copy(forward("embed", {{"weight", names_.at("embed_norm")}},
                            {
                                {"values", {embeddings.data(), {count, hidden_}, DType::kBFloat16}},
                            })
                        .at("values_out"));
    }

    void append_text(Bytes& prompt, const std::vector<std::int32_t>& ids) {
        for (std::size_t start = 0; start < ids.size(); start += chunk_) {
            const auto end = std::min(ids.size(), start + chunk_);
            const auto block = embed({ids.begin() + start, ids.begin() + end});
            prompt.insert(prompt.end(), block.bytes.begin(), block.bytes.end());
        }
    }

    HostTensor initial(const std::string& engine, const std::string& name) {
        const auto& module = *engines_.at(engine);
        auto shape =
            module.input_is_dynamic(name)
                ? module.input_profile_shape(name, module.profile_idx(), ProfileShapeSelector::kMin)
                : module.tensor_shape(name);
        Tensor result{nullptr, shape, DType::kFloat32};
        return {Bytes(result.nbytes()), std::move(shape), result.dtype};
    }

    HostTensor evaluate(HostTensor hidden, int position, std::vector<State>& states) {
        const auto count = static_cast<int>(hidden.shape.front());
        std::vector<int> query(count), keys(1 + position + count), valid(keys.size(), 1);
        std::iota(query.begin(), query.end(), position);
        std::iota(keys.begin(), keys.end(), -1);
        valid.front() = 0;
        for (std::size_t i = 0; i < layers_.size(); ++i) {
            const auto& layer = layers_[i];
            auto& state = states[i];
            const auto engine = layer.local ? "local" : "global";
            if (position == 0) {
                state.keys = initial(engine, "past_key");
                state.values = initial(engine, "past_value");
                state.key_history = initial(engine, "k_history");
                state.value_history = initial(engine, "v_history");
                state.attn_history = initial(engine, "attn_history");
                state.mlp_history =
                    initial(layer.experts.empty() ? "dense" : "residual", "history");
            }
            const auto attention = forward(
                engine, layer.attention,
                {
                    {"hidden", hidden.view()},
                    {"past_key", state.keys.view()},
                    {"past_value", state.values.view()},
                    {"k_history", state.key_history.view()},
                    {"v_history", state.value_history.view()},
                    {"attn_history", state.attn_history.view()},
                    {"q_pos", {query.data(), {count}, DType::kInt32}},
                    {"k_pos",
                     {keys.data(), {static_cast<std::int64_t>(keys.size())}, DType::kInt32}},
                    {"valid_keys",
                     {valid.data(), {static_cast<std::int64_t>(valid.size())}, DType::kInt32}},
                });
            hidden = copy(attention.at("next_hidden"));
            state.keys = copy(attention.at("next_key"));
            state.values = copy(attention.at("next_value"));
            state.key_history = copy(attention.at("next_k_hist"));
            state.value_history = copy(attention.at("next_v_hist"));
            state.attn_history = copy(attention.at("next_attn_hist"));
            if (layer.experts.empty()) {
                const auto result = forward("dense", layer.mlp,
                                            {
                                                {"hidden", hidden.view()},
                                                {"history", state.mlp_history.view()},
                                            });
                hidden = copy(result.at("next_hidden"));
                state.mlp_history = copy(result.at("next_history"));
            } else {
                experts(hidden, layer, state);
            }
        }
        return hidden;
    }

    void experts(HostTensor& hidden, const Layer& layer, State& state) {
        const auto count = static_cast<std::size_t>(hidden.shape.front());
        const auto routing = forward("route", layer.mlp, {{"hidden", hidden.view()}});
        const auto& ids = routing.at("selected");
        const auto& probs = routing.at("probabilities");
        const auto& normalized = routing.at("normalized");
        const auto& shared = routing.at("shared");
        const auto selected_count = count * routed_;
        if (ids.dtype != DType::kInt32 || ids.numel() != selected_count ||
            probs.dtype != DType::kFloat32 || probs.numel() != selected_count ||
            normalized.dtype != DType::kFloat32 || normalized.numel() != count * hidden_ ||
            shared.dtype != DType::kFloat32 || shared.numel() != normalized.numel())
            throw std::runtime_error("invalid Inkling routing output");

        using Route = std::pair<std::size_t, float>;
        const auto expert_count = weights_.at(layer.experts.at("packed")).shape.front();
        std::vector<std::vector<Route>> assignments(expert_count);
        for (std::size_t i = 0; i < selected_count; ++i) {
            const auto id = read<std::int32_t>(static_cast<const char*>(ids.data) + i * 4);
            const auto prob = read<float>(static_cast<const char*>(probs.data) + i * 4);
            if (id < 0 || id >= expert_count || !std::isfinite(prob))
                throw std::runtime_error("invalid Inkling expert selection");
            assignments[id].emplace_back(i / routed_, prob);
        }

        const auto bytes = static_cast<std::size_t>(hidden_) * sizeof(float);
        std::vector<float> routed(count * hidden_);
        for (std::size_t id = 0; id < assignments.size(); ++id) {
            const auto& rows = assignments[id];
            if (rows.empty())
                continue;
            Bytes work(rows.size() * bytes);
            for (std::size_t row = 0; row < rows.size(); ++row)
                std::memcpy(work.data() + row * bytes,
                            static_cast<const char*>(normalized.data) + rows[row].first * bytes,
                            bytes);
            const auto result = forward("expert", layer.experts,
                                        {
                                            {"x",
                                             {work.data(),
                                              {static_cast<std::int64_t>(rows.size()), hidden_},
                                              DType::kFloat32}},
                                        },
                                        static_cast<int>(id))
                                    .at("contribution");
            if (result.dtype != DType::kFloat32 || result.nbytes() != work.size())
                throw std::runtime_error("invalid Inkling expert output");
            const auto* data = static_cast<const char*>(result.data);
            for (std::size_t row = 0; row < rows.size(); ++row) {
                const auto [index, probability] = rows[row];
                for (int k = 0; k < hidden_; ++k)
                    routed[index * hidden_ + k] +=
                        probability * read<float>(data + row * bytes + k * 4);
            }
        }
        const auto result = forward("residual", {{"weight", layer.residual}},
                                    {
                                        {"hidden", hidden.view()},
                                        {"routed", {routed.data(), hidden.shape, DType::kFloat32}},
                                        {"shared", shared},
                                        {"history", state.mlp_history.view()},
                                    });
        hidden = copy(result.at("next_hidden"));
        state.mlp_history = copy(result.at("next_history"));
    }

    int choose(HostTensor& hidden) {
        const auto* last = hidden.bytes.data() + hidden.bytes.size() - row_bytes();
        const auto output =
            forward("head",
                    {
                        {"weight", names_.at("head_norm")},
                        {"unembed", names_.at("unembed")},
                    },
                    {{"hidden", {const_cast<char*>(last), {1, hidden_}, DType::kBFloat16}}})
                .at("logits");
        if (output.dtype != DType::kFloat32 ||
            output.numel() != static_cast<std::size_t>(result_vocab_))
            throw std::runtime_error("invalid Inkling logits");
        int token = -1;
        float maximum = -std::numeric_limits<float>::infinity();
        const auto* data = static_cast<const char*>(output.data);
        for (int i = 0; i < result_vocab_; ++i) {
            const auto value = read<float>(data + i * sizeof(float));
            if (value > maximum) {
                token = i;
                maximum = value;
            }
        }
        if (token < 0 || !std::isfinite(maximum))
            throw std::runtime_error("Inkling logits are not finite");
        return token;
    }

    BundleReader bundle_;
    Names names_;
    int capacity_, hidden_, vocab_, result_vocab_, chunk_, routed_, patch_, height_, width_,
        image_rows_;
    int rate_, hop_, audio_pad_, max_samples_;
    std::array<float, 3> mean_{}, deviation_{};
    std::array<std::string, 4> fragments_;
    std::vector<int> stops_;
    std::vector<Layer> layers_;
    std::unique_ptr<Tokenizer> tokenizer_;
    std::unordered_map<std::string, Weight> weights_;
    std::unordered_map<std::string, std::unique_ptr<ITrtModule>> engines_;
    std::mutex mutex_;
};

} // namespace
} // namespace trtmc::inkling

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("inkling does not support --kv-cache-size");
    if (context.reader.info().task != trtmc::internal::IImageAudioTextToText::kTask)
        throw std::invalid_argument("unsupported Inkling task");
    return new trtmc::inkling::Model(context);
}
