/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "native_decoder.h"

#include <algorithm>
#include <cstring>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>

namespace trtmc::qwen4_moe_fp8 {
namespace {
struct SavedTensor {
    std::vector<char> bytes;
    std::vector<std::int64_t> shape;
    DType dtype;
    Tensor view() { return {bytes.data(), shape, dtype}; }
};

using Cache = std::unordered_map<std::string, SavedTensor>;
using Module = std::unique_ptr<ITrtModule>;

nlohmann::json metadata(const NativeDecoder::ReadSection& read, const char* key) {
    const auto bytes = read(key);
    return nlohmann::json::parse(bytes.begin(), bytes.end());
}
NgramLookup lookup(const NativeDecoder::ReadSection& read, int vocab, int eos) {
    const auto v = metadata(read, "ngram_layout.json");
    const auto signed_multipliers = v.at("layer_multipliers").get<std::array<std::int64_t, 3>>();
    NgramLayout l{};
    std::copy(signed_multipliers.begin(), signed_multipliers.end(), l.multipliers.begin());
    l.sizes = v.at("ngram_heads_vocab_sizes").get<decltype(l.sizes)>();
    l.offsets = v.at("ngram_heads_offsets").get<decltype(l.offsets)>();
    l.eos = eos;
    l.vocabulary_size = vocab;
    return NgramLookup(l, v.at("table_rows").get<std::int64_t>());
}
SavedTensor zeros(DType type, std::vector<std::int64_t> shape) {
    SavedTensor t{{}, std::move(shape), type};
    t.bytes.resize(t.view().nbytes());
    return t;
}
void require_shape(const Tensor& t, DType type, std::vector<std::int64_t> shape) {
    if (!t.data || t.dtype != type || t.shape != shape)
        throw std::runtime_error("Unexpected native Qwen4 FP8 stage output");
}
} // namespace
struct NativeDecoder::Impl {
    ReadSection read;
    ReadRows read_rows;
    int capacity, vocab, eos, used{0};
    float theta;
    std::vector<std::string> kinds;
    NgramLookup ngram;
    std::array<std::int32_t, 2> history;
    std::vector<float> rotary;
    Module embed, head;
    std::vector<Module> layers;
    std::vector<Cache> caches;

    Impl(IBackend& backend, const ReadSection& sections, ReadRows rows,
         const nlohmann::json& layout)
        : read(sections), read_rows(std::move(rows)), capacity(layout.at("capacity")),
          vocab(layout.at("vocab_size")), eos(layout.at("ngram_eos")),
          theta(layout.at("rope_theta")),
          kinds(layout.at("layers").get<std::vector<std::string>>()),
          ngram(lookup(read, vocab, eos)) {
        if (layout.at("format") != 1 || capacity <= 0 || capacity > 4096 || capacity % 4 ||
            vocab != 248320 || kinds.size() != 40 || theta != 10000000.F || !read_rows)
            throw std::invalid_argument("Invalid prepared Qwen4 FP8 decoder layout");
        auto load = [&](const std::string& name) {
            const auto plan = read(name + ".plan");
            ModuleCreateOptions options{};
            if (embed)
                options.stream = embed->stream();
            auto m = backend.create_module(plan.data(), plan.size(), options);
            if (!m || !m->ok())
                throw std::runtime_error("Cannot load Qwen4 FP8 " + name + " plan");
            return m;
        };
        embed = load("embed");
        head = load("head");
        rotary.resize(static_cast<std::size_t>(capacity) * 64);
        for (std::size_t i = 0; i < kinds.size(); ++i) {
            Cache c;
            if (kinds[i] == "linear_attention") {
                c.emplace("history", zeros(DType::kBFloat16, {3, 8192}));
                c.emplace("state", zeros(DType::kFloat32, {32, 128, 128}));
            } else if (kinds[i] == "full_attention") {
                for (const char* name : {"key", "value"})
                    c.emplace(name, zeros(DType::kBFloat16, {capacity, 2, 256}));
                c.emplace("index_key", zeros(DType::kBFloat16, {capacity, 128}));
            } else
                throw std::invalid_argument("Unrecognized Qwen4 FP8 attention type");
            if (i == 1)
                c.emplace("lexical_history", zeros(DType::kBFloat16, {9, 8192}));
            caches.push_back(std::move(c));
            layers.push_back(load("layer." + std::to_string(i)));
        }
        history = ngram.initial_history();
    }
};
NativeDecoder::NativeDecoder(IBackend& backend, const ReadSection& read, ReadRows rows)
    : impl_(std::make_unique<Impl>(backend, read, std::move(rows),
                                   metadata(read, "decoder_layout.json"))) {}
NativeDecoder::~NativeDecoder() = default;
int NativeDecoder::capacity() const {
    return impl_->capacity;
}
int NativeDecoder::max_chunk() const {
    return 1;
}
void NativeDecoder::reset() {
    auto& d = *impl_;
    d.used = 0;
    d.history = d.ngram.initial_history();
    std::fill(d.rotary.begin(), d.rotary.end(), 0.F);
    for (auto& layer : d.caches)
        for (auto& field : layer)
            std::fill(field.second.bytes.begin(), field.second.bytes.end(), 0);
}
std::vector<float> NativeDecoder::forward(const std::vector<std::int32_t>& ids,
                                          const std::vector<Position>& positions,
                                          const std::vector<std::uint8_t>& media_mask,
                                          const std::vector<std::uint16_t>& media,
                                          bool want_logits) {
    auto& d = *impl_;
    if (ids.empty() || ids.size() != 1 || d.used >= d.capacity || ids.size() != positions.size() ||
        (!media_mask.empty() && ids.size() != media_mask.size()))
        throw std::invalid_argument(
            "Qwen4 FP8 chunk exceeds its profile or has inconsistent inputs");
    const auto n = static_cast<std::int64_t>(ids.size());
    std::vector<std::int32_t> mask(n), slot(n);
    std::vector<std::uint16_t> vectors(n * 2048);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (!media_mask.empty() && media_mask[i]) {
            if (media_mask[i] != 1 || media.size() - cursor < 2048)
                throw std::invalid_argument("Invalid Qwen4 FP8 media row");
            mask[i] = 1;
            std::copy_n(media.begin() + cursor, 2048, vectors.begin() + i * 2048);
            cursor += 2048;
        }
    }
    if (cursor != media.size())
        throw std::invalid_argument("Unconsumed Qwen4 FP8 media rows");
    const auto lexical = d.ngram.lookup(ids, d.history);
    auto words = d.read_rows(lexical.rows);
    if (words.size() != ids.size() * 2048)
        throw std::runtime_error("Invalid Qwen4 FP8 lexical row data");
    std::vector<std::int32_t> lexical_indices(words.begin(), words.end());
    std::iota(slot.begin(), slot.end(), d.used);
    // Write only uncommitted rotary slots. A retry overwrites them, and no
    // preceding causal query can attend to a block containing a future slot.
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto row = rotary_row(positions[i], d.theta);
        std::copy(row.begin(), row.end(),
                  d.rotary.begin() + static_cast<std::size_t>(slot[i]) * 64);
    }
    const auto embedded =
        d.embed->forward({{"ids", {const_cast<std::int32_t*>(ids.data()), {n}, DType::kInt32}},
                          {"media_mask", {mask.data(), {n, 1}, DType::kInt32}},
                          {"media_vectors", {vectors.data(), {n, 2048}, DType::kBFloat16}}});
    auto hyper = embedded.at("hyper");
    require_shape(hyper, DType::kBFloat16, {n, 8192});
    SavedTensor working;
    std::vector<Cache> next;
    next.reserve(d.layers.size());
    for (std::size_t i = 0; i < d.layers.size(); ++i) {
        TensorMap inputs{{"hyper", hyper}};
        if (i == 1)
            inputs.emplace("lexical_indices",
                           Tensor{lexical_indices.data(), {n, 2048}, DType::kInt32});
        if (d.kinds[i] == "full_attention") {
            inputs.emplace("position", Tensor{slot.data(), {n}, DType::kInt32});
            inputs.emplace("rotary", Tensor{d.rotary.data(), {d.capacity, 64}, DType::kFloat32});
        }
        for (auto& field : d.caches[i])
            inputs.emplace(field.first, field.second.view());
        const auto output = d.layers[i]->forward(inputs);
        Cache updated;
        for (auto& [name, current] : d.caches[i]) {
            const auto& value = output.at("new_" + name);
            require_shape(value, current.dtype, current.shape);
            auto copy = zeros(current.dtype, current.shape);
            std::memcpy(copy.bytes.data(), value.data, copy.bytes.size());
            updated.emplace(name, std::move(copy));
        }
        next.push_back(std::move(updated));
        const auto& result = output.at("hyper_out");
        require_shape(result, DType::kBFloat16, {n, 8192});
        if (working.bytes.empty())
            working = zeros(DType::kBFloat16, {n, 8192});
        std::memcpy(working.bytes.data(), result.data, working.bytes.size());
        hyper = working.view();
    }
    std::vector<float> result;
    if (want_logits) {
        auto* final_row = working.bytes.data() + (n - 1) * 8192 * 2;
        const auto output = d.head->forward({{"hyper", {final_row, {1, 8192}, DType::kBFloat16}}});
        const auto& logits = output.at("logits");
        require_shape(logits, DType::kFloat32, {1, d.vocab});
        result.resize(d.vocab);
        std::memcpy(result.data(), logits.data, logits.nbytes());
    }
    d.caches.swap(next);
    d.history = lexical.history;
    d.used += static_cast<int>(n);
    return result;
}
} // namespace trtmc::qwen4_moe_fp8
