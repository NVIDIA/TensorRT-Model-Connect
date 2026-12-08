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

struct CacheField {
    std::string output;
    DeviceTensor committed;
    DeviceTensor candidate;
};

using Cache = std::unordered_map<std::string, CacheField>;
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
void check_cuda(cudaError_t status, const char* operation) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void clear(DeviceTensor& buffer) {
    check_cuda(cudaMemsetAsync(buffer.data(), 0, buffer.nbytes(), buffer.stream()),
               "Cannot clear Qwen4 FP8 state");
}

CacheField make_cache_field(ITrtModule& module, const std::string& name, DType dtype,
                            const std::vector<std::int64_t>& shape) {
    const auto output = "new_" + name;
    if (!module.has_input(name) || !module.has_output(output) ||
        module.tensor_dtype(name) != dtype || module.tensor_dtype(output) != dtype ||
        module.tensor_shape(name) != shape || module.tensor_shape(output) != shape)
        throw std::runtime_error("Invalid Qwen4 FP8 cache tensor " + name);
    CacheField field{output, DeviceTensor(shape, dtype, module.stream()),
                     DeviceTensor(shape, dtype, module.stream())};
    if (!field.committed.ok() || !field.candidate.ok())
        throw std::runtime_error("Cannot allocate Qwen4 FP8 cache tensor " + name);
    clear(field.committed);
    return field;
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
    DeviceTensor rotary;
    std::vector<Cache> caches;
    Module embed, head;
    std::vector<Module> layers;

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
        rotary = DeviceTensor({capacity, 64}, DType::kFloat32, embed->stream());
        if (!rotary.ok())
            throw std::runtime_error("Cannot allocate Qwen4 FP8 rotary cache");
        clear(rotary);
        for (std::size_t i = 0; i < kinds.size(); ++i) {
            auto layer = load("layer." + std::to_string(i));
            Cache cache;
            auto add = [&](const std::string& name, DType dtype, std::vector<std::int64_t> shape) {
                cache.emplace(name, make_cache_field(*layer, name, dtype, shape));
            };
            if (kinds[i] == "linear_attention") {
                add("history", DType::kBFloat16, {3, 8192});
                add("state", DType::kFloat32, {32, 128, 128});
            } else if (kinds[i] == "full_attention") {
                for (const char* name : {"key", "value"})
                    add(name, DType::kBFloat16, {capacity, 2, 256});
                add("index_key", DType::kBFloat16, {capacity, 128});
                if (!layer->has_input("rotary") ||
                    layer->tensor_dtype("rotary") != rotary.dtype() ||
                    layer->tensor_shape("rotary") != rotary.shape())
                    throw std::runtime_error("Invalid Qwen4 FP8 rotary input");
                layer->bind_external("rotary", rotary.data());
            } else
                throw std::invalid_argument("Unrecognized Qwen4 FP8 attention type");
            if (i == 1)
                add("lexical_history", DType::kBFloat16, {9, 8192});
            caches.push_back(std::move(cache));
            layers.push_back(std::move(layer));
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
    clear(d.rotary);
    for (auto& layer : d.caches)
        for (auto& [name, field] : layer)
            clear(field.committed);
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
    const TensorMap embed_inputs{
        {"ids", {const_cast<std::int32_t*>(ids.data()), {n}, DType::kInt32}},
        {"media_mask", {mask.data(), {n, 1}, DType::kInt32}},
        {"media_vectors", {vectors.data(), {n, 2048}, DType::kBFloat16}},
    };
    // Only this uncommitted slot changes. The embedding forward synchronizes
    // the shared stream before the stack row can go out of scope.
    const auto row = rotary_row(positions.front(), d.theta);
    auto* rotary_slot =
        static_cast<float*>(d.rotary.data()) + static_cast<std::size_t>(d.used) * 64;
    check_cuda(cudaMemcpyAsync(rotary_slot, row.data(), row.size() * sizeof(float),
                               cudaMemcpyHostToDevice, d.rotary.stream()),
               "Cannot upload Qwen4 FP8 rotary row");
    const auto embedded = d.embed->forward(embed_inputs);
    auto hyper = embedded.at("hyper");
    require_shape(hyper, DType::kBFloat16, {n, 8192});
    SavedTensor working;
    for (std::size_t i = 0; i < d.layers.size(); ++i) {
        TensorMap inputs{{"hyper", hyper}};
        if (i == 1)
            inputs.emplace("lexical_indices",
                           Tensor{lexical_indices.data(), {n, 2048}, DType::kInt32});
        if (d.kinds[i] == "full_attention")
            inputs.emplace("position", Tensor{slot.data(), {n}, DType::kInt32});
        auto& layer = *d.layers[i];
        for (auto& [name, field] : d.caches[i]) {
            layer.bind_external(name, field.committed.data());
            layer.bind_external(field.output, field.candidate.data());
        }
        const auto output = layer.forward(inputs);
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
    // A failed layer or head leaves every committed input buffer unchanged.
    for (auto& layer : d.caches)
        for (auto& [name, field] : layer)
            std::swap(field.committed, field.candidate);
    d.history = lexical.history;
    d.used += static_cast<int>(n);
    return result;
}
} // namespace trtmc::qwen4_moe_fp8
