/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "native_decoder.h"

#include "decoder_layer.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <numeric>
#include <stdexcept>

namespace trtmc::qwen3_8_flash_next {
namespace {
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
        throw std::runtime_error("Unexpected native Flash-Next stage output");
}
NativeDecoder::Rows copy_rows(const Tensor& t, std::int64_t rows, int width) {
    require_shape(t, DType::kFloat16, {rows, width});
    NativeDecoder::Rows out(static_cast<std::size_t>(rows) * width);
    std::memcpy(out.data(), t.data, t.nbytes());
    return out;
}
} // namespace
struct NativeDecoder::Impl {
    ReadSection read;
    ReadRows read_rows;
    int capacity, chunk, vocab, eos, used{0};
    float theta;
    std::vector<std::string> kinds;
    NgramLookup ngram;
    std::array<std::int32_t, 2> history;
    std::vector<float> rotary;
    Module embed, head, expert, combine;
    Module collapse, vocabulary, mtp_input, mtp_layer, mtp_expert, mtp_collapse;
    std::vector<int> taps;
    Module backbone, selector, mean, top;
    int mask_id{}, window{};
    int steps{0}, draft_used{0}, saved_draft_used{0}, saved_used{0};
    Cache draft_cache, saved_draft_cache;
    std::vector<Cache> saved_caches;
    std::array<std::int32_t, 2> saved_history{};
    std::vector<float> draft_rotary;

    Rows readout(Tensor residual, bool draft) {
        const auto n = residual.shape.at(0);
        if (vocabulary) {
            const auto mix =
                (draft ? mtp_collapse : collapse)->forward({{"hyper", residual}}).at("mixed");
            require_shape(mix, DType::kFloat16, {n, 2560});
            return copy_rows(vocabulary->forward({{"mixed", mix}}).at("logits"), n, vocab);
        }
        return copy_rows(head->forward({{"hyper", residual}}).at("logits"), n, vocab);
    }
    std::vector<Module> layers;
    std::vector<Cache> caches;

    Impl(IBackend& backend, const ReadSection& sections, ReadRows rows,
         const nlohmann::json& layout)
        : read(sections), read_rows(std::move(rows)), capacity(layout.at("capacity")),
          chunk(layout.at("max_chunk")), vocab(layout.at("vocab_size")),
          eos(layout.at("ngram_eos")), theta(layout.at("rope_theta")),
          kinds(layout.at("layers").get<std::vector<std::string>>()),
          ngram(lookup(read, vocab, eos)) {
        steps = layout.value("mtp_steps", 0);
        if (layout.contains("dflash")) {
            const auto& conf = layout.at("dflash");
            taps = conf.at("feature_layers").get<std::vector<int>>();
            mask_id = conf.at("mask_token");
            window = conf.at("window");
            if (steps || chunk < 8 || taps != std::vector<int>{5, 15, 25, 35, 45} ||
                mask_id != 248077 || window != 2048 || conf.at("rank") != 256 ||
                conf.at("top_k") != 16)
                throw std::invalid_argument("Invalid prepared Flash-Next DFlash2 layout");
        }
        if (layout.at("format") != (!taps.empty() ? 3 : (steps ? 2 : 1)) || steps < 0 ||
            steps >= chunk || capacity <= 0 || capacity > 262144 || capacity % 4 || chunk <= 0 ||
            chunk > capacity || vocab != 248320 || kinds.size() != 48 ||
            layout.at("ple_layer_ids") != std::vector<int>{2} || theta != 10000000.F || !read_rows)
            throw std::invalid_argument("Invalid prepared Flash-Next decoder layout");
        auto load = [&](const std::string& name) {
            const auto plan = read(name + ".plan");
            ModuleCreateOptions options{};
            if (embed)
                options.stream = embed->stream();
            auto m = backend.create_module(plan.data(), plan.size(), options);
            if (!m || !m->ok())
                throw std::runtime_error("Cannot load Flash-Next " + name + " plan");
            return m;
        };
        embed = load("embed");
        if (steps || !taps.empty()) {
            collapse = load("base.collapse");
            vocabulary = load("vocab");
        } else {
            head = load("head");
        }
        if (steps) {
            mtp_input = load("mtp.input");
            mtp_collapse = load("mtp.collapse");
            mtp_layer = load("mtp.layer.0");
            mtp_expert = load("mtp.expert");
            for (const char* name : {"key", "value"})
                draft_cache.emplace(name, zeros(DType::kFloat16, {capacity, 2, 256}));
            draft_cache.emplace("index_key", zeros(DType::kFloat16, {capacity, 128}));
            draft_rotary.resize(static_cast<std::size_t>(capacity) * 64);
        } else if (!taps.empty()) {
            backbone = load("dflash.backbone");
            selector = load("dflash.selector");
            mean = load("dflash.mean");
            top = load("dflash.top");
        }
        expert = load("expert");
        combine = load("combine");
        rotary.resize(static_cast<std::size_t>(capacity) * 64);
        for (std::size_t i = 0; i < kinds.size(); ++i) {
            Cache c;
            if (kinds[i] == "linear_attention") {
                c.emplace("history", zeros(DType::kFloat16, {3, 10240}));
                c.emplace("state", zeros(DType::kFloat32, {48, 128, 128}));
            } else if (kinds[i] == "full_attention") {
                for (const char* name : {"key", "value"})
                    c.emplace(name, zeros(DType::kFloat16, {capacity, 2, 256}));
                c.emplace("index_key", zeros(DType::kFloat16, {capacity, 128}));
            } else
                throw std::invalid_argument("Unrecognized Flash-Next attention type");
            if (i == 1)
                c.emplace("lexical_history", zeros(DType::kFloat16, {9, 10240}));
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
    return impl_->chunk;
}
void NativeDecoder::reset() {
    auto& d = *impl_;
    d.saved_caches.clear();
    d.saved_draft_cache.clear();
    d.draft_used = 0;
    for (auto& field : d.draft_cache)
        std::fill(field.second.bytes.begin(), field.second.bytes.end(), 0);
    std::fill(d.draft_rotary.begin(), d.draft_rotary.end(), 0.F);
    d.used = 0;
    d.history = d.ngram.initial_history();
    std::fill(d.rotary.begin(), d.rotary.end(), 0.F);
    for (auto& layer : d.caches)
        for (auto& field : layer)
            std::fill(field.second.bytes.begin(), field.second.bytes.end(), 0);
}
std::vector<std::uint16_t> NativeDecoder::forward(const std::vector<std::int32_t>& ids,
                                                  const std::vector<Position>& positions,
                                                  const std::vector<std::uint8_t>& media_mask,
                                                  const std::vector<std::uint16_t>& media,
                                                  bool want_logits, Feedback* feedback,
                                                  bool verify_block) {
    auto& d = *impl_;
    if (!d.saved_caches.empty() ||
        (verify_block && ((!d.steps && d.taps.empty()) || !want_logits || !feedback)))
        throw std::logic_error("Invalid Flash-Next target verification transaction");
    if (ids.empty() ||
        ids.size() > static_cast<std::size_t>(std::min(d.chunk, d.capacity - d.used)) ||
        ids.size() != positions.size() || (!media_mask.empty() && ids.size() != media_mask.size()))
        throw std::invalid_argument(
            "Flash-Next chunk exceeds its profile or has inconsistent inputs");
    const auto n = static_cast<std::int64_t>(ids.size());
    std::vector<std::int32_t> mask(n), slot(n);
    std::vector<std::uint16_t> vectors(n * 2560);
    std::size_t cursor = 0;
    for (std::size_t i = 0; i < ids.size(); ++i) {
        if (!media_mask.empty() && media_mask[i]) {
            if (media_mask[i] != 1 || media.size() - cursor < 2560)
                throw std::invalid_argument("Invalid Flash-Next media row");
            mask[i] = 1;
            std::copy_n(media.begin() + cursor, 2560, vectors.begin() + i * 2560);
            cursor += 2560;
        }
    }
    if (cursor != media.size())
        throw std::invalid_argument("Unconsumed Flash-Next media rows");
    const auto lexical = d.ngram.lookup(ids, d.history);
    auto words = d.read_rows(lexical.rows);
    if (words.size() != ids.size() * 2560)
        throw std::runtime_error("Invalid Flash-Next lexical row data");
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
                          {"media_vectors", {vectors.data(), {n, 2560}, DType::kFloat16}}});
    auto hyper = embedded.at("hyper");
    require_shape(hyper, DType::kFloat16, {n, 10240});
    if (feedback && d.steps) {
        feedback->embeddings.resize(n * 2560);
        const auto* values = static_cast<const std::uint16_t*>(hyper.data);
        for (std::int64_t i = 0; i < n; ++i)
            std::copy_n(values + i * 10240, 2560, feedback->embeddings.data() + i * 2560);
    }
    if (feedback && !d.taps.empty())
        feedback->features.resize(n * d.taps.size() * 2560);
    SavedTensor working;
    std::vector<Cache> next;
    next.reserve(d.layers.size());
    for (std::size_t i = 0; i < d.layers.size(); ++i) {
        TensorMap inputs{{"hyper", hyper}};
        if (i == 1)
            inputs.emplace("lexical_words", Tensor{words.data(), {n, 640}, DType::kInt32});
        if (d.kinds[i] == "full_attention") {
            inputs.emplace("position", Tensor{slot.data(), {n}, DType::kInt32});
            inputs.emplace("rotary", Tensor{d.rotary.data(), {d.capacity, 64}, DType::kFloat32});
        }
        for (auto& field : d.caches[i])
            inputs.emplace(field.first, field.second.view());
        auto y =
            run_decoder_layer(*d.layers[i], *d.expert, *d.combine, inputs, [&](std::int32_t id) {
                return d.read("expert." + std::to_string(i) + "." + std::to_string(id) + ".bin");
            });
        next.push_back(std::move(y.state));
        working = std::move(y.hyper);
        hyper = working.view();
        if (feedback && !d.taps.empty()) {
            const auto where = std::find(d.taps.begin(), d.taps.end(), static_cast<int>(i));
            if (where != d.taps.end()) {
                auto tap = d.mean->forward({{"hyper", hyper}}).at("features");
                require_shape(tap, DType::kFloat16, {n, 2560});
                const auto* rows = static_cast<const std::uint16_t*>(tap.data);
                for (int64_t j = 0; j < n; ++j)
                    std::copy_n(
                        rows + j * 2560, 2560,
                        feedback->features.data() +
                            (j * d.taps.size() + static_cast<size_t>(where - d.taps.begin())) *
                                2560);
            }
        }
    }
    std::vector<std::uint16_t> result;
    if (feedback && d.steps)
        feedback->hidden = copy_rows(working.view(), n, 10240);
    if (want_logits) {
        auto selected = working.view();
        if (!verify_block) {
            selected.data = working.bytes.data() + (n - 1) * 10240 * 2;
            selected.shape = {1, 10240};
        }
        result = d.readout(selected, false);
    }
    d.caches.swap(next);
    if (verify_block) {
        // Keep the old layer states by moving, not by copying every KV and recurrent cache.
        d.saved_caches = std::move(next);
        d.saved_used = d.used;
        d.saved_history = d.history;
    }
    d.history = lexical.history;
    d.used += static_cast<int>(n);
    return result;
}

int NativeDecoder::mtp_steps() const {
    return impl_->steps;
}

bool NativeDecoder::has_dflash() const {
    return !impl_->taps.empty();
}

std::vector<std::int32_t> NativeDecoder::external_proposals(int32_t anchor, int count, int seen,
                                                            const Rows& features) {
    auto& d = *impl_;
    const auto width = static_cast<int64_t>(d.taps.size()) * 2560;
    if (!d.backbone || count < 1 || count > 7 || anchor < 0 || anchor >= d.vocab || seen < 1 ||
        seen >= d.capacity || features.size() != static_cast<size_t>(d.capacity * width))
        throw std::invalid_argument("Invalid Flash-Next DFlash2 conditioning block");
    std::vector<int32_t> tokens(8, d.mask_id), positions(8);
    tokens[0] = anchor;
    auto embeds = embed_text(tokens);
    std::iota(positions.begin(), positions.end(), seen);
    const int stride = d.capacity + 8;
    std::vector<float> mask(8 * stride, -std::numeric_limits<float>::infinity());
    for (int i = 0; i < 8; ++i) {
        float* row = mask.data() + i * stride;
        int start = std::max(0, positions[i] - d.window + 1);
        if (start < seen)
            std::fill(row + start, row + seen, 0.F);
        std::fill(row + d.capacity, row + stride, 0.F);
    }
    auto draft = d.backbone->forward(
        {{"inputs_embeds", {embeds.data(), {8, 2560}, DType::kFloat16}},
         {"draft_positions", {positions.data(), {8}, DType::kInt32}},
         {"target_hidden",
          {const_cast<uint16_t*>(features.data()), {d.capacity, width}, DType::kFloat16}},
         {"draft_attention_mask", {mask.data(), {8, stride}, DType::kFloat32}}});
    auto hidden = draft.at("prediction_hidden"), proj = draft.at("projected_hidden");
    require_shape(hidden, DType::kFloat16, {7, 2560});
    require_shape(proj, DType::kFloat16, {7, 256});
    auto raw = d.vocabulary->forward({{"mixed", hidden}}).at("logits");
    require_shape(raw, DType::kFloat16, {7, d.vocab});
    auto top = d.top->forward({{"logits", raw}});
    auto ids = top.at("candidate_ids"), unary = top.at("unary_values");
    require_shape(ids, DType::kInt32, {7, 16});
    require_shape(unary, DType::kFloat32, {7, 16});
    std::vector<int32_t> proposed;
    for (int row = 0; row < count; ++row) {
        auto* candidates = static_cast<int32_t*>(ids.data) + row * 16;
        for (int j = 0; j < 16; ++j)
            if (candidates[j] < 0 || candidates[j] >= d.vocab)
                throw std::runtime_error("Invalid Flash-Next DFlash2 vocabulary candidate");
        auto scored =
            d.selector
                ->forward(
                    {{"previous_token", {&anchor, {1}, DType::kInt32}},
                     {"candidate_ids", {candidates, {16}, DType::kInt32}},
                     {"unary_values",
                      {static_cast<float*>(unary.data) + row * 16, {1, 16}, DType::kFloat32}},
                     {"projected_hidden",
                      {static_cast<uint16_t*>(proj.data) + row * 256, {1, 256}, DType::kFloat16}}})
                .at("selector_scores");
        require_shape(scored, DType::kFloat32, {1, 16});
        auto* scores = static_cast<const float*>(scored.data);
        if (!std::all_of(scores, scores + 16, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("Non-finite Flash-Next DFlash2 selector output");
        anchor = candidates[std::max_element(scores, scores + 16) - scores];
        proposed.push_back(anchor);
    }
    return proposed;
}

void NativeDecoder::finish_verification(bool commit) {
    auto& d = *impl_;
    if (d.saved_caches.empty())
        throw std::logic_error("No Flash-Next verification to finish");
    if (!commit) {
        d.caches.swap(d.saved_caches);
        d.history = d.saved_history;
        d.used = d.saved_used;
    }
    d.saved_caches.clear();
}

NativeDecoder::Rows NativeDecoder::embed_text(const std::vector<std::int32_t>& ids) {
    auto& d = *impl_;
    const auto n = static_cast<std::int64_t>(ids.size());
    if ((!d.steps && d.taps.empty()) || n < 1 || n > d.chunk)
        throw std::invalid_argument("Invalid Flash-Next draft embeddings");
    std::vector<std::int32_t> mask(n, 0);
    Rows unused(n * 2560);
    const auto hyper =
        d.embed
            ->forward({{"ids", {const_cast<std::int32_t*>(ids.data()), {n}, DType::kInt32}},
                       {"media_mask", {mask.data(), {n, 1}, DType::kInt32}},
                       {"media_vectors", {unused.data(), {n, 2560}, DType::kFloat16}}})
            .at("hyper");
    require_shape(hyper, DType::kFloat16, {n, 10240});
    auto* h = static_cast<const std::uint16_t*>(hyper.data);
    for (std::int64_t i = 0; i < n; ++i)
        std::copy_n(h + i * 10240, 2560, unused.data() + i * 2560);
    return unused;
}

NativeDecoder::Prediction NativeDecoder::predict(const Rows& embeddings, const Rows& feedback,
                                                 const std::vector<Position>& positions,
                                                 bool want_logits, bool bookmark) {
    auto& d = *impl_;
    const auto n = static_cast<std::int64_t>(positions.size());
    if (!d.steps || n < 1 || n > std::min(d.chunk, d.capacity - d.draft_used) ||
        embeddings.size() != positions.size() * 2560 ||
        feedback.size() != positions.size() * 10240 || (bookmark && !d.saved_draft_cache.empty()))
        throw std::invalid_argument("Invalid Flash-Next predictor inputs or cache transaction");
    const auto projection =
        d.mtp_input
            ->forward(
                {{"embedding",
                  {const_cast<std::uint16_t*>(embeddings.data()), {n, 2560}, DType::kFloat16}},
                 {"feedback",
                  {const_cast<std::uint16_t*>(feedback.data()), {n, 10240}, DType::kFloat16}}})
            .at("hyper");
    require_shape(projection, DType::kFloat16, {n, 10240});
    std::vector<std::int32_t> slots(n);
    std::iota(slots.begin(), slots.end(), d.draft_used);
    for (std::size_t i = 0; i < slots.size(); ++i) {
        auto row = rotary_row(positions[i], d.theta);
        std::copy(row.begin(), row.end(),
                  d.draft_rotary.begin() + static_cast<std::size_t>(slots[i]) * 64);
    }
    TensorMap args{{"hyper", projection},
                   {"position", {slots.data(), {n}, DType::kInt32}},
                   {"rotary", {d.draft_rotary.data(), {d.capacity, 64}, DType::kFloat32}}};
    for (auto& kv : d.draft_cache)
        args.emplace(kv.first, kv.second.view());
    auto out = run_decoder_layer(
        *d.mtp_layer, *d.mtp_expert, *d.combine, args,
        [&](std::int32_t id) { return d.read("mtp.expert." + std::to_string(id) + ".bin"); },
        ExpertFormat::kPredictorFp8);
    Prediction result;
    if (want_logits) {
        Tensor last{out.hyper.bytes.data() + (n - 1) * 10240 * 2, {1, 10240}, DType::kFloat16};
        result.hidden = copy_rows(last, 1, 10240);
        result.logits = d.readout(last, true);
    }
    if (bookmark) {
        d.saved_draft_cache = std::move(d.draft_cache);
        d.saved_draft_used = d.draft_used;
    }
    d.draft_cache = std::move(out.state);
    d.draft_used += static_cast<int>(n);
    return result;
}

void NativeDecoder::restore_predictor() {
    auto& d = *impl_;
    if (d.saved_draft_cache.empty())
        throw std::logic_error("No Flash-Next predictor bookmark");
    d.draft_cache = std::move(d.saved_draft_cache);
    d.saved_draft_cache.clear();
    d.draft_used = d.saved_draft_used;
}
} // namespace trtmc::qwen3_8_flash_next
