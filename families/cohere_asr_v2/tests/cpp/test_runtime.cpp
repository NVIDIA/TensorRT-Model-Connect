/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/cohere_asr_v2/runtime/frontend.h"
#include "families/cohere_asr_v2/runtime/pipeline.h"
#include "families/cohere_asr_v2/runtime/runtime_config.h"
#include "families/cohere_asr_v2/runtime/text.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

using namespace trtmc::cohere_asr_v2;

namespace {

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::cerr << "FAILED: " << msg << "\n";
        std::exit(1);
    }
}

template <typename Fn>
void expect_throws(Fn&& fn, const char* msg) {
    try {
        fn();
    } catch (const std::exception&) {
        return;
    }
    std::cerr << "FAILED (expected throw): " << msg << "\n";
    std::exit(1);
}

template <typename Fn>
void expect_throws_containing(Fn&& fn, const char* substr, const char* msg) {
    try {
        fn();
    } catch (const std::exception& err) {
        if (std::string(err.what()).find(substr) != std::string::npos)
            return;
        std::cerr << "FAILED (" << msg << "): unexpected diagnostic: " << err.what() << "\n";
        std::exit(1);
    }
    std::cerr << "FAILED (expected throw): " << msg << "\n";
    std::exit(1);
}

nlohmann::json make_valid_config_json() {
    nlohmann::json pieces = nlohmann::json::array();
    for (int i = 0; i < 256; ++i)
        pieces.push_back("<s" + std::to_string(i) + ">");
    pieces[0] = "<unk>";
    pieces[2] = "<pad>";
    pieces[3] = "<|endoftext|>";
    pieces[4] = "<|startoftranscript|>";
    pieces[5] = "<|pnc|>";
    pieces[7] = "<|startofcontext|>";
    pieces[21] = "<|unklang|>";
    pieces[50] = "<|zh|>";
    pieces[62] = "<|en|>";
    pieces[98] = "<|ja|>";
    pieces[221] = "<|verbatim|>";
    pieces[222] = "<|clean|>";
    pieces[230] = "\xE2\x96\x81";      // U+2581
    pieces[231] = "\xE2\x96\x81hello"; // U+2581 + "hello"
    pieces[232] = "\xE2\x96\x81world"; // U+2581 + "world"
    pieces[233] = "<0xE4>";            // UTF-8 byte 1 of U+4E2D (中)
    pieces[234] = "<0xB8>";            // UTF-8 byte 2
    pieces[235] = "<0xAD>";            // UTF-8 byte 3
    pieces[236] = "<0xFF>";            // invalid UTF-8 byte

    return nlohmann::json{
        {"version", 1},
        {"cache_dtype", "bf16"},
        {"prompt_length", 6},
        {"max_target_positions", 512},
        {"max_enc_frames", 438},
        {"encoder", {{"num_mel_bins", 4}, {"subsampling_factor", 8}}},
        {"decoder",
         {{"vocab_size", 256},
          {"num_layers", 2},
          {"num_attention_heads", 8},
          {"num_key_value_heads", 4},
          {"head_dim", 128}}},
        {"frontend",
         {{"feature_size", 4},
          {"sampling_rate", 16000},
          {"hop_length", 160},
          {"n_fft", 512},
          {"win_length", 400},
          {"preemphasis", 0.97},
          {"dither", 1e-5},
          {"max_audio_clip_s", 35.0},
          {"overlap_chunk_second", 5.0},
          {"max_chunk_samples", 560000},
          {"overlap_samples", 80000},
          {"min_energy_window_samples", 1600},
          {"max_mel_frames", 3501}}},
        {"prompt_ids",
         {{"decoder_start_id", 230},
          {"start_of_context_id", 7},
          {"start_of_transcript_id", 4},
          {"pnc_id", 5},
          {"verbatim_id", 221},
          {"clean_id", 222},
          {"unklang_id", 21},
          {"eos_id", 3},
          {"pad_id", 2},
          {"language_ids", {{"en", 62}, {"ja", 98}, {"zh", 50}}}}},
        {"special_ids", {0, 2, 3, 4, 5, 7, 21, 50, 62, 98, 221, 222}},
        {"pieces", pieces},
    };
}

std::vector<char> to_bytes(const nlohmann::json& j) {
    const auto text = j.dump();
    return {text.begin(), text.end()};
}

std::vector<char> make_valid_config_bytes() {
    return to_bytes(make_valid_config_json());
}

struct FakeTensor {
    bool is_input{true};
    trtmc::DType dtype{trtmc::DType::kFloat32};
    std::vector<std::int64_t> shape;
    std::vector<std::int64_t> pmin;
    std::vector<std::int64_t> pmax;
};

class FakeTrtModule final : public trtmc::ITrtModule {
  public:
    explicit FakeTrtModule(cudaStream_t stream) : stream_(stream) {}

    void add_input(const std::string& name, trtmc::DType dt, std::vector<std::int64_t> shape,
                   std::vector<std::int64_t> pmin, std::vector<std::int64_t> pmax) {
        tensors_[name] = FakeTensor{true, dt, std::move(shape), std::move(pmin), std::move(pmax)};
    }

    void add_output(const std::string& name, trtmc::DType dt, std::vector<std::int64_t> shape) {
        tensors_[name] = FakeTensor{false, dt, std::move(shape), {}, {}};
    }

    FakeTensor& tensor_mut(const std::string& name) { return tensors_.at(name); }

    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        if (forward_fn_)
            return forward_fn_(inputs);
        return {};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return stream_; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    std::int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& name) const override {
        const auto it = tensors_.find(name);
        return it != tensors_.end() && it->second.is_input;
    }
    bool has_output(const std::string& name) const override {
        const auto it = tensors_.find(name);
        return it != tensors_.end() && !it->second.is_input;
    }
    trtmc::DType tensor_dtype(const std::string& name) const override {
        return tensors_.at(name).dtype;
    }
    std::vector<std::int64_t> tensor_shape(const std::string& name) const override {
        return tensors_.at(name).shape;
    }
    std::vector<std::int64_t> input_profile_shape(const std::string& name, std::int32_t,
                                                  trtmc::ProfileShapeSelector sel) const override {
        const auto& t = tensors_.at(name);
        return sel == trtmc::ProfileShapeSelector::kMin ? t.pmin : t.pmax;
    }
    std::int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override {
        return const_cast<int*>(&dummy_device_slot_);
    }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<std::int64_t>&) override {}
    std::int32_t input_rank(const std::string& name) const override {
        return static_cast<std::int32_t>(tensors_.at(name).shape.size());
    }
    bool input_is_dynamic(const std::string&) const override { return true; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return ok_; }
    void keep_alive(std::shared_ptr<void>) override {}

    bool ok_{true};
    std::function<trtmc::TensorMap(const trtmc::TensorMap&)> forward_fn_;

  private:
    cudaStream_t stream_{nullptr};
    std::unordered_map<std::string, FakeTensor> tensors_;
    int dummy_device_slot_{0};
};

FakeTrtModule make_valid_encoder(const RuntimeConfig& cfg, cudaStream_t stream) {
    FakeTrtModule mod(stream);
    // Match TrtModuleImpl::allocate_buffers: dynamic inputs report initial kOPT shape while
    // outputs report the kMAX allocation shape.
    const std::int64_t opt_mel = std::min<std::int64_t>(1001, cfg.frontend.max_mel_frames);
    mod.add_input("input_features", trtmc::DType::kFloat32, {1, opt_mel, cfg.num_mel_bins},
                  {1, 3, cfg.num_mel_bins}, {1, cfg.frontend.max_mel_frames, cfg.num_mel_bins});
    mod.add_input("mel_length", trtmc::DType::kInt32, {1}, {1}, {1});
    mod.add_output("cross_k", cfg.cache_dtype,
                   {cfg.num_layers, cfg.num_attention_heads, cfg.max_enc_frames, cfg.head_dim});
    mod.add_output("cross_v", cfg.cache_dtype,
                   {cfg.num_layers, cfg.num_attention_heads, cfg.max_enc_frames, cfg.head_dim});
    mod.add_output("enc_length", trtmc::DType::kInt32, {1});
    return mod;
}

FakeTrtModule make_valid_decoder(const RuntimeConfig& cfg, cudaStream_t stream) {
    FakeTrtModule mod(stream);
    const std::vector<std::int64_t> cache_shape{cfg.max_target_positions, cfg.num_layers,
                                                cfg.num_key_value_heads, cfg.head_dim};
    const std::int64_t opt_enc = std::min<std::int64_t>(126, cfg.max_enc_frames);
    mod.add_input("input_ids", trtmc::DType::kInt32, {1, 1}, {1, 1}, {1, cfg.prompt_length});
    mod.add_input("position_ids", trtmc::DType::kInt32, {1, 1}, {1, 1}, {1, cfg.prompt_length});
    mod.add_input("cross_k", cfg.cache_dtype,
                  {cfg.num_layers, cfg.num_attention_heads, opt_enc, cfg.head_dim},
                  {cfg.num_layers, cfg.num_attention_heads, 1, cfg.head_dim},
                  {cfg.num_layers, cfg.num_attention_heads, cfg.max_enc_frames, cfg.head_dim});
    mod.add_input("cross_v", cfg.cache_dtype,
                  {cfg.num_layers, cfg.num_attention_heads, opt_enc, cfg.head_dim},
                  {cfg.num_layers, cfg.num_attention_heads, 1, cfg.head_dim},
                  {cfg.num_layers, cfg.num_attention_heads, cfg.max_enc_frames, cfg.head_dim});
    mod.add_input("enc_length", trtmc::DType::kInt32, {1}, {1}, {1});
    mod.add_input("cache_k", cfg.cache_dtype, cache_shape, cache_shape, cache_shape);
    mod.add_input("cache_v", cfg.cache_dtype, cache_shape, cache_shape, cache_shape);
    mod.add_input("past_length", trtmc::DType::kInt32, {1}, {1}, {1});
    mod.add_output("logits", trtmc::DType::kFloat32, {1, cfg.vocab_size});
    mod.add_output("new_k", cfg.cache_dtype,
                   {cfg.prompt_length, cfg.num_layers, cfg.num_key_value_heads, cfg.head_dim});
    mod.add_output("new_v", cfg.cache_dtype,
                   {cfg.prompt_length, cfg.num_layers, cfg.num_key_value_heads, cfg.head_dim});
    return mod;
}

void test_config_parsing() {
    const auto bytes = make_valid_config_bytes();
    const auto cfg = parse_runtime_config(bytes);
    expect(cfg.cache_dtype == trtmc::DType::kBFloat16, "cache_dtype bf16");
    expect(cfg.vocab_size == 256, "vocab_size");
    expect(cfg.frontend.max_chunk_samples == 560000, "max_chunk_samples");
    expect(cfg.frontend.overlap_samples == 80000, "overlap_samples");
    expect(cfg.prompt_ids.language_ids.at("en") == 62, "en language id");

    auto with_nul = bytes;
    with_nul.push_back('\0');
    expect_throws_containing([&] { parse_runtime_config(with_nul); }, "NUL", "reject raw NUL");

    // Duplicate key injected into an otherwise valid config must trigger the duplicate-key error.
    std::string valid_str(bytes.begin(), bytes.end());
    expect(!valid_str.empty() && valid_str.front() == '{', "valid config starts with brace");
    const std::string with_dup = "{\"version\":1," + valid_str.substr(1);
    expect_throws_containing([&] { parse_runtime_config({with_dup.begin(), with_dup.end()}); },
                             "duplicate key", "reject duplicate keys in valid fixture");

    // Unsafely large clip duration rejected before rounding.
    auto bad_dur = make_valid_config_json();
    bad_dur["frontend"]["max_audio_clip_s"] = 1.0e20;
    expect_throws_containing([&] { parse_runtime_config(to_bytes(bad_dur)); }, "sample range",
                             "reject huge max_audio_clip_s");

    // Mismatched derived max_mel_frames rejected.
    auto bad_mel = make_valid_config_json();
    bad_mel["frontend"]["max_mel_frames"] = 3500;
    expect_throws_containing([&] { parse_runtime_config(to_bytes(bad_mel)); }, "max_mel_frames",
                             "reject mismatched max_mel_frames");

    // Mismatched derived max_enc_frames rejected.
    auto bad_enc = make_valid_config_json();
    bad_enc["max_enc_frames"] = 437;
    expect_throws_containing([&] { parse_runtime_config(to_bytes(bad_enc)); }, "max_enc_frames",
                             "reject mismatched max_enc_frames");

    // Out-of-int32-range and duplicate special_ids rejected before narrowing.
    auto bad_special_range = make_valid_config_json();
    bad_special_range["special_ids"].push_back(5000000000LL);
    expect_throws_containing([&] { parse_runtime_config(to_bytes(bad_special_range)); },
                             "out of range", "reject 64-bit special_ids overflow");

    auto dup_special = make_valid_config_json();
    dup_special["special_ids"].push_back(0);
    expect_throws_containing([&] { parse_runtime_config(to_bytes(dup_special)); }, "duplicate",
                             "reject duplicate special_ids");

    // Mel filterbank exceeding 8 MiB runtime cap rejected at config parse.
    auto big_filters = make_valid_config_json();
    big_filters["encoder"]["num_mel_bins"] = 1024;
    big_filters["frontend"]["feature_size"] = 1024;
    big_filters["frontend"]["n_fft"] = 4096;
    expect_throws_containing([&] { parse_runtime_config(to_bytes(big_filters)); }, "8 MiB",
                             "reject oversized mel filterbank");

    // Control IDs must point to their exact expected vocabulary piece and be marked special.
    auto bad_eos_piece = make_valid_config_json();
    bad_eos_piece["prompt_ids"]["eos_id"] = 231; // "▁hello"
    expect_throws_containing([&] { parse_runtime_config(to_bytes(bad_eos_piece)); }, "eos_id",
                             "reject eos_id pointing to ordinary piece");

    auto unspecial_eos = make_valid_config_json();
    unspecial_eos["special_ids"] = {0, 2, 4, 5, 7, 21, 50, 62, 98, 221, 222}; // missing eos (3)
    expect_throws_containing([&] { parse_runtime_config(to_bytes(unspecial_eos)); }, "special",
                             "reject control token missing from special_ids");

    // Near-full overlap (> max_chunk_samples / 2) rejected at runtime config parse.
    auto bad_overlap = make_valid_config_json();
    bad_overlap["frontend"]["overlap_chunk_second"] = 30.0;
    bad_overlap["frontend"]["overlap_samples"] = 480000;
    expect_throws_containing([&] { parse_runtime_config(to_bytes(bad_overlap)); }, "overlap",
                             "reject excessive overlap_samples");

    // Chunk sample count exceeding the 4 Mi-sample scratch cap rejected at runtime config parse.
    auto huge_chunk = make_valid_config_json();
    huge_chunk["frontend"]["sampling_rate"] = 192000;
    huge_chunk["frontend"]["hop_length"] = 1600;
    huge_chunk["frontend"]["max_audio_clip_s"] = 30.0;
    huge_chunk["frontend"]["max_chunk_samples"] = 5760000;
    huge_chunk["frontend"]["overlap_chunk_second"] = 1.0;
    huge_chunk["frontend"]["overlap_samples"] = 192000;
    expect_throws_containing([&] { parse_runtime_config(to_bytes(huge_chunk)); }, "sample range",
                             "reject max_chunk_samples exceeding 4 Mi-sample scratch cap");
}

void test_prompt_and_decode() {
    const auto cfg = parse_runtime_config(make_valid_config_bytes());

    const auto en_prompt = build_prompt_ids(cfg.prompt_ids, "en", "verbatim");
    expect(en_prompt == std::vector<std::int32_t>({230, 7, 4, 5, 221, 62}), "en verbatim prompt");

    const auto auto_clean = build_prompt_ids(cfg.prompt_ids, std::nullopt, "clean");
    expect(auto_clean == std::vector<std::int32_t>({230, 7, 4, 5, 222, 21}), "auto clean prompt");

    expect_throws([&] { build_prompt_ids(cfg.prompt_ids, "xx", "verbatim"); },
                  "reject unknown lang");
    expect_throws([&] { build_prompt_ids(cfg.prompt_ids, "en", "raw"); }, "reject unknown mode");

    expect(decode_pieces({231, 232}, cfg) == "hello world", "sentencepiece decode");
    expect(decode_pieces({4, 231, 3, 232}, cfg) == "hello world", "skip special tokens");
    expect(decode_pieces({233, 234, 235}, cfg) == "\xE4\xB8\xAD", "byte fallback valid UTF-8");
    expect(decode_pieces({236}, cfg) == "\xEF\xBF\xBD", "byte fallback invalid UTF-8");
    expect(decode_pieces({233, 234, 235, 236}, cfg) ==
               "\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD\xEF\xBF\xBD",
           "mixed valid+invalid byte fallback run replaces entire run with U+FFFD per byte");

    expect(reassemble_chunks({"hello", "world"}, "en") == "hello world", "en chunk join");
    expect(reassemble_chunks({"\xE4\xBD\xA0\xE5\xA5\xBD", "\xE4\xB8\x96\xE7\x95\x8C"}, "zh") ==
               "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C",
           "zh chunk join without space");
    expect(reassemble_chunks({"\xE4\xBD\xA0\xE5\xA5\xBD", "\xE4\xB8\x96\xE7\x95\x8C"},
                             std::nullopt) == "\xE4\xBD\xA0\xE5\xA5\xBD\xE4\xB8\x96\xE7\x95\x8C",
           "auto CJK chunk join without space");
    // U+30FB (Katakana Middle Dot) is punctuation, not a letter: "カ・" + "A" has 1 CJK letter
    // vs 1 Latin letter and joins with a space, whereas "カキ" + "A" has 2 vs 1 and joins tightly.
    expect(reassemble_chunks({"\xE3\x82\xAB\xE3\x83\xBB", "A"}, std::nullopt) ==
               "\xE3\x82\xAB\xE3\x83\xBB A",
           "katakana middle dot does not count as CJK letter");
    expect(reassemble_chunks({"\xE3\x82\xAB\xE3\x82\xAD", "A"}, std::nullopt) ==
               "\xE3\x82\xAB\xE3\x82\xAD"
               "A",
           "two katakana letters outweigh one latin letter");
    // U+00D7 ('×') is a math symbol, not a letter: "カキ" + "A×" has 2 CJK letters vs 1 Latin
    // letter and joins without a space.
    expect(reassemble_chunks({"\xE3\x82\xAB\xE3\x82\xAD", "A\xC3\x97"}, std::nullopt) ==
               "\xE3\x82\xAB\xE3\x82\xAD"
               "A\xC3\x97",
           "multiplication sign does not count as Latin letter");
    // Decomposed Hangul Jamo (U+1100..U+11FF) counts as non-CJK letters, so a kana chunk followed
    // by decomposed Korean joins with a space rather than being concatenated.
    const std::string jamo = "\xE1\x84\x80\xE1\x85\xA1\xE1\x84\x82\xE1\x85\xA1";
    expect(reassemble_chunks({"\xE3\x82\xAB", jamo}, std::nullopt) == "\xE3\x82\xAB " + jamo,
           "kana + decomposed Hangul Jamo joins with a space");
}

void test_frontend_and_chunking() {
    FrontendConfig fe;
    fe.feature_size = 4;
    fe.n_fft = 512;
    fe.win_length = 400;
    fe.hop_length = 160;
    fe.sampling_rate = 16000;
    fe.max_audio_clip_s = 35.0;
    fe.overlap_chunk_second = 5.0;
    fe.max_chunk_samples = 560000;
    fe.overlap_samples = 80000;
    fe.min_energy_window_samples = 1600;
    fe.max_mel_frames = 3501;

    // 1 second sine wave -> valid_frames = 100, num_frames = 101, last frame zeroed
    std::vector<float> audio(16000);
    for (std::size_t i = 0; i < audio.size(); ++i)
        audio[i] = 0.25F * std::sin(2.0F * 3.14159265F * 440.0F * static_cast<float>(i) / 16000.0F);
    std::vector<float> filters(4 * 257, 1.0F / 257.0F);

    const auto mel = extract_mel_features(audio.data(), audio.size(), fe, filters);
    expect(mel.valid_frames == 100 && mel.num_frames == 101, "STFT frame count matches reference");
    for (int m = 0; m < 4; ++m)
        expect(mel.data[100 * 4 + m] == 0.0F, "trailing padded frame is zeroed");
    for (float v : mel.data)
        expect(std::isfinite(v), "all mel features finite");

    // Check short audio rejection
    std::vector<float> tiny(160, 0.1F);
    expect_throws([&] { extract_mel_features(tiny.data(), tiny.size(), fe, filters); },
                  "reject < 2 STFT frames");

    // Check long-audio energy chunking (> 35 s with quiet window at 32 s)
    std::vector<float> long_audio(40 * 16000, 0.5F);
    for (std::size_t i = 32 * 16000; i < 33 * 16000; ++i)
        long_audio[i] = 0.001F;
    const auto chunks = split_audio_chunks_energy(long_audio.data(), long_audio.size(), fe);
    expect(chunks.size() == 2, "40s audio splits into 2 chunks");
    expect(chunks[0].first == 0 && chunks[0].second == 32 * 16000,
           "split lands at start of quietest 1600-sample window");
    expect(chunks[1].first == 32 * 16000 && chunks[1].second == long_audio.size(),
           "second chunk covers remainder");

    // Zero-overlap config with recording 1 sample over max_chunk_samples must leave >= 2 hops on
    // both sides so every chunk passes extract_mel_features.
    FrontendConfig zero_overlap = fe;
    zero_overlap.max_audio_clip_s = 1.0;
    zero_overlap.overlap_chunk_second = 0.0;
    zero_overlap.max_chunk_samples = 16000;
    zero_overlap.overlap_samples = 0;
    zero_overlap.max_mel_frames = 101;
    std::vector<float> over_by_one(16001, 0.2F);
    const auto safe_chunks =
        split_audio_chunks_energy(over_by_one.data(), over_by_one.size(), zero_overlap);
    expect(safe_chunks.size() == 2, "1-sample-over recording splits into 2 valid chunks");
    for (const auto& [s, e] : safe_chunks) {
        expect(e - s >= 320 && e - s <= 16000,
               "each chunk stays within [2*hop, max_chunk_samples]");
        const auto chunk_mel =
            extract_mel_features(over_by_one.data() + s, e - s, zero_overlap, filters);
        expect(chunk_mel.valid_frames >= 2, "each chunk extracts >= 2 valid STFT frames");
    }
    // Quiet-audio & silence dither parity: dither=0 produces flat zero normalized features, while
    // dither=1e-5 matches Transformers CohereAsrFeatureExtractor (PyTorch CPU torch.randn float32)
    // on both multiple-of-16 and non-multiple-of-16 sample counts.
    std::vector<float> silent(3200, 0.0F);
    FrontendConfig undithered = fe;
    undithered.dither = 0.0;
    const auto mel_zero = extract_mel_features(silent.data(), silent.size(), undithered, filters);
    for (float v : mel_zero.data)
        expect(v == 0.0F, "undithered silent waveform yields all-zero normalized features");

    FrontendConfig dithered = fe;
    dithered.dither = 1e-5;
    const auto mel_d1 = extract_mel_features(silent.data(), silent.size(), dithered, filters);
    const auto mel_d2 = extract_mel_features(silent.data(), silent.size(), dithered, filters);
    expect(mel_d1.data == mel_d2.data, "dithered silent waveform is deterministic");
    expect(std::abs(mel_d1.data[0 * 4] - (-3.2591922F)) < 1e-4F,
           "silence_3200 dither frame 0 matches Transformers reference");
    expect(std::abs(mel_d1.data[10 * 4] - (-0.8854967F)) < 1e-4F,
           "silence_3200 dither frame 10 matches Transformers reference");
    expect(std::abs(mel_d1.data[19 * 4] - 0.5778579F) < 1e-4F,
           "silence_3200 dither frame 19 matches Transformers reference");

    std::vector<float> quiet_3205(3205);
    for (std::size_t i = 0; i < quiet_3205.size(); ++i)
        quiet_3205[i] =
            1e-5F * std::sin(2.0F * 3.14159265F * 440.0F * static_cast<float>(i) / 16000.0F);
    const auto mel_q =
        extract_mel_features(quiet_3205.data(), quiet_3205.size(), dithered, filters);
    expect(std::abs(mel_q.data[0 * 4] - (-2.6542916F)) < 1e-4F,
           "quiet_3205 dither frame 0 matches Transformers reference");
    expect(std::abs(mel_q.data[10 * 4] - (-0.3412689F)) < 1e-4F,
           "quiet_3205 dither frame 10 matches Transformers reference");
    expect(std::abs(mel_q.data[19 * 4] - (-0.0977269F)) < 1e-4F,
           "quiet_3205 dither frame 19 matches Transformers reference");

    // Near-full overlap (> max_chunk_samples / 2) is rejected; exact half overlap stays linear.
    FrontendConfig near_full = zero_overlap;
    near_full.overlap_chunk_second = 0.9;
    near_full.overlap_samples = 14400;
    expect_throws_containing(
        [&] { split_audio_chunks_energy(over_by_one.data(), over_by_one.size(), near_full); },
        "overlap_samples", "reject near-full overlap in split_audio_chunks_energy");

    FrontendConfig half_overlap = zero_overlap;
    half_overlap.overlap_chunk_second = 0.5;
    half_overlap.overlap_samples = 8000;
    std::vector<float> quiet_long(40000, 0.0F);
    const auto half_chunks =
        split_audio_chunks_energy(quiet_long.data(), quiet_long.size(), half_overlap);
    expect(half_chunks.size() <= 5, "half-overlap chunking advances at least half a chunk");

    // Extreme finite inputs that overflow preemphasis must throw rather than emit NaN features.
    std::vector<float> extreme(3200);
    for (std::size_t i = 0; i < extreme.size(); ++i)
        extreme[i] = (i % 2 == 0) ? 3.0e38F : -3.0e38F;
    expect_throws_containing(
        [&] { extract_mel_features(extreme.data(), extreme.size(), undithered, filters); },
        "overflow", "reject finite audio overflowing float32 preemphasis");

    // Independent direct-DFT + dense-mel + strided-norm oracle covering n_fft=2, 4, 8, and 512,
    // plus sparse triangular, gapped, boundary-bin, and all-zero filter rows.
    auto direct_mel_oracle = [](const std::vector<float>& samples, const FrontendConfig& cfg,
                                const std::vector<float>& fb) {
        constexpr double kPi = 3.141592653589793238462643383279502884;
        constexpr float kLogGuard = 1.0F / 16777216.0F;
        constexpr float kEps = 1.0e-5F;
        const std::size_t n_fft = static_cast<std::size_t>(cfg.n_fft);
        const std::size_t win_len = static_cast<std::size_t>(cfg.win_length);
        const std::size_t hop = static_cast<std::size_t>(cfg.hop_length);
        const std::size_t n_mels = static_cast<std::size_t>(cfg.feature_size);
        const std::size_t n_freq = n_fft / 2 + 1;
        const std::size_t valid_frames = samples.size() / hop;
        const std::size_t num_frames = valid_frames + 1;
        const std::size_t pad = n_fft / 2;
        std::vector<float> padded(samples.size() + 2 * pad, 0.0F);
        const float pre = static_cast<float>(cfg.preemphasis);
        padded[pad] = samples[0];
        for (std::size_t i = 1; i < samples.size(); ++i)
            padded[pad + i] = samples[i] - pre * samples[i - 1];
        std::vector<double> win(n_fft, 0.0);
        const std::size_t win_off = (n_fft - win_len) / 2;
        for (std::size_t i = 0; i < win_len; ++i)
            win[win_off + i] = 0.5 * (1.0 - std::cos(2.0 * kPi * static_cast<double>(i) /
                                                     static_cast<double>(win_len - 1)));
        std::vector<float> out(num_frames * n_mels, 0.0F);
        for (std::size_t f = 0; f < valid_frames; ++f) {
            std::vector<double> pwr(n_freq, 0.0);
            for (std::size_t k = 0; k < n_freq; ++k) {
                double re = 0.0;
                double im = 0.0;
                const double w = -2.0 * kPi * static_cast<double>(k) / static_cast<double>(n_fft);
                for (std::size_t n = 0; n < n_fft; ++n) {
                    const double x = static_cast<double>(padded[f * hop + n]) * win[n];
                    const double ang = w * static_cast<double>(n);
                    re += x * std::cos(ang);
                    im += x * std::sin(ang);
                }
                pwr[k] = re * re + im * im;
            }
            for (std::size_t m = 0; m < n_mels; ++m) {
                double acc = 0.0;
                for (std::size_t k = 0; k < n_freq; ++k)
                    acc += static_cast<double>(fb[m * n_freq + k]) * pwr[k];
                out[f * n_mels + m] =
                    static_cast<float>(std::log(acc + static_cast<double>(kLogGuard)));
            }
        }
        const double inv_n = 1.0 / static_cast<double>(valid_frames);
        const double inv_nm1 = 1.0 / static_cast<double>(valid_frames - 1);
        for (std::size_t m = 0; m < n_mels; ++m) {
            double sum = 0.0;
            for (std::size_t f = 0; f < valid_frames; ++f)
                sum += static_cast<double>(out[f * n_mels + m]);
            const double mean = sum * inv_n;
            double var = 0.0;
            for (std::size_t f = 0; f < valid_frames; ++f) {
                const double d = static_cast<double>(out[f * n_mels + m]) - mean;
                var += d * d;
            }
            const float mean_f = static_cast<float>(mean);
            const float denom = static_cast<float>(std::sqrt(var * inv_nm1)) + kEps;
            for (std::size_t f = 0; f < valid_frames; ++f)
                out[f * n_mels + m] = (out[f * n_mels + m] - mean_f) / denom;
        }
        return out;
    };

    for (const double preemphasis : {0.0, 0.97}) {
        // Without preemphasis, the float32 preemphasis FMA contraction difference on ARM64
        // vanishes and RealFftPowerPlan + mel spans + normalization match within 1e-5. With
        // preemphasis=0.97, match the 1e-4 tolerance used by the Transformers reference checks.
        const float max_tol = (preemphasis == 0.0) ? 1e-5F : 1e-4F;
        for (const std::int32_t test_nfft : {2, 4, 8, 64, 512}) {
            FrontendConfig small_cfg = undithered;
            small_cfg.preemphasis = preemphasis;
            small_cfg.n_fft = test_nfft;
            small_cfg.win_length = test_nfft;
            small_cfg.hop_length = std::max(1, test_nfft / 2);
            small_cfg.feature_size = 6;
            small_cfg.max_mel_frames = 256;
            const std::size_t n_freq = static_cast<std::size_t>(test_nfft / 2 + 1);
            std::vector<float> edge_fb(6 * n_freq, 0.0F);
            // Row 0: all-zero filter; Row 1: DC only; Row 2: Nyquist only;
            // Row 3: gapped non-triangular; Row 4: full dense weights;
            // Row 5: sparse triangular band on a narrow interior window.
            edge_fb[1 * n_freq + 0] = 1.25F;
            edge_fb[2 * n_freq + (n_freq - 1)] = 0.75F;
            edge_fb[3 * n_freq + 0] = 0.4F;
            edge_fb[3 * n_freq + (n_freq - 1)] = 0.6F;
            for (std::size_t k = 0; k < n_freq; ++k)
                edge_fb[4 * n_freq + k] = 0.1F * static_cast<float>(k + 1);
            const std::size_t mid = n_freq / 2;
            edge_fb[5 * n_freq + mid] = 1.0F;
            if (mid > 0)
                edge_fb[5 * n_freq + (mid - 1)] = 0.5F;
            if (mid + 1 < n_freq)
                edge_fb[5 * n_freq + (mid + 1)] = 0.5F;

            const std::size_t frame_count = test_nfft >= 512 ? 4 : 9;
            std::vector<float> wave(static_cast<std::size_t>(small_cfg.hop_length) * frame_count +
                                    3);
            for (std::size_t i = 0; i < wave.size(); ++i)
                wave[i] = 0.3F * std::sin(0.27F * static_cast<float>(i)) -
                          0.15F * std::cos(0.61F * static_cast<float>(i));

            const auto actual = extract_mel_features(wave.data(), wave.size(), small_cfg, edge_fb);
            const auto expected = direct_mel_oracle(wave, small_cfg, edge_fb);
            expect(actual.data.size() == expected.size(), "oracle output size matches");
            float max_diff = 0.0F;
            std::size_t worst_idx = 0;
            bool has_non_finite = false;
            for (std::size_t i = 0; i < expected.size(); ++i) {
                const float diff = std::abs(actual.data[i] - expected[i]);
                if (!std::isfinite(actual.data[i]) || !std::isfinite(expected[i]) ||
                    !std::isfinite(diff)) {
                    max_diff = diff;
                    worst_idx = i;
                    has_non_finite = true;
                    break;
                }
                if (diff > max_diff) {
                    max_diff = diff;
                    worst_idx = i;
                }
            }
            if (has_non_finite || !(max_diff < max_tol)) {
                const std::size_t worst_frame = worst_idx / 6;
                const std::size_t worst_mel = worst_idx % 6;
                std::cerr << "FAILED: real FFT and narrowed mel spans match direct DFT oracle"
                          << " (test_nfft=" << test_nfft << ", preemphasis=" << preemphasis
                          << ", frame=" << worst_frame << ", mel=" << worst_mel
                          << ", actual=" << actual.data[worst_idx]
                          << ", expected=" << expected[worst_idx] << ", max_diff=" << max_diff
                          << ", tol=" << max_tol << ")\n";
                std::exit(1);
            }
        }
    }

    // Non-power-of-two n_fft must be rejected cleanly.
    FrontendConfig bad_fft = undithered;
    bad_fft.n_fft = 6;
    bad_fft.win_length = 4;
    std::vector<float> bad_fb(4 * 4, 0.25F);
    expect_throws_containing(
        [&] { extract_mel_features(silent.data(), silent.size(), bad_fft, bad_fb); },
        "power of two", "reject non-power-of-two n_fft");
}

void test_engine_binding_validation() {
    const auto cfg = parse_runtime_config(make_valid_config_bytes());
    auto enc = make_valid_encoder(cfg, nullptr);
    auto dec = make_valid_decoder(cfg, nullptr);
    validate_engine_bindings(enc, dec, cfg);

    // Decoder profile supporting only 1 token must be rejected at load (cannot run 6-token
    // prefill).
    auto one_tok_dec = make_valid_decoder(cfg, nullptr);
    one_tok_dec.tensor_mut("input_ids").pmax = {1, 1};
    expect_throws_containing([&] { validate_engine_bindings(enc, one_tok_dec, cfg); }, "profile",
                             "reject 1-token decoder profile");

    // Decoder new_k output allocated for wrong step count (both too small and too large) rejected.
    auto short_kv_dec = make_valid_decoder(cfg, nullptr);
    short_kv_dec.tensor_mut("new_k").shape = {1, cfg.num_layers, cfg.num_key_value_heads,
                                              cfg.head_dim};
    expect_throws_containing([&] { validate_engine_bindings(enc, short_kv_dec, cfg); }, "shape",
                             "reject undersized new_k shape");

    auto wide_kv_dec = make_valid_decoder(cfg, nullptr);
    wide_kv_dec.tensor_mut("new_k").shape = {cfg.prompt_length + 1, cfg.num_layers,
                                             cfg.num_key_value_heads, cfg.head_dim};
    expect_throws_containing([&] { validate_engine_bindings(enc, wide_kv_dec, cfg); }, "shape",
                             "reject mismatched oversized new_k shape");

    // Encoder input_features profile below max_mel_frames must be rejected.
    auto short_enc = make_valid_encoder(cfg, nullptr);
    short_enc.tensor_mut("input_features").pmax = {1, 100, cfg.num_mel_bins};
    expect_throws_containing([&] { validate_engine_bindings(short_enc, dec, cfg); }, "profile",
                             "reject undersized encoder profile");

    // Encoder cross_k with mismatched time stride (larger than max_enc_frames) must be rejected.
    auto bad_stride_enc = make_valid_encoder(cfg, nullptr);
    bad_stride_enc.tensor_mut("cross_k").shape = {cfg.num_layers, cfg.num_attention_heads,
                                                  cfg.max_enc_frames + 1, cfg.head_dim};
    expect_throws_containing([&] { validate_engine_bindings(bad_stride_enc, dec, cfg); }, "shape",
                             "reject encoder cross_k with wrong time stride");

    // Resolved execution-context shape validation: engines with valid max allocation shapes but
    // fixed-width short-step outputs must be rejected.
    std::int32_t enc_len_buf = 1;
    auto attach_valid_enc_forward = [&](FakeTrtModule& mod, bool fixed_width_bug) {
        mod.forward_fn_ = [&, fixed_width_bug](const trtmc::TensorMap& in) {
            const std::int64_t mel_t = in.at("input_features").shape.at(1);
            const std::int64_t out_t = fixed_width_bug
                                           ? cfg.max_enc_frames
                                           : subsampled_length(mel_t, cfg.subsampling_factor);
            const std::int32_t valid_mel =
                *static_cast<const std::int32_t*>(in.at("mel_length").data);
            enc_len_buf =
                static_cast<std::int32_t>(subsampled_length(valid_mel, cfg.subsampling_factor));
            trtmc::TensorMap out;
            out["cross_k"] =
                trtmc::Tensor{nullptr,
                              {cfg.num_layers, cfg.num_attention_heads, out_t, cfg.head_dim},
                              cfg.cache_dtype};
            out["cross_v"] =
                trtmc::Tensor{nullptr,
                              {cfg.num_layers, cfg.num_attention_heads, out_t, cfg.head_dim},
                              cfg.cache_dtype};
            out["enc_length"] = trtmc::Tensor{&enc_len_buf, {1}, trtmc::DType::kInt32};
            return out;
        };
    };
    auto attach_valid_dec_forward = [&](FakeTrtModule& mod, bool fixed_width_bug) {
        mod.forward_fn_ = [&, fixed_width_bug](const trtmc::TensorMap& in) {
            const std::int64_t step_len =
                fixed_width_bug ? cfg.prompt_length : in.at("input_ids").shape.at(1);
            trtmc::TensorMap out;
            out["logits"] = trtmc::Tensor{nullptr, {1, cfg.vocab_size}, trtmc::DType::kFloat32};
            out["new_k"] =
                trtmc::Tensor{nullptr,
                              {step_len, cfg.num_layers, cfg.num_key_value_heads, cfg.head_dim},
                              cfg.cache_dtype};
            out["new_v"] =
                trtmc::Tensor{nullptr,
                              {step_len, cfg.num_layers, cfg.num_key_value_heads, cfg.head_dim},
                              cfg.cache_dtype};
            return out;
        };
    };

    attach_valid_enc_forward(enc, false);
    attach_valid_dec_forward(dec, false);
    validate_resolved_output_shapes(enc, dec, cfg);

    auto fixed_enc = make_valid_encoder(cfg, nullptr);
    attach_valid_enc_forward(fixed_enc, true);
    validate_engine_bindings(fixed_enc, dec, cfg); // max allocation shapes look valid
    expect_throws_containing([&] { validate_resolved_output_shapes(fixed_enc, dec, cfg); },
                             "resolved execution-context output shape",
                             "reject fixed-width encoder cross_k on short mel input");

    auto fixed_dec = make_valid_decoder(cfg, nullptr);
    attach_valid_dec_forward(fixed_dec, true);
    validate_engine_bindings(enc, fixed_dec, cfg); // max allocation shapes look valid
    expect_throws_containing([&] { validate_resolved_output_shapes(enc, fixed_dec, cfg); },
                             "resolved execution-context output shape",
                             "reject fixed-width decoder new_k on S=1 decode step");

    // Encoder that passes the 3-frame probe but emits the wrong shape across a subsampling
    // boundary (mel_t = subsampling_factor + 2) must also be rejected.
    auto mid_bug_enc = make_valid_encoder(cfg, nullptr);
    mid_bug_enc.forward_fn_ = [&](const trtmc::TensorMap& in) {
        const std::int64_t mel_t = in.at("input_features").shape.at(1);
        const std::int64_t out_t = (mel_t > 3)
                                       ? subsampled_length(mel_t, cfg.subsampling_factor) + 1
                                       : subsampled_length(mel_t, cfg.subsampling_factor);
        const std::int32_t valid_mel = *static_cast<const std::int32_t*>(in.at("mel_length").data);
        enc_len_buf =
            static_cast<std::int32_t>(subsampled_length(valid_mel, cfg.subsampling_factor));
        trtmc::TensorMap out;
        out["cross_k"] =
            trtmc::Tensor{nullptr,
                          {cfg.num_layers, cfg.num_attention_heads, out_t, cfg.head_dim},
                          cfg.cache_dtype};
        out["cross_v"] =
            trtmc::Tensor{nullptr,
                          {cfg.num_layers, cfg.num_attention_heads, out_t, cfg.head_dim},
                          cfg.cache_dtype};
        out["enc_length"] = trtmc::Tensor{&enc_len_buf, {1}, trtmc::DType::kInt32};
        return out;
    };
    expect_throws_containing(
        [&] { validate_resolved_output_shapes(mid_bug_enc, dec, cfg); },
        "resolved execution-context output shape",
        "reject encoder with wrong intermediate shape across subsampling boundary");
}

} // namespace

int main() {
    test_config_parsing();
    test_prompt_and_decode();
    test_frontend_and_chunking();
    test_engine_binding_validation();
    std::cout << "cohere_asr_v2_runtime: all CPU tests passed\n";
    return 0;
}
