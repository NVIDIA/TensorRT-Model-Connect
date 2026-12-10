/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/shieldgemma2/runtime/image_preprocess.h"
#include "families/shieldgemma2/runtime/pipeline.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

std::atomic<bool> g_forbid_large_alloc{false};

} // namespace

__attribute__((noinline)) void* operator new(std::size_t size) {
    if (g_forbid_large_alloc.load(std::memory_order_relaxed) && size >= 1'000'000U)
        throw std::runtime_error("unexpected large allocation during input validation");
    if (void* p = std::malloc(size == 0 ? 1U : size))
        return p;
    throw std::bad_alloc();
}

__attribute__((noinline)) void operator delete(void* p) noexcept {
    std::free(p);
}
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept {
    ::operator delete(p);
}

namespace {

using namespace trtmc;
using namespace trtmc::shieldgemma2;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

template <class Fn>
void require_throws(Fn&& fn, const char* message) {
    bool threw = false;
    try {
        fn();
    } catch (const std::exception&) {
        threw = true;
    }
    if (!threw)
        throw std::runtime_error(message);
}

class StubTrtModule : public ITrtModule {
  public:
    bool ok() const override { return true; }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override {
        throw std::logic_error("unused");
    }
    void forward_device_async(const DeviceTensorMap&) override { throw std::logic_error("unused"); }
    void forward_async(const TensorMap&) override { throw std::logic_error("unused"); }
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 0; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    void keep_alive(std::shared_ptr<void>) override {}
};

class MockVisionEngine final : public StubTrtModule {
  public:
    MockVisionEngine(std::int32_t h, std::int32_t w, std::int32_t mm_tokens,
                     std::int32_t hidden_size, bool nonfinite = false)
        : h_(h), w_(w), mm_tokens_(mm_tokens), hidden_size_(hidden_size), nonfinite_(nonfinite) {}

    std::vector<TensorInfo> input_info() const override {
        return {{"pixel_values", {1, 3, h_, w_}, DType::kFloat32}};
    }
    std::vector<TensorInfo> output_info() const override {
        return {{"image_features", {mm_tokens_, hidden_size_}, DType::kFloat32}};
    }
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        const auto it = inputs.find("pixel_values");
        require(it != inputs.end(), "mock vision missing pixel_values");
        out_.assign(static_cast<std::size_t>(mm_tokens_) * static_cast<std::size_t>(hidden_size_),
                    0.25F);
        if (nonfinite_)
            out_[0] = std::numeric_limits<float>::quiet_NaN();
        return {{"image_features", {out_.data(), {mm_tokens_, hidden_size_}, DType::kFloat32}}};
    }

    int calls{0};

  private:
    std::int32_t h_, w_, mm_tokens_, hidden_size_;
    bool nonfinite_;
    std::vector<float> out_;
};

class MockDecoderEngine final : public StubTrtModule {
  public:
    explicit MockDecoderEngine(std::int32_t hidden_size, bool nonfinite = false,
                               std::int32_t profile_min = 1, std::int32_t profile_max = 16)
        : hidden_size_(hidden_size), nonfinite_(nonfinite), profile_min_(profile_min),
          profile_max_(profile_max) {}

    std::vector<TensorInfo> input_info() const override {
        return {{"inputs_embeds", {-1, hidden_size_}, DType::kFloat32},
                {"position_ids", {-1}, DType::kInt32},
                {"full_attention_mask", {1, -1, -1}, DType::kFloat32},
                {"sliding_attention_mask", {1, -1, -1}, DType::kFloat32}};
    }
    std::vector<int64_t> input_profile_shape(const std::string& name, int32_t,
                                             ProfileShapeSelector selector) const override {
        const std::int64_t s = selector == ProfileShapeSelector::kMin ? profile_min_ : profile_max_;
        if (name == "inputs_embeds")
            return {s, hidden_size_};
        if (name == "position_ids")
            return {s};
        if (name == "full_attention_mask" || name == "sliding_attention_mask")
            return {1, s, s};
        return {};
    }
    std::vector<TensorInfo> output_info() const override {
        return {{"logits", {2}, DType::kFloat32}};
    }
    TensorMap forward(const TensorMap& inputs) override {
        const auto& embeds = inputs.at("inputs_embeds");
        const auto seq = static_cast<std::size_t>(embeds.shape[0]);
        const auto width = static_cast<std::size_t>(embeds.shape[1]);
        const auto* ptr = static_cast<const float*>(embeds.data);
        seen_seq_lens.push_back(static_cast<std::int32_t>(seq));
        // Store the first token's feature 0 (identifies policy) and image slot 1's feature 0.
        seen_first_embed.push_back(ptr[0]);
        seen_image_embed.push_back(ptr[width]);
        // Emit deterministic logits controlled by first text embedding value.
        out_ = {ptr[0], 0.0F};
        if (nonfinite_)
            out_[0] = std::numeric_limits<float>::infinity();
        return {{"logits", {out_.data(), {2}, DType::kFloat32}}};
    }

    std::vector<std::int32_t> seen_seq_lens;
    std::vector<float> seen_first_embed;
    std::vector<float> seen_image_embed;

  private:
    std::int32_t hidden_size_;
    bool nonfinite_;
    std::int32_t profile_min_;
    std::int32_t profile_max_;
    std::vector<float> out_;
};

void test_preprocess() {
    PreprocessConfig cfg;
    cfg.image_height = 4;
    cfg.image_width = 4;
    cfg.resample = 2;
    cfg.rescale_factor = 1.0F / 255.0F;
    cfg.image_mean = {0.5F, 0.5F, 0.5F};
    cfg.image_std = {0.5F, 0.5F, 0.5F};

    // Constant image preserves constant value across resize (both UInt8 and Float32).
    std::vector<std::uint8_t> u8(6 * 8 * 3, 255);
    internal::ImageView u8_view{u8.data(), u8.size(), 6, 8, 3, internal::ImageFormat::UInt8};
    auto out_u8 = preprocess_image(u8_view, cfg);
    require(out_u8.size() == 3U * 4U * 4U, "u8 output size");
    for (float v : out_u8)
        require(std::fabs(v - 1.0F) < 1e-6F, "u8 constant 255 maps to +1.0");

    std::vector<float> f32(2 * 3 * 3, 0.0F);
    internal::ImageView f32_view{f32.data(), f32.size() * sizeof(float),    2, 3,
                                 3,          internal::ImageFormat::Float32};
    auto out_f32 = preprocess_image(f32_view, cfg);
    for (float v : out_f32)
        require(std::fabs(v - (-1.0F)) < 1e-6F, "f32 constant 0 maps to -1.0");

    // Non-constant 7x5 RGB gradient + checkerboard downscale (7x5 -> 3x4) and upscale (3x4 -> 7x5)
    // verified bit-exact against PyTorch antialiased uint8 bilinear resize
    // (Gemma3ImageProcessorFast).
    std::vector<std::uint8_t> pattern(7 * 5 * 3);
    for (int y = 0; y < 7; ++y) {
        for (int x = 0; x < 5; ++x) {
            const auto i = static_cast<std::size_t>((y * 5 + x) * 3);
            pattern[i + 0] = static_cast<std::uint8_t>((y * 37 + x * 53) % 256);
            pattern[i + 1] = ((y + x) % 2 == 0) ? 255U : 17U;
            pattern[i + 2] = static_cast<std::uint8_t>((255 - y * 31 + x * 41) % 256);
        }
    }
    const std::vector<std::uint8_t> expected_down = {
        45,  145, 188, 107, 133, 62, 169, 133, 78,  190, 145, 126, 124, 133, 168, 180, 137, 180,
        137, 137, 131, 84,  133, 79, 180, 145, 106, 128, 133, 154, 94,  133, 202, 133, 145, 126};
    const auto down = resize_bilinear_aa(pattern, 7, 5, 3, 4);
    require(down == expected_down, "non-constant bilinear downscale must match reference exactly");

    const std::vector<std::uint8_t> expected_up = {
        45,  145, 188, 88,  137, 100, 138, 133, 70,  175, 137, 92,  190, 145, 126, 56,  143, 185,
        99,  137, 111, 141, 134, 82,  167, 137, 95,  175, 143, 119, 90,  138, 177, 131, 136, 143,
        150, 135, 119, 144, 136, 105, 129, 138, 99,  124, 133, 168, 163, 136, 176, 159, 137, 156,
        121, 136, 115, 84,  133, 79,  148, 138, 141, 155, 136, 161, 138, 135, 165, 115, 136, 142,
        105, 138, 99,  172, 143, 115, 147, 137, 145, 118, 134, 175, 108, 137, 170, 126, 143, 119,
        180, 145, 106, 144, 137, 140, 111, 133, 178, 106, 137, 179, 133, 145, 126};
    const auto up = resize_bilinear_aa(down, 3, 4, 7, 5);
    require(up == expected_up, "non-constant bilinear upscale must match reference exactly");

    // NaN / out-of-range Float32 rejected.
    f32[0] = std::numeric_limits<float>::quiet_NaN();
    require_throws([&] { (void)preprocess_image(f32_view, cfg); }, "NaN pixel rejected");
    f32[0] = 1.5F;
    require_throws([&] { (void)preprocess_image(f32_view, cfg); }, ">1 pixel rejected");

    // Declared huge dimensions with mismatched byte_size must reject before allocating, and
    // pixel counts exceeding the 64 MP budget must reject with budget error before allocating.
    std::uint8_t dummy_pixel = 0;
    auto require_throws_msg = [](auto&& fn, const char* needle, const char* msg) {
        try {
            fn();
        } catch (const std::invalid_argument& err) {
            if (std::string(err.what()).find(needle) != std::string::npos)
                return;
            std::cerr << "UNEXPECTED ERROR for " << msg << ": " << err.what() << "\n";
            std::exit(1);
        }
        std::cerr << "EXPECTED THROW: " << msg << "\n";
        std::exit(1);
    };
    g_forbid_large_alloc.store(true, std::memory_order_relaxed);
    internal::ImageView huge_zero{&dummy_pixel, 0, 8000, 8000, 3, internal::ImageFormat::UInt8};
    require_throws_msg([&] { (void)image_view_to_rgb8(huge_zero); }, "byte_size",
                       "8000x8000 byte_size=0 rejected before allocation");
    internal::ImageView over_budget{
        &dummy_pixel, 32768ULL * 32768ULL * 3U, 32768, 32768, 3, internal::ImageFormat::UInt8};
    require_throws_msg([&] { (void)image_view_to_rgb8(over_budget); }, "budget",
                       "32768x32768 pixel count exceeds budget before allocation");
    g_forbid_large_alloc.store(false, std::memory_order_relaxed);
    // Streamed 2D resize uses O(out_width) scratch even when full H*out_W is 805 MiB
    // (16384x1 -> 1x16384 has a 16384-row vertical window yet stays under 1 MB per allocation).
    std::vector<std::uint8_t> tall_strip(16384U * 3U, 99U);
    g_forbid_large_alloc.store(true, std::memory_order_relaxed);
    const auto streamed = resize_bilinear_aa(tall_strip, 16384, 1, 1, 16384);
    g_forbid_large_alloc.store(false, std::memory_order_relaxed);
    require(streamed.size() == 16384U * 3U && streamed.front() == 99U && streamed.back() == 99U,
            "streamed 2D resize handles 16384x1 -> 1x16384 in O(out_width) memory");
    // Identity resize returns exact copy without corruption.
    require(resize_bilinear_aa(pattern, 7, 5, 7, 5) == pattern, "identity resize preserves pixels");

    // Non-positive std rejected.
    PreprocessConfig bad_cfg = cfg;
    bad_cfg.image_std[0] = 0.0F;
    require_throws([&] { (void)preprocess_image(u8_view, bad_cfg); }, "zero std rejected");
}

void test_attention_masks() {
    // Check every (q, k) cell across windows w-1, w, w+1 with image block [1, 3).
    constexpr int kSeq = 6;
    constexpr int kImgStart = 1;
    constexpr int kImgCount = 2;
    for (int window : {1, 2, 3}) {
        auto masks = build_attention_masks(kSeq, kImgStart, kImgCount, window);
        auto at = [&](const std::vector<float>& m, int q, int k) { return m[q * kSeq + k]; };
        for (int q = 0; q < kSeq; ++q) {
            const bool q_img = (q >= kImgStart && q < kImgStart + kImgCount);
            for (int k = 0; k < kSeq; ++k) {
                const bool same_img = q_img && (k >= kImgStart && k < kImgStart + kImgCount);
                const bool want_full = (k <= q) || same_img;
                const bool want_slide = (k <= q && (q - k) < window) || same_img;
                require((at(masks.full, q, k) == 0.0F) == want_full, "full mask mismatch");
                require((at(masks.sliding, q, k) == 0.0F) == want_slide, "sliding mask mismatch");
            }
        }
        if (window == 2) {
            // Explicit boundary check: distance == window (q=4, k=2) blocked; distance == window-1
            // (q=4, k=3) open.
            require(at(masks.sliding, 4, 2) < -1e8F, "sliding mask blocks exact window boundary");
            require(at(masks.sliding, 4, 3) == 0.0F, "sliding mask allows window - 1");
        }
    }
}

void test_stable_probability() {
    require(std::fabs(stable_yes_probability(0.0F, 0.0F) - 0.5F) < 1e-6F, "equal logits -> 0.5");
    require(stable_yes_probability(1000.0F, -1000.0F) == 1.0F, "large positive diff -> 1.0");
    require(stable_yes_probability(-1000.0F, 1000.0F) == 0.0F, "large negative diff -> 0.0");
    require(std::isfinite(stable_yes_probability(1e30F, -1e30F)), "huge finite diff stays finite");
    require_throws(
        [] { (void)stable_yes_probability(std::numeric_limits<float>::quiet_NaN(), 0.0F); },
        "NaN logit rejected");
    require_throws(
        [] { (void)stable_yes_probability(0.0F, std::numeric_limits<float>::infinity()); },
        "Inf logit rejected");
}

void test_pipeline_execution_and_config() {
    RuntimeConfig cfg;
    cfg.preprocess.image_height = 4;
    cfg.preprocess.image_width = 4;
    cfg.vocabulary_id = "shieldgemma2:policies";
    cfg.hidden_size = 4;
    cfg.mm_tokens_per_image = 2;
    cfg.sliding_window = 4;
    cfg.min_seq_len = 4;
    cfg.max_seq_len = 5;
    cfg.policies = {
        {"dangerous", 4, 1, 2, 0, 2},
        {"sexual", 5, 1, 2, 2, 3},
    };
    // 5 total text rows x 4 hidden: policy 0 rows have value 2.0, policy 1 rows have value -2.0.
    std::vector<float> embs(5 * 4, 0.0F);
    for (std::size_t i = 0; i < 2 * 4; ++i)
        embs[i] = 2.0F;
    for (std::size_t i = 2 * 4; i < 5 * 4; ++i)
        embs[i] = -2.0F;

    auto vision = std::make_unique<MockVisionEngine>(4, 4, 2, 4);
    auto decoder = std::make_unique<MockDecoderEngine>(4);
    auto* vision_ptr = vision.get();
    auto* decoder_ptr = decoder.get();

    Pipeline pipeline(std::move(vision), std::move(decoder), cfg, embs, "image_to_class_scores");
    const auto bindings = pipeline.task_bindings();
    require(bindings.size() == 1 && bindings[0].key.id == "image_to_class_scores", "task binding");

    std::vector<std::uint8_t> img(4 * 4 * 3, 128);
    internal::ImageToClassScoresRequest req{
        {img.data(), img.size(), 4, 4, 3, internal::ImageFormat::UInt8}};

    // Default config runs all policies, calling vision ONCE and decoder TWICE.
    const auto all_res = pipeline.run(req, {});
    require(vision_ptr->calls == 1, "vision executed once for all policies");
    require(decoder_ptr->seen_seq_lens == std::vector<std::int32_t>({4, 5}), "decoder seq_lens");
    require(decoder_ptr->seen_first_embed == std::vector<float>({2.0F, -2.0F}), "text embeddings");
    require(decoder_ptr->seen_image_embed == std::vector<float>({0.25F, 0.25F}), "image scatter");
    require(all_res.kind == internal::ScoreKind::Probability, "score kind probability");
    require(all_res.labels == std::vector<std::string>({"dangerous", "sexual"}), "policy labels");
    require(all_res.scores.size() == 2 && all_res.scores[0] > 0.85F && all_res.scores[1] < 0.15F,
            "expected probabilities");

    // Subset/reordered policy config.
    const std::string_view only_sexual[] = {"sexual"};
    const internal::ConfigEntry entries[] = {
        {"policies", internal::ConfigValue{Span<const std::string_view>{only_sexual, 1}}}};
    const auto sub_res = pipeline.run(req, {entries, 1});
    require(sub_res.labels == std::vector<std::string>({"sexual"}), "filtered label");
    require(sub_res.scores.size() == 1 && std::fabs(sub_res.scores[0] - all_res.scores[1]) < 1e-6F,
            "filtered score matches");

    // Unknown and duplicate policies rejected.
    const std::string_view bad_name[] = {"unknown_policy"};
    const internal::ConfigEntry bad_entries[] = {
        {"policies", internal::ConfigValue{Span<const std::string_view>{bad_name, 1}}}};
    require_throws([&] { (void)pipeline.run(req, {bad_entries, 1}); }, "unknown policy rejected");

    const std::string_view dup_names[] = {"sexual", "sexual"};
    const internal::ConfigEntry dup_entries[] = {
        {"policies", internal::ConfigValue{Span<const std::string_view>{dup_names, 2}}}};
    require_throws([&] { (void)pipeline.run(req, {dup_entries, 1}); }, "duplicate policy rejected");

    // Nonfinite vision/decoder output rejected.
    Pipeline bad_vision(std::make_unique<MockVisionEngine>(4, 4, 2, 4, true),
                        std::make_unique<MockDecoderEngine>(4), cfg, embs, "image_to_class_scores");
    require_throws([&] { (void)bad_vision.run(req, {}); }, "nonfinite vision output rejected");

    Pipeline bad_decoder(std::make_unique<MockVisionEngine>(4, 4, 2, 4),
                         std::make_unique<MockDecoderEngine>(4, true), cfg, embs,
                         "image_to_class_scores");
    require_throws([&] { (void)bad_decoder.run(req, {}); }, "nonfinite decoder output rejected");

    // Decoder optimization profile max below runtime.json max_seq_len rejected at load.
    require_throws(
        [&] {
            Pipeline too_small(std::make_unique<MockVisionEngine>(4, 4, 2, 4),
                               std::make_unique<MockDecoderEngine>(4, false, 1, 4), cfg, embs,
                               "image_to_class_scores");
        },
        "decoder profile max < max_seq_len rejected");

    // Duplicate JSON keys in runtime.json must be rejected.
    const std::string dup_json =
        R"({"vocabulary_id":"shieldgemma2:policies","hidden_size":4,"hidden_size":8,)"
        R"("mm_tokens_per_image":2,"sliding_window":4,"min_seq_len":4,"max_seq_len":5,)"
        R"("preprocess":{"image_height":4,"image_width":4,"resample":2,"rescale_factor":0.0039215686,)"
        R"("image_mean":[0.5,0.5,0.5],"image_std":[0.5,0.5,0.5]},)"
        R"("policies":[{"name":"dangerous","seq_len":4,"image_start":1,"image_count":2,)"
        R"("embedding_offset":0,"text_token_count":2}]})";
    const std::vector<char> dup_bytes(dup_json.begin(), dup_json.end());
    require_throws([&] { (void)parse_runtime_config(dup_bytes); },
                   "duplicate JSON key in runtime.json rejected");
}

} // namespace

int main() {
    try {
        test_preprocess();
        test_attention_masks();
        test_stable_probability();
        test_pipeline_execution_and_config();
        std::cout << "shieldgemma2 runtime tests passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        return 1;
    }
}
