/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/eomt/runtime/pipeline.h"

#include <cfenv>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

constexpr int kSize = 8;
constexpr int kClasses = 3;

std::vector<float> halves() {
    std::vector<float> scores(kClasses * kSize * kSize, 0.0F);
    for (int y = 0; y < kSize; ++y) {
        for (int x = 0; x < kSize; ++x) {
            scores[(1 * kSize + y) * kSize + x] = x < kSize / 2 ? 2.0F : 0.5F;
            scores[(2 * kSize + y) * kSize + x] = x < kSize / 2 ? 0.5F : 2.0F;
        }
    }
    return scores;
}

class RecordingModule final : public trtmc::ITrtModule {
  public:
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) override {
        ++calls;
        const auto& image = inputs.at("pixel_values");
        shape = image.shape;
        const auto* data = static_cast<const float*>(image.data);
        pixels.assign(data, data + image.numel());
        return {{"semantic_scores", {scores.data(), output_shape, output_dtype}}};
    }
    trtmc::DeviceTensorMap forward_device(const trtmc::DeviceTensorMap&) override { return {}; }
    void forward_device_async(const trtmc::DeviceTensorMap&) override {}
    void forward_async(const trtmc::TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<trtmc::TensorInfo> input_info() const override { return {}; }
    std::vector<trtmc::TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string& name) const override { return name == "pixel_values"; }
    bool has_output(const std::string& name) const override { return name == "semantic_scores"; }
    trtmc::DType tensor_dtype(const std::string&) const override { return trtmc::DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string& name) const override {
        return name == "pixel_values" ? std::vector<int64_t>{1, 3, kSize, kSize} : engine_scores;
    }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             trtmc::ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 4; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

    int calls{0};
    std::vector<float> scores = halves();
    std::vector<int64_t> engine_scores{1, kClasses, kSize, kSize};
    std::vector<int64_t> output_shape{1, kClasses, kSize, kSize};
    trtmc::DType output_dtype{trtmc::DType::kFloat32};
    std::vector<float> pixels;
    std::vector<int64_t> shape;
};

void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

template <class Error, class Function>
void rejects(Function function, const char* message) {
    try {
        function();
    } catch (const Error&) {
        return;
    }
    throw std::runtime_error(message);
}

trtmc::eomt::PreprocessConfig preprocessing() {
    trtmc::eomt::PreprocessConfig config;
    config.height = kSize;
    config.width = kSize;
    config.shortest_edge = kSize;
    config.longest_edge = kSize;
    config.rescale_factor = 1.0 / 255.0;
    config.mean = {0.5F, 0.25F, 0.0F};
    config.std = {0.5F, 0.25F, 1.0F};
    return config;
}

trtmc::eomt::SemanticHead head() {
    return {kSize, kSize, {"first", "second", "third"}};
}

trtmc::internal::ImageToSemanticSegmentationRequest
request(const std::vector<float>& pixels, std::uint32_t height, std::uint32_t width) {
    return {{pixels.data(), pixels.size() * sizeof(float), height, width, 3,
             trtmc::internal::ImageFormat::Float32}};
}

void test_binding_and_owned_result() {
    trtmc::internal::SemanticSegmentationResult result;
    {
        auto module = std::make_unique<RecordingModule>();
        auto* recording = module.get();
        trtmc::eomt::EomtSemanticSegmentation model(std::move(module), preprocessing(), head());
        const auto bindings = model.task_bindings();
        require(bindings.size() == 1 && bindings[0].key.id == "image_to_semantic_segmentation" &&
                    bindings[0].key.major == 1 && bindings[0].key.minor == 0,
                "family must publish exactly its implemented semantic task");
        require(bindings[0].fields.empty(), "family has no runtime config options");
        require(bindings[0].implementation ==
                    static_cast<trtmc::internal::IImageToSemanticSegmentation*>(&model),
                "bind must preserve interface subobject address");
        require(std::string(model.task()) == "image_to_semantic_segmentation",
                "bundle primary task must match binding");

        const std::vector<float> pixels(kSize * kSize * 3, 0.75F);
        result =
            static_cast<trtmc::internal::IImageToSemanticSegmentation*>(bindings[0].implementation)
                ->run(request(pixels, kSize, kSize), {});
        require(recording->shape == std::vector<int64_t>({1, 3, kSize, kSize}),
                "preprocessing must feed the engine one NCHW image");
        const float factor = static_cast<float>(1.0 / (1.0 / 255.0));
        const float expected[3] = {
            (191.0F - 0.5F * factor) / (0.5F * factor),
            (191.0F - 0.25F * factor) / (0.25F * factor),
            (191.0F - 0.0F * factor) / (1.0F * factor),
        };
        for (int channel = 0; channel < 3; ++channel)
            for (int index = 0; index < kSize * kSize; ++index)
                require(recording->pixels[channel * kSize * kSize + index] == expected[channel],
                        "preprocessing must apply fused rescale and normalization per channel");
        recording->scores.assign(recording->scores.size(), 0.0F);
        model.run(request(pixels, kSize, kSize), {});
    }
    require(result.height == kSize && result.width == kSize, "labels keep original image size");
    for (int y = 0; y < kSize; ++y)
        for (int x = 0; x < kSize; ++x)
            require(result.labels[y * kSize + x] == (x < kSize / 2 ? 1 : 2),
                    "labels must own argmax across later calls and model destruction");
    require(result.class_ids == std::vector<std::int32_t>({0, 1, 2}) &&
                result.class_names == std::vector<std::string>({"first", "second", "third"}),
            "every class ID is named in order");
    require(result.vocabulary_id.empty() && !result.ignore_label && !result.background_label,
            "no invented vocabulary, ignore or background label");
    require(result.class_scores.empty() && result.score_height == 0 && result.score_width == 0,
            "the family does not publish unnormalized score maps");
}

void test_pad_and_unpad_for_nonsquare_image() {
    auto module = std::make_unique<RecordingModule>();
    auto* recording = module.get();
    // Put huge class-0 scores in padded rows y >= 4, and class 1 / 2 in valid rows y < 4.
    recording->scores.assign(recording->scores.size(), 0.0F);
    for (int y = 0; y < kSize; ++y) {
        for (int x = 0; x < kSize; ++x) {
            if (y < 4) {
                recording->scores[(1 * kSize + y) * kSize + x] = x < 4 ? 2.0F : 0.5F;
                recording->scores[(2 * kSize + y) * kSize + x] = x < 4 ? 0.5F : 2.0F;
            } else {
                recording->scores[(0 * kSize + y) * kSize + x] = 100.0F;
            }
        }
    }
    trtmc::eomt::EomtSemanticSegmentation model(std::move(module), preprocessing(), head());
    // 4x8 image resizes to 4x8 and zero-pads rows 4..7 before normalization.
    const std::vector<std::uint8_t> bytes(4 * 8 * 3, 200);
    trtmc::internal::ImageToSemanticSegmentationRequest req{
        {bytes.data(), bytes.size(), 4, 8, 3, trtmc::internal::ImageFormat::UInt8}};
    const auto result = model.run(req, {});
    require(result.height == 4 && result.width == 8 && result.labels.size() == 32,
            "labels must come back at the original non-square resolution");
    const float factor = static_cast<float>(1.0 / (1.0 / 255.0));
    const float expected_pad = (0.0F - 0.5F * factor) / (0.5F * factor);
    for (int y = 4; y < 8; ++y)
        for (int x = 0; x < 8; ++x)
            require(recording->pixels[y * 8 + x] == expected_pad,
                    "padded rows must be zero-padded before normalization");
    for (int y = 0; y < 4; ++y)
        for (int x = 0; x < 8; ++x)
            require(result.labels[y * 8 + x] == (x < 4 ? 1 : 2),
                    "unpadding must exclude the padded rows before resizing and argmax");
}

void test_rounding_independent_of_host_fp_mode() {
    // 3 x 10 with shortest=longest=5 gives raw_size = 1.5 -> round-half-to-even = 2.
    // 5 x 10 with shortest=longest=5 gives raw_size = 2.5 -> round-half-to-even = 2.
    // Non-exact divisions: {3, 7} with 640 gives (274, 640) and {3, 11} gives (175, 639) under
    // IEEE-754 FE_TONEAREST, and must not drift under FE_DOWNWARD / FE_UPWARD / FE_TOWARDZERO.
    const int saved = std::fegetround();
    for (int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        std::fesetround(mode);
        const auto s1 = trtmc::eomt::processed_size({3, 10}, 5, 5);
        const auto s2 = trtmc::eomt::processed_size({5, 10}, 5, 5);
        const auto s3 = trtmc::eomt::processed_size({3, 7}, 640, 640);
        const auto s4 = trtmc::eomt::processed_size({3, 11}, 640, 640);
        require(std::fegetround() == mode, "processed_size must preserve caller rounding mode");
        require(s1.height == 2 && s1.width == 5, "1.5 must round half-to-even to 2");
        require(s2.height == 2 && s2.width == 5, "2.5 must round half-to-even to 2");
        require(s3.height == 274 && s3.width == 640, "{3, 7} -> 640 must stay (274, 640)");
        require(s4.height == 175 && s4.width == 639, "{3, 11} -> 640 must stay (175, 639)");
    }
    std::fesetround(saved);
}

void test_invalid_inputs_and_outputs() {
    auto module = std::make_unique<RecordingModule>();
    auto* recording = module.get();
    trtmc::eomt::EomtSemanticSegmentation model(std::move(module), preprocessing(), head());
    std::vector<float> pixels(kSize * kSize * 3, 0.25F);
    const auto input = request(pixels, kSize, kSize);
    const trtmc::internal::ConfigEntry unsupported{"threshold", 0.5};
    rejects<trtmc::internal::ConfigError>([&] { model.run(input, {&unsupported, 1}); },
                                          "unsupported config must fail");
    auto invalid = input;
    invalid.image.byte_size -= sizeof(float);
    rejects<std::invalid_argument>([&] { model.run(invalid, {}); }, "reject truncated image");
    invalid = input;
    invalid.image.channels = 4;
    rejects<std::invalid_argument>([&] { model.run(invalid, {}); }, "reject non-RGB image");
    invalid = input;
    invalid.image.width = 0;
    rejects<std::invalid_argument>([&] { model.run(invalid, {}); }, "reject empty image");
    invalid = input;
    invalid.image.height = 16385;
    invalid.image.width = 1;
    invalid.image.byte_size =
        static_cast<std::uint64_t>(invalid.image.height) * invalid.image.width * 3 * sizeof(float);
    rejects<std::invalid_argument>([&] { model.run(invalid, {}); },
                                   "reject dimension exceeding 16384");
    invalid = input;
    invalid.image.height = 8193;
    invalid.image.width = 8193;
    invalid.image.byte_size =
        static_cast<std::uint64_t>(invalid.image.height) * invalid.image.width * 3 * sizeof(float);
    rejects<std::invalid_argument>([&] { model.run(invalid, {}); },
                                   "reject pixel count exceeding 64M");
    pixels[5] = 1.5F;
    rejects<std::invalid_argument>([&] { model.run(input, {}); }, "reject values above one");
    pixels[5] = std::nanf("");
    rejects<std::invalid_argument>([&] { model.run(input, {}); }, "reject NaN pixels");
    pixels[5] = 0.25F;
    // Extreme aspect ratio whose shortest side rounds to 0 on an 8x8 canvas.
    const std::vector<std::uint8_t> extreme(1 * 100 * 3, 128);
    trtmc::internal::ImageToSemanticSegmentationRequest extreme_req{
        {extreme.data(), extreme.size(), 1, 100, 3, trtmc::internal::ImageFormat::UInt8}};
    rejects<std::invalid_argument>([&] { model.run(extreme_req, {}); },
                                   "reject extreme aspect ratio");
    require(recording->calls == 0, "invalid input must fail before engine execution");

    recording->output_shape = {1, kClasses, kSize, kSize - 1};
    rejects<std::runtime_error>([&] { model.run(input, {}); }, "reject incomplete scores");
    recording->output_shape = {1, kClasses, kSize, kSize};
    recording->output_dtype = trtmc::DType::kFloat16;
    rejects<std::runtime_error>([&] { model.run(input, {}); }, "reject wrong output dtype");
    recording->output_dtype = trtmc::DType::kFloat32;
    // Non-finite score inside the padded region (y = 7) must still be rejected.
    const std::vector<float> half_img(4 * 8 * 3, 0.25F);
    recording->scores[7 * kSize + 7] = std::nanf("");
    rejects<std::runtime_error>([&] { model.run(request(half_img, 4, 8), {}); },
                                "reject nonfinite scores even in padded area");
    recording->scores[7 * kSize + 7] = 0.0F;
    require(model.run(request(half_img, 4, 8), {}).labels.size() == 32,
            "the same request with finite scores succeeds");
}

void test_engine_and_normalization_validation() {
    auto module = std::make_unique<RecordingModule>();
    module->engine_scores = {1, kClasses + 1, kSize, kSize};
    rejects<std::runtime_error>(
        [&] {
            trtmc::eomt::EomtSemanticSegmentation model(std::move(module), preprocessing(), head());
        },
        "mismatched class count must be rejected at load");

    auto tiny_std = preprocessing();
    tiny_std.std[2] = 1e-40F;
    auto tiny_rescale = preprocessing();
    tiny_rescale.rescale_factor = 1e-300;
    auto infinite_std = preprocessing();
    infinite_std.std[0] = std::numeric_limits<float>::infinity();
    const std::vector<std::uint8_t> pixel(3, 255);
    for (const auto& config : {tiny_std, tiny_rescale, infinite_std}) {
        rejects<std::runtime_error>(
            [&] {
                trtmc::eomt::EomtSemanticSegmentation model(std::make_unique<RecordingModule>(),
                                                            config, head());
            },
            "non-finite normalization must be rejected at load");
        rejects<std::invalid_argument>([&] { trtmc::eomt::preprocess(pixel.data(), 1, 1, config); },
                                       "preprocess must reject non-finite normalization");
    }
}

std::vector<char> characters(const std::string& text) {
    return {text.begin(), text.end()};
}

void test_runtime_json_is_read_strictly() {
    const std::string valid =
        R"({"input_height": 8, "input_width": 8, "shortest_edge": 8, "longest_edge": 8, )"
        R"("score_height": 8, "score_width": 8, "num_classes": 3, )"
        R"("rescale_factor": 0.00392156862745098, "image_mean": [0.5, 0.25, 0.0], )"
        R"("image_std": [0.5, 0.25, 1.0], "labels": ["first", "second", "third"]})";
    const auto metadata = trtmc::eomt::parse_runtime_json(characters(valid));
    require(metadata.preprocess.height == 8 && metadata.preprocess.width == 8 &&
                metadata.preprocess.shortest_edge == 8 && metadata.preprocess.longest_edge == 8 &&
                metadata.head.score_height == 8 && metadata.head.score_width == 8 &&
                metadata.head.labels.size() == 3,
            "valid runtime.json must parse");
    const std::pair<std::string, std::string> invalid[] = {
        {R"("input_height": 8)", R"("input_height": 8.5)"},
        {R"("input_height": 8)", R"("input_height": 4294967304)"},
        {R"("input_width": 8)", R"("input_width": -8)"},
        {R"("shortest_edge": 8)", R"("shortest_edge": 4)"},
        {R"("score_width": 8)", R"("score_width": 4)"},
        {R"("num_classes": 3)", R"("num_classes": 3.0)"},
        {R"("num_classes": 3)", R"("num_classes": 4)"},
        {R"("input_height": 8)", R"("input_height": 8, "input_height": 16)"},
        {R"("image_std": [0.5, 0.25, 1.0])", R"("image_std": [0.5, 0.25, 1e300])"},
        {R"("image_mean": [0.5, 0.25, 0.0])", R"("image_mean": [0.5, 0.25])"},
        {R"("rescale_factor": 0.00392156862745098)", R"("rescale_factor": "0.0039")"},
        {R"("third"])", R"(3])"},
    };
    for (const auto& change : invalid) {
        auto text = valid;
        const auto pos = text.find(change.first);
        require(pos != std::string::npos, "every invalid runtime.json mutates the valid one");
        text.replace(pos, change.first.size(), change.second);
        rejects<std::runtime_error>([&] { trtmc::eomt::parse_runtime_json(characters(text)); },
                                    change.second.c_str());
    }
}

} // namespace

int main() {
    try {
        test_binding_and_owned_result();
        test_pad_and_unpad_for_nonsquare_image();
        test_rounding_independent_of_host_fp_mode();
        test_invalid_inputs_and_outputs();
        test_engine_and_normalization_validation();
        test_runtime_json_is_read_strictly();
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
