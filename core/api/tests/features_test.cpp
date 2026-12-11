/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/features.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {
static_assert(TRTMC_IMAGE_TOKEN_PATCH == 1 && TRTMC_IMAGE_TOKEN_CLASS == 2 &&
                  TRTMC_IMAGE_TOKEN_REGISTER == 3 && TRTMC_IMAGE_TOKEN_GLOBAL_POOLED == 4,
              "image token roles retain their public ABI values");
static_assert(sizeof(trtmc::ImageFeatureToken::role) == sizeof(uint32_t),
              "image token role remains a fixed-width C ABI field");

int failures = 0;
void check(bool condition, const char* message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}
void bundle(const std::filesystem::path& path, const std::string& mode) {
    const unsigned char magic[] = {'B', 'U', 'N', 'D', 'L', 'E', 1, 0};
    const std::string header =
        "{\"format\":1,\"family\":\"features_fixture\",\"task\":\"" + mode +
        "\",\"backend\":\"fake\",\"sections\":{\"engine.plan\":{\"offset\":0,\"length\":4}}}";
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out.write(reinterpret_cast<const char*>(magic), sizeof(magic));
    for (unsigned shift = 0; shift < 64; shift += 8)
        out.put(static_cast<char>((static_cast<uint64_t>(header.size()) >> shift) & 255U));
    out.write(header.data(), header.size());
    out.write("PLAN", 4);
}
template <class Function>
void rejects(Function function, trtmc_status expected, const char* message) {
    bool rejected = false;
    try {
        function();
    } catch (const trtmc::Error& error) {
        rejected = error.code() == expected;
    }
    check(rejected, message);
}

void video_relevance(const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    using namespace trtmc;
    const auto path = root / "features_video_relevance.bundle";
    bundle(path, "relevance_video");
    const float first[]{0.25F, 0, 0}, second[]{0.75F, 0, 0};
    TextVideoToRelevanceRequest input{
        {{ImageInput({first, 3}, 1, 1), ImageInput({second, 3}, 1, 1)}, {2.0, 2.5}},
        {"zzz", "", "a", "zzz"}};
    auto retained = Model::load(path.string(), options).task<TextVideoToRelevance>().run(input);
    const auto model = Model::load(path.string(), options);
    check(model.supports<TextVideoToRelevance>() && !model.supports<VideoToTokenFeatures>(),
          "video scoring is independently advertised");
    const auto task = model.task<TextVideoToRelevance>();
    auto invalid = input;
    invalid.video.timestamps_seconds = {2.5, 2.0};
    rejects([&] { (void)task.run(invalid); }, TRTMC_INVALID_ARGUMENT,
            "video scoring rejects nonmonotonic timestamps");
    invalid = input;
    invalid.video.frames.clear();
    rejects([&] { (void)task.run(invalid); }, TRTMC_INVALID_ARGUMENT,
            "video scoring rejects empty clips");
    invalid = input;
    invalid.candidates.clear();
    rejects([&] { (void)task.run(invalid); }, TRTMC_INVALID_ARGUMENT,
            "video scoring rejects empty candidate lists");
    for (const auto* mode : {"relevance_video_short", "relevance_video_nan"}) {
        const auto bad = root / (std::string(mode) + ".bundle");
        bundle(bad, mode);
        const auto bad_task = Model::load(bad.string(), options).task<TextVideoToRelevance>();
        rejects([&] { (void)bad_task.run(input); }, TRTMC_INTERNAL_ERROR,
                "video scoring rejects malformed family results");
        std::filesystem::remove(bad);
    }
    input = {};
    const auto scores = retained.scores();
    const std::vector<float> expected{3.75F, 0.75F, 1.75F, 3.75F};
    check(scores.size() == expected.size() &&
              std::equal(scores.begin(), scores.end(), expected.begin()),
          "owned scores preserve candidate order and duplicates after model and input release");
    std::filesystem::remove(path);
}

void video_features(const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    using namespace trtmc;
    const auto path = root / "features_video_tokens.bundle";
    bundle(path, "video_tokens");
    const float first[]{0.25F, 0, 0}, second[]{0.75F, 0, 0};
    VideoToTokenFeaturesRequest input;
    input.video.frames = {ImageInput({first, 3}, 1, 1), ImageInput({second, 3}, 1, 1)};
    input.video.timestamps_seconds = {2.0, 2.5};
    auto retained = Model::load(path.string(), options).task<VideoToTokenFeatures>().run(input);
    check(
        retained.features().rows == 3 && retained.features().columns == 2 &&
            retained.features().values[2] == 0.25F && retained.features().values[4] == 0.75F &&
            retained.features().values[3] == 2 && retained.features().values[5] == 2.5F &&
            retained.tokens().size() == 3 && retained.tokens()[0].role == TRTMC_VIDEO_TOKEN_CLASS &&
            retained.tokens()[1].frame_begin == 0 && retained.tokens()[1].frame_end == 1 &&
            retained.tokens()[2].frame_begin == 1 && retained.tokens()[2].frame_end == 2 &&
            retained.grid_frames() == 2 && retained.source_frame_count() == 2,
        "video feature values, frame order, times and patch spans reach the correct owned result");
    const auto model = Model::load(path.string(), options);
    const auto task = model.task<VideoToTokenFeatures>();
    check(model.tasks().size() == 1 && !model.supports<ImageToTokenFeatures>(),
          "video features are advertised independently from image features");
    rejects([&] { (void)task.run(input, {{"fps", 30.0}}); }, TRTMC_INVALID_CONFIG,
            "shared video feature runtime does not infer an undeclared frame-rate control");
    auto invalid = input;
    invalid.video.timestamps_seconds = {0.0};
    rejects([&] { (void)task.run(invalid); }, TRTMC_INVALID_ARGUMENT,
            "video feature timeline length mismatch rejected");
    invalid.video.timestamps_seconds = {1.0, 0.0};
    rejects([&] { (void)task.run(invalid); }, TRTMC_INVALID_ARGUMENT,
            "video feature nonmonotonic time rejected");
    for (const auto* mode : {"video_bad_span", "video_bad_grid", "video_bad_count"}) {
        const auto bad = root / (std::string(mode) + ".bundle");
        bundle(bad, mode);
        const auto bad_model = Model::load(bad.string(), options);
        const auto bad_task = bad_model.task<VideoToTokenFeatures>();
        rejects([&] { (void)bad_task.run(input); }, TRTMC_INTERNAL_ERROR,
                "invalid family video feature geometry rejected");
        std::filesystem::remove(bad);
    }
    input.video.frames.clear();
    input.video.timestamps_seconds.clear();
    auto moved = std::move(retained);
    check(moved.tokens()[2].grid_frame == 1 && moved.features().values[4] == 0.75F &&
              retained.tokens().empty(),
          "video token metadata and features retain ownership after model/input release and result "
          "move");
    std::filesystem::remove(path);
}

void spectral_features(const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    using namespace trtmc;
    const auto path = root / "spectral_frames.bundle";
    bundle(path, "spectral_frames");
    const float values[]{-2, 1, 3, 7, -5, 9, 2, 0, 6};
    const SpectrogramToFrameFeaturesRequest input{{{values, 9}, 3, 3}};
    const auto model = Model::load(path.string(), options);
    const auto task = model.task<SpectrogramToFrameFeatures>();
    auto retained =
        Model::load(path.string(), options).task<SpectrogramToFrameFeatures>().run(input);
    const std::vector<float> expected_values{-2, 3, 2, 6};
    const std::vector<uint64_t> expected_indices{0, 2};
    const auto actual_values = retained.features().values;
    const auto actual_indices = retained.input_frame_indices();
    check(retained.features().rows == 2 && retained.features().columns == 2 &&
              actual_values.size() == expected_values.size() &&
              std::equal(actual_values.begin(), actual_values.end(), expected_values.begin()) &&
              actual_indices.size() == expected_indices.size() &&
              std::equal(actual_indices.begin(), actual_indices.end(), expected_indices.begin()) &&
              retained.source_frame_count() == 3,
          "spectral input values and temporal row mapping remain family-owned");
    check(model.tasks().size() == 1 && !model.supports<TextToTokenFeatures>() &&
              task.config_fields().empty(),
          "spectral feature Task is independently discoverable");
    rejects([&] { task.run(input, {{"normalize", true}}); }, TRTMC_INVALID_CONFIG,
            "undeclared spectral options rejected");
    rejects([&] { task.run({{{values, 9}, 4, 3}}); }, TRTMC_INVALID_ARGUMENT,
            "spectral shape mismatch rejected");
    rejects([&] { task.run({{{nullptr, 9}, 3, 3}}); }, TRTMC_INVALID_ARGUMENT,
            "spectral null storage rejected");
    rejects([&] { task.run({{{values, 9}, UINT64_MAX, 3}}); }, TRTMC_INVALID_ARGUMENT,
            "spectral shape overflow rejected");
    rejects([&] { task.run({{{}, 0, 3}}); }, TRTMC_INVALID_ARGUMENT,
            "empty spectral input rejected");
    for (const char* mode : {"spectral_bad_source", "spectral_bad_index", "spectral_bad_count",
                             "spectral_bad_shape"}) {
        const auto bad = root / (std::string(mode) + ".bundle");
        bundle(bad, mode);
        rejects(
            [&] {
                Model::load(bad.string(), options).task<SpectrogramToFrameFeatures>().run(input);
            },
            TRTMC_INTERNAL_ERROR, "invalid family spectral row mapping rejected");
        std::filesystem::remove(bad);
    }
    auto moved = std::move(retained);
    check(moved.input_frame_indices()[1] == 2 && moved.features().values[3] == 6 &&
              retained.input_frame_indices().empty(),
          "spectral result retains matrix and row mapping ownership across moves");
    std::filesystem::remove(path);
}

void document_layout_tokens(const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    using namespace trtmc;
    const auto path = root / "layout_tokens.bundle";
    bundle(path, "layout_tokens");
    const auto model = Model::load(path.string(), options);
    const auto task = model.task<DocumentTokensToTokenAndPooledFeatures>();
    const int32_t ids[] = {9, 7}, mask[] = {1, 0}, segments[] = {0, 1};
    float boxes[] = {0, 0, 1, 1, 0.25F, 0, 0.5F, 0.5F};
    const DocumentTokensToTokenAndPooledFeaturesRequest input{
        {ids, 2}, {{boxes, 8}, 2, 4}, {mask, 2}, {segments, 2}};
    const auto result = task.run(input);
    const auto rows = result.token_features();
    const std::vector<float> expected{9, 0, 1, 0, 7, 0.25F, 0, 1};
    check(rows.rows == 2 && rows.columns == 4 &&
              std::vector<float>(rows.values.begin(), rows.values.end()) == expected,
          "input order, normalized coordinates, mask and segment IDs reach the family");
    check(result.pooled_features().size() == 2 && result.pooled_features()[1] == -2,
          "pooled and token vectors are independently sized");
    check(!model.supports<DocumentWordsToTokenFeatures>(),
          "pretokenized layout has a distinct Task ID");
    auto bad = input;
    bad.boxes.rows = 1;
    rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT, "one box row per token");
    bad = input;
    bad.attention_mask = {mask, 1};
    rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT, "mask length matches token IDs");
    bad = input;
    bad.token_type_ids = {segments, 1};
    rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT, "segment length matches token IDs");
    const int32_t nonbinary[] = {1, 2};
    bad = input;
    bad.attention_mask = {nonbinary, 2};
    rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT, "attention mask is binary");
    boxes[2] = -1;
    rejects([&] { task.run(input); }, TRTMC_INVALID_ARGUMENT, "normalized boxes are ordered");
    boxes[2] = 1;
    rejects([&] { task.run(input, {{"unknown", true}}); }, TRTMC_INVALID_CONFIG,
            "unknown document config rejected");
    check(task.run({{ids, 2}, {{boxes, 8}, 2, 4}}).token_features().values[6] == 1,
          "omitted mask and segments");
    for (const auto* mode : {"layout_tokens_wrong_rows", "layout_tokens_wrong_shape",
                             "layout_tokens_empty_pool", "layout_tokens_nonfinite"}) {
        const auto invalid = root / (std::string(mode) + ".bundle");
        bundle(invalid, mode);
        auto provider =
            Model::load(invalid.string(), options).task<DocumentTokensToTokenAndPooledFeatures>();
        rejects([&] { provider.run(input); }, TRTMC_INTERNAL_ERROR,
                "invalid document provider output rejected");
    }
}

void document_features(const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    using namespace trtmc;
    const auto path = root / "document_features.bundle";
    bundle(path, "document_features");
    const float pixels[18]{};
    const DocumentWordsToTokenFeaturesRequest input{
        ImageInput({pixels}, 2, 3), {{"First", {0.25F, 0, 1, 1}}, {"Last", {1, 1, 3, 2}}}};
    const auto model = Model::load(path.string(), options);
    const auto task = model.task<DocumentWordsToTokenFeatures>();
    auto result =
        Model::load(path.string(), options).task<DocumentWordsToTokenFeatures>().run(input);
    const std::vector<DocumentFeatureToken> expected{
        {0, -1, 0}, {17, 0, 1}, {18, 1, 2}, {1, -2, 3}};
    const auto tokens = result.tokens();
    check(tokens.size() == expected.size(), "one document token record per feature row");
    if (tokens.size() != expected.size())
        return;
    {
        for (size_t i = 0; i < expected.size(); ++i)
            check(tokens[i].token_id == expected[i].token_id &&
                      tokens[i].word_index == expected[i].word_index &&
                      tokens[i].token_index == expected[i].token_index,
                  "every feature row retains its token ID, input word and token position");
    }
    check(result.features().rows == 4 && result.features().values[2] == 0.25F &&
              result.features().values[4] == 2 && result.source_word_count() == 2,
          "document words preserve order, original pixel boxes and explicit text-token mapping");
    check(model.tasks().size() == 1 && !model.supports<TextToTokenFeatures>(),
          "document features retain their own Task identity");
    auto bad = input;
    bad.words[0].box.x_min = -1;
    rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT, "document box outside source rejected");
    bad = input;
    bad.words[0].text.clear();
    rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT, "empty document word rejected");
    bad = input;
    bad.words.clear();
    rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT, "empty document words rejected");
    rejects([&] { task.run(input, {{"ocr", true}}); }, TRTMC_INVALID_CONFIG,
            "shared API does not invent OCR options");
    for (const char* mode : {"document_bad_word", "document_bad_source", "document_bad_count"}) {
        const auto file = root / (std::string(mode) + ".bundle");
        bundle(file, mode);
        const auto bad_model = Model::load(file.string(), options);
        const auto bad_task = bad_model.task<DocumentWordsToTokenFeatures>();
        rejects([&] { bad_task.run(input); }, TRTMC_INTERNAL_ERROR,
                "invalid family document mapping rejected");
        std::filesystem::remove(file);
    }
    auto moved = std::move(result);
    check(moved.tokens().size() > 2 && moved.features().values.size() > 2 &&
              moved.tokens()[2].word_index == 1 && moved.features().values[2] == 0.25F &&
              result.tokens().empty(),
          "document result retains feature and token ownership across moves");
    std::filesystem::remove(path);
}

void entity_relations(const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    using namespace trtmc;
    const auto path = root / "entity_relations.bundle";
    bundle(path, "entity_relations");
    const TextEntityPairToRelationScoresRequest input{"Éva met Zoë.", {0, 4}, {9, 13}};
    const auto model = Model::load(path.string(), options);
    const auto task = model.task<TextEntityPairToRelationScores>();
    auto result =
        Model::load(path.string(), options).task<TextEntityPairToRelationScores>().run(input);
    constexpr std::array labels{"unrelated",   "knows",        "subject_begin",
                                "subject_end", "object_begin", "object_end"};
    constexpr std::array scores{-1.0F, 2.0F, 0.0F, 4.0F, 9.0F, 13.0F};
    const auto matches = [&](const auto& output, const std::array<float, 6>& expected) {
        const auto returned_labels = output.labels();
        const auto returned_scores = output.scores();
        return std::equal(labels.begin(), labels.end(), returned_labels.begin(),
                          returned_labels.end()) &&
               std::equal(expected.begin(), expected.end(), returned_scores.begin(),
                          returned_scores.end()) &&
               output.kind() == TRTMC_SCORE_LOGIT;
    };
    check(matches(result, scores),
          "entity relation scores retain named classes, raw logits and UTF-8 byte roles");
    auto swapped = input;
    std::swap(swapped.subject, swapped.object);
    const auto reversed = task.run(swapped);
    check(matches(reversed, {-1.0F, 2.0F, 9.0F, 13.0F, 0.0F, 4.0F}),
          "subject and object roles survive reversed text order");
    check(model.tasks().size() == 1 && !model.supports<TextPairToPretrainingRelationScores>(),
          "entity relations are independent of document pair pretraining scores");
    auto bad = input;
    bad.subject.begin = 1;
    rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT, "entity span splitting UTF-8 rejected");
    bad = input;
    bad.object.end = 100;
    rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT, "out-of-range entity span rejected");
    bad = input;
    bad.object = {3, 7};
    rejects([&] { task.run(bad); }, TRTMC_INVALID_ARGUMENT, "overlapping entity spans rejected");
    rejects([&] { task.run(input, {{"threshold", 0.5}}); }, TRTMC_INVALID_CONFIG,
            "undeclared relation control rejected");
    const auto broken = root / "entity_bad_labels.bundle";
    bundle(broken, "entity_bad_labels");
    rejects(
        [&] {
            Model::load(broken.string(), options).task<TextEntityPairToRelationScores>().run(input);
        },
        TRTMC_INTERNAL_ERROR, "entity relation output requires complete label identity");
    auto moved = std::move(result);
    check(matches(moved, scores), "entity relation result retains owned labels and scores");
    std::filesystem::remove(path);
    std::filesystem::remove(broken);
}

template <class Function>
void rejects_index(Function function, trtmc_status code, size_t index, const char* message) {
    bool matched = false;
    try {
        function();
    } catch (const trtmc::Error& error) {
        matched = error.code() == code &&
                  std::string(error.what()).find("batch item[" + std::to_string(index) + "]") !=
                      std::string::npos;
    }
    check(matched, message);
}

void anonymous_class_ownership(const std::filesystem::path& root,
                               const trtmc::LoadOptions& options) {
    const auto path = root / "features_anonymous_owned.bundle";
    bundle(path, "unnamed_classes");
    const float pixels[] = {0.5F, 0.25F, 0.125F};
    const trtmc::ImageInput image({pixels, 3}, 1, 1);
    auto retained = [&] {
        auto classifier = trtmc::Model::load(path.string(), options);
        auto single = classifier.task<trtmc::ImageToClassScores>().run({image});
        auto batch = classifier.task<trtmc::BatchImageToClassScores>().run(
            {{{{image}, {{"scale", 2.0}, {"annotate", false}}}, {{image}, {{"scale", 0.5}}}}});
        return std::make_pair(std::move(single), std::move(batch));
    }();
    auto moved = std::move(retained);
    const auto& single = moved.first;
    check(single.scores().size() == 2 && single.scores()[0] == 18 && single.scores()[1] == 0.5F &&
              single.kind() == TRTMC_SCORE_LOGIT && single.labels().empty() &&
              single.vocabulary_id().empty(),
          "anonymous scalar scores remain complete model-local ordinals after owner move");
    const auto& batch = moved.second;
    check(batch.size() == 2 && batch[0].count == 4 && batch[1].count == 4 &&
              batch[0].scores[0] == 42 && batch[0].scores[1] == 0.5F && batch[0].scores[2] == 1 &&
              batch[0].scores[3] == 1 && batch[1].scores[0] == 10.5F &&
              batch[1].scores[1] == 100.5F && batch[1].scores[2] == 1 && batch[1].scores[3] == 1,
          "native batch preserves every ordered score without scalar fallback after model scope");
    check(batch[0].kind == TRTMC_SCORE_LOGIT && batch[0].labels.size == 4 &&
              batch[0].vocabulary_id.size != 0 && batch[1].kind == TRTMC_SCORE_LOGIT &&
              batch[1].labels.size == 0 && batch[1].vocabulary_id.size == 0,
          "one batch retains identified and model-local ordinal metadata independently");
}

void padding_contracts(const trtmc::Model& padded, const trtmc::Model& valid_only,
                       const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    auto pair = padded.task<trtmc::TextPairToTokenFeatures>().run({"a", "bc"});
    check(pair.features().rows == 4 && pair.tokens()[0].input_index == 0 &&
              pair.tokens()[1].input_index == 1 && pair.tokens()[1].byte_end == 2 &&
              pair.tokens()[2].input_index == TRTMC_FEATURE_INPUT_SPECIAL &&
              pair.tokens()[2].token_id == 101 && pair.features().values[4] == 8.25F &&
              pair.tokens()[3].input_index == TRTMC_FEATURE_INPUT_PADDING &&
              pair.tokens()[3].token_index == 3 && !pair.tokens()[3].has_byte_offsets &&
              pair.features().values[6] == 37.5F && pair.features().values[7] == -91.25F,
          "pair keeps source 0/1, inserted special -1 and padding -2 as separate roles");
    const trtmc::FeatureTokenizedPair masked{{101, 17, 29, 99}, {0, 0, 1, 0}, {1, 1, 1, 0}};
    auto raw = padded.task<trtmc::TextPairToTokenFeatures>().run({masked});
    check(raw.features().rows == 4 && raw.tokens()[3].token_id == 99 &&
              raw.tokens()[3].token_index == 3 &&
              raw.tokens()[3].input_index == TRTMC_FEATURE_INPUT_PADDING &&
              raw.features().values[6] == 37.5F && raw.features().values[7] == 99,
          "full-profile pair preserves its original masked padding row");
    auto valid = valid_only.task<trtmc::TextPairToTokenFeatures>().run({masked});
    check(valid.features().rows == 3 && valid.tokens()[2].input_index == 1,
          "existing valid-only pair behavior is unchanged");
    auto batch = padded.task<trtmc::BatchTextToTokenFeatures>().run(
        {{{{std::string{"ab"}}, {}}, {{std::vector<int32_t>{77, 88, 99}}, {}}}});
    check(batch.size() == 2 && batch[0].features.rows == 3 && batch[1].features.rows == 4 &&
              batch[0].tokens[1].has_byte_offsets &&
              batch[0].tokens[2].input_index == TRTMC_FEATURE_INPUT_PADDING &&
              !batch[0].tokens[2].has_byte_offsets && batch[1].tokens[2].token_id == 99 &&
              batch[1].tokens[2].input_index == 0 && batch[1].tokens[3].token_id == 99 &&
              batch[1].tokens[3].input_index == TRTMC_FEATURE_INPUT_PADDING &&
              batch[1].tokens[3].token_index == 3 && batch[1].features.data[9] == 37.5F &&
              batch[1].features.data[10] == -91.25F,
          "batch preserves nonzero padding and never infers padding from token ID");
    for (const char* mode : {"padding_offsets", "padding_bad_index"}) {
        const auto path = root / (std::string("features_") + mode + ".bundle");
        bundle(path, mode);
        auto invalid = trtmc::Model::load(path.string(), options);
        rejects([&] { (void)invalid.task<trtmc::TextToTokenFeatures>().run({std::string{"x"}}); },
                TRTMC_INTERNAL_ERROR,
                "padding byte offsets and unknown negative role are rejected");
        rejects_index(
            [&] {
                (void)invalid.task<trtmc::BatchTextToTokenFeatures>().run(
                    {{{{std::string{"x"}}, {}}}});
            },
            TRTMC_INTERNAL_ERROR, 0,
            "batch shares padding metadata checks and reports the invalid item");
    }
}

void global_pooled_contracts(const std::filesystem::path& root, const trtmc::LoadOptions& options) {
    const auto path = root / "features_global_pooled.bundle";
    bundle(path, "global_pooled");
    const float pixels[] = {0.5F, 0.25F, 0.125F};
    const trtmc::ImageInput image({pixels, 3}, 1, 1);
    auto retained = [&] {
        auto transient = trtmc::Model::load(path.string(), options);
        return transient.task<trtmc::ImageToTokenAndPooledFeatures>().run({image},
                                                                          {{"scale", 2.0}});
    }();
    auto result = std::move(retained);
    const auto matrix = result.features();
    const float expected[] = {40, 1, 39, 0, 41, 2};
    check(matrix.rows == 3 && matrix.columns == 2 && matrix.values.size() == 6 &&
              std::equal(matrix.values.begin(), matrix.values.end(), expected),
          "C++ retains the global pooled prefix and every patch row after model release");
    check(result.pooled_values().size() == 2 && result.pooled_values()[0] == 40 &&
              result.pooled_values()[1] == 1 && result.pooling() == "mean" &&
              result.normalization() == "none",
          "C++ pooled output retains its values and mean-pooling metadata after model release");
    const auto tokens = result.tokens();
    check(tokens.size() == 3 && tokens[0].role == TRTMC_IMAGE_TOKEN_GLOBAL_POOLED &&
              tokens[1].role == TRTMC_IMAGE_TOKEN_PATCH &&
              tokens[2].role == TRTMC_IMAGE_TOKEN_PATCH && result.grid_rows() == 1 &&
              result.grid_columns() == 2 && tokens[1].grid_row == 0 && tokens[1].grid_column == 0 &&
              tokens[1].x_min == 0 && tokens[1].y_min == 0 && tokens[1].x_max == 0.5F &&
              tokens[1].y_max == 1 && tokens[2].grid_row == 0 && tokens[2].grid_column == 1 &&
              tokens[2].x_min == 0.5F && tokens[2].y_min == 0 && tokens[2].x_max == 1 &&
              tokens[2].y_max == 1,
          "C++ preserves a global pooled role distinct from CLS and ordered patch coordinates");
    check(retained.tokens().empty() && retained.features().values.empty() &&
              retained.pooled_values().empty(),
          "moving global pooled results clears all borrowed source views");
    const auto invalid_path = root / "features_unknown_image_role.bundle";
    bundle(invalid_path, "unknown_image_role");
    auto invalid = trtmc::Model::load(invalid_path.string(), options);
    rejects([&] { invalid.task<trtmc::ImageToTokenAndPooledFeatures>().run({image}); },
            TRTMC_INTERNAL_ERROR, "unknown image token roles remain rejected by C++ tasks");
}

void exercise(const trtmc::Model& model) {
    const float pixels[] = {0.5F, 0.25F, 0.125F};
    const trtmc::ImageInput image({pixels, 3}, 1, 1);
    check(model.tasks().size() == 30, "all 30 distinct typed feature contracts are discoverable");
    const trtmc::BatchImageToClassScoresRequest batch_input{
        {{{image}, {}}, {{image}, {{"scale", 2.0}}}}};
    auto batch_classes = model.task<trtmc::BatchImageToClassScores>().run(batch_input);
    check(batch_classes.size() == 2 && batch_classes[0].scores[0] == 21 &&
              batch_classes[1].scores[0] == 42 && batch_classes[0].scores[2] == 1 &&
              batch_classes[1].scores[2] == 1,
          "two-item class-score batch has per-item config and one family batch invocation");

    const float alternate_pixels[] = {0.25F, 0, 0};
    const trtmc::ImageInput alternate({alternate_pixels, 3}, 1, 1);
    const trtmc::Config changed{{"scale", 2.0}, {"annotate", false}};
    auto batch_tokens = model.task<trtmc::BatchImageToTokenFeatures>().run(
        {{{{image}, {}}, {{alternate}, changed}}});
    check(batch_tokens.size() == 2 && batch_tokens[0].features.data[0] == 22 &&
              batch_tokens[1].features.data[0] == 44 &&
              batch_tokens[0].features.data[2] == batch_tokens[1].features.data[2] &&
              batch_tokens[1].features.data[1] == 0.25F &&
              batch_tokens[1].tokens[1].role == TRTMC_IMAGE_TOKEN_PATCH &&
              batch_tokens[1].tokens[1].x_max == 1,
          "native image-token batch retains per-item data, patch roles and invocation identity");
    auto batch_spatial = model.task<trtmc::BatchImageToSpatialFeatures>().run(
        {{{{image}, {}}, {{alternate}, changed}}});
    check(batch_spatial[0].map_count == 1 && batch_spatial[1].map_count == 2 &&
              batch_spatial[1].maps[0].width == 2 && batch_spatial[1].maps[0].channels == 3 &&
              batch_spatial[1].maps[0].values[0] == 46 &&
              batch_spatial[1].maps[0].values[1] == 0.25F &&
              batch_spatial[1].source_to_processed.offset_x == -3 &&
              batch_spatial[1].source_to_processed.scale_y == 4,
          "batch spatial output preserves heterogeneous map axes and resize/crop metadata");
    auto batch_pooled = model.task<trtmc::BatchImageToPooledFeatures>().run(
        {{{{image}, {}}, {{alternate}, changed}}});
    check(batch_pooled[1].count == 3 && batch_pooled[1].values[0] == 48 &&
              batch_pooled[1].values[1] == 0.25F &&
              trtmc::detail::string_view(batch_pooled[1].pooling) == "cls" &&
              trtmc::detail::string_view(batch_pooled[1].normalization) == "none",
          "pooled batch retains raw-feature interpretation instead of trained-space metadata");
    trtmc::Config changed_tag = changed;
    changed_tag.add("tag", "");
    auto batch_embedding = model.task<trtmc::BatchTextToEmbedding>().run(
        {{{{"ab", trtmc::EmbeddingRole::Query}, {}},
          {{"abcd", trtmc::EmbeddingRole::Document}, changed_tag}}});
    check(batch_embedding[0].values[1] == 102 && batch_embedding[0].values[2] == 1 &&
              batch_embedding[1].values[0] == 50 && batch_embedding[1].values[1] == 4 &&
              batch_embedding[1].values[2] == 2 &&
              trtmc::detail::string_view(batch_embedding[1].embedding_space) ==
                  "fixture..embedding",
          "batched embedding retains text roles, explicit false and empty config string");
    auto batch_text_tokens = model.task<trtmc::BatchTextToTokenFeatures>().run(
        {{{{std::string{"ab"}}, {}}, {{std::vector<int32_t>{77, 88, 99}}, changed}}});
    check(batch_text_tokens[0].features.rows == 2 && batch_text_tokens[1].features.rows == 3 &&
              batch_text_tokens[0].tokens[1].has_byte_offsets &&
              batch_text_tokens[0].tokens[1].byte_begin == 1 &&
              batch_text_tokens[1].tokens[0].token_id == 77 &&
              !batch_text_tokens[1].tokens[0].has_byte_offsets &&
              batch_text_tokens[1].features.data[0] == 52 &&
              batch_text_tokens[1].features.data[1] == 77,
          "batch text features preserve ragged token axes and both input representations");
    auto batch_joint = model.task<trtmc::BatchImageToTokenAndPooledFeatures>().run(
        {{{{image}, {}}, {{alternate}, changed}}});
    check(batch_joint[1].tokens.features.data[0] == 54 && batch_joint[1].pooled.values[0] == 54 &&
              batch_joint[1].tokens.features.data[2] == batch_joint[1].pooled.values[1] &&
              batch_joint[1].tokens.features.data[1] == 0.25F,
          "joint batch keeps token and pooled outputs from one family evaluation");
    const auto batch_task = model.task<trtmc::BatchImageToClassScores>();
    auto explicit_zero = batch_task.run(
        {{{{image}, {}}, {{alternate}, {{"scale", 0.0}, {"annotate", false}, {"tag", ""}}}}});
    check(explicit_zero[0].scores[1] == 100.5F && explicit_zero[1].scores[0] == 0 &&
              explicit_zero[1].scores[1] == 0.25F &&
              trtmc::detail::string_view(explicit_zero[1].vocabulary_id) == "fixture..classes",
          "per-item missing versus zero/false/empty values remain distinct");
    check(explicit_zero[0].scores[3] == 0 && explicit_zero[1].scores[3] == 0,
          "batch fixture never invokes its scalar class interface");
    const auto previous_invocation = explicit_zero[0].scores[2];
    auto invalid_batch = batch_input;
    invalid_batch.items[1].config = {{"scale", true}};
    rejects_index([&] { batch_task.run(invalid_batch); }, TRTMC_INVALID_CONFIG, 1,
                  "batch family preflight identifies a mistyped second config");
    invalid_batch.items[1].config = {{"scale", 1.0}, {"scale", 2.0}};
    rejects_index([&] { batch_task.run(invalid_batch); }, TRTMC_INVALID_CONFIG, 1,
                  "batch family preflight rejects duplicate second-item config");
    auto after_preflight = batch_task.run(batch_input);
    check(after_preflight[0].scores[2] == previous_invocation + 1,
          "invalid later config is rejected before any family batch inference marker changes");
    invalid_batch = batch_input;
    invalid_batch.items[1].input.image.wire.byte_size = 1;
    rejects_index([&] { batch_task.run(invalid_batch); }, TRTMC_INVALID_ARGUMENT, 1,
                  "shared transport identifies malformed second input before family call");
    rejects([&] { batch_task.run({}); }, TRTMC_INVALID_ARGUMENT,
            "empty native batch has an explicit contract error");
    rejects([&] { (void)batch_joint[2]; }, TRTMC_INVALID_ARGUMENT,
            "batch item access checks its index");
    auto moved_batch = std::move(batch_joint);
    check(batch_joint.size() == 0 && moved_batch.size() == 2,
          "batch result move transfers ownership and clears source count");

    auto extraction = model.task<trtmc::ImageToTokenAndPooledFeatures>().run({image});
    check(extraction.features().values[0] == 20 && extraction.features().values[1] == 1 &&
              extraction.pooled_values()[0] == 20 && extraction.pooled_values()[1] == 1 &&
              extraction.pooled_values()[2] == 0.5F && extraction.pooling() == "cls" &&
              extraction.normalization() == "none",
          "one family extraction owns both token and pooled outputs with one invocation marker");
    auto tokens = model.task<trtmc::TextToTokenFeatures>().run({std::string{"abc"}});
    check(tokens.features().rows == 1 && tokens.features().columns == 2 &&
              tokens.features().values[0] == 1 && tokens.tokens()[0].token_id == 17,
          "text token matrix and mapping are preserved");
    auto ids = model.task<trtmc::TextToTokenFeatures>().run({std::vector<int32_t>{77, 88}});
    check(ids.tokens()[0].token_id == 77 && ids.features().values[1] == 2,
          "already-tokenized representation reaches the same typed interface");
    auto pair = model.task<trtmc::TextPairToTokenFeatures>().run({"ab", "xyz"});
    check(pair.features().rows == 2 && pair.features().values[1] == 2 &&
              pair.features().values[3] == 3 && pair.tokens()[1].input_index == 1 &&
              pair.tokens()[1].has_byte_offsets && pair.tokens()[1].byte_end == 3,
          "pair order, segment association and UTF-8 byte intervals are not collapsed");
    trtmc::FeatureTokenizedPair encoded_pair{{101, 17, 29, 0}, {0, 0, 1, 1}, {1, 1, 1, 0}};
    auto pair_ids = model.task<trtmc::TextPairToTokenFeatures>().run({encoded_pair});
    check(pair_ids.features().rows == 3 && pair_ids.tokens()[2].token_id == 29 &&
              pair_ids.tokens()[2].input_index == 1 && pair_ids.tokens()[2].token_index == 2,
          "pair-aware tokenization preserves segment IDs and excludes masked padding");
    encoded_pair.attention_mask.clear();
    auto unmasked_pair = model.task<trtmc::TextPairToTokenFeatures>().run({encoded_pair});
    check(unmasked_pair.features().rows == 4,
          "absent pair mask explicitly means every token is valid");
    encoded_pair.attention_mask = {1};
    rejects([&] { model.task<trtmc::TextPairToTokenFeatures>().run({encoded_pair}); },
            TRTMC_INVALID_ARGUMENT, "mismatched tokenized-pair mask is rejected");
    encoded_pair.attention_mask.clear();
    encoded_pair.segment_ids.pop_back();
    rejects([&] { model.task<trtmc::TextPairToTokenFeatures>().run({encoded_pair}); },
            TRTMC_INVALID_ARGUMENT, "mismatched tokenized-pair segments are rejected");
    auto pooled = model.task<trtmc::TextToPooledFeatures>().run({std::string{"abc"}});
    check(pooled.values()[0] == 3 && pooled.pooling() == "mean" && pooled.normalization() == "none",
          "raw pooled features describe pooling separately from trained embeddings");
    auto head = model.task<trtmc::TextToHeadScores>().run({std::string{"abc"}}, {{"scale", 2.0}});
    check(head.values().size() == 4 && head.values()[0] == -4 && head.values()[1] == 3 &&
              head.shape().size() == 3 && head.shape()[0] == 1 && head.shape()[1] == 2 &&
              head.shape()[2] == 2 && head.kind() == TRTMC_SCORE_LOGIT &&
              head.pooling() == "none" && head.normalization() == "none",
          "head scores retain real rank and values without hidden/vocabulary interpretation");
    auto first_head = model.task<trtmc::TextToHeadScores>().run({std::vector<int32_t>{3, 4}},
                                                                {{"representation", "first"}});
    check(first_head.values().size() == 1 && first_head.values()[0] == -2 &&
              first_head.shape()[0] == 1 && first_head.pooling() == "first_token",
          "head score reduction belongs to family Config, not Core");
    auto unit_head = model.task<trtmc::TextToHeadScores>().run({std::string{"abc"}},
                                                               {{"representation", "unit"}});
    check(unit_head.kind() == TRTMC_SCORE_UNBOUNDED && unit_head.normalization() == "l2" &&
              unit_head.values()[0] == -0.6F && unit_head.values()[1] == 0.8F,
          "normalized head scores remain distinct from raw logits");
    auto embedded = model.task<trtmc::TextToEmbedding>().run({"abc", trtmc::EmbeddingRole::Query},
                                                             {{"scale", 2.0}});
    check(embedded.values()[0] == 8 && embedded.values()[1] == 1 &&
              embedded.embedding_space() == "fixture.embedding",
          "embedding role and family config cross all three layers");
    auto title = model.task<trtmc::TitleBodyToEmbedding>().run({"ab", "wxyz"});
    check(title.values()[0] == 7 && title.values()[1] == 4,
          "title and body remain separate inputs");
    auto vocabulary = model.task<trtmc::MaskedTextToTokenScores>().run({std::string{"<mask>"}});
    check(vocabulary.logits().columns == 3 && vocabulary.positions()[0].token_index == 2 &&
              vocabulary.vocabulary_id() == "fixture.vocabulary",
          "masked vocabulary scores retain position and vocabulary axes");
    const auto ranking = rank_masked_tokens(vocabulary, 2);
    check(ranking.size() == 1 && ranking[0].position.token_index == 2 &&
              ranking[0].candidates[0].token_id == 0 && ranking[0].candidates[0].logit == 6 &&
              ranking[0].candidates[1].token_id == 1 && ranking[0].candidates[1].logit == 6,
          "header-only ranking consumes real result-owner logits without normalization");
    auto retained_ranking = [&] {
        auto temporary = model.task<trtmc::MaskedTextToTokenScores>().run({std::string{"x"}});
        return rank_masked_tokens(temporary);
    }();
    check(retained_ranking[0].candidates.size() == 3 &&
              retained_ranking[0].candidates[0].logit == 6,
          "ranked candidates survive destruction of the native result owner");
    auto relations = model.task<trtmc::TextPairToPretrainingRelationScores>().run({"a", "b"});
    check(relations.labels()[1] == "not_next" && relations.kind() == TRTMC_SCORE_PROBABILITY &&
              relations.scores()[1] == 0.75F,
          "pretraining relation scores carry explicit label meanings");
    const auto multimodal = model.task<trtmc::TextRegionFeaturesToPretrainingScores>();
    const int64_t text_ids[2]{101, 103};
    const uint8_t text_mask[2]{1, 0};
    const int64_t text_segments[2]{0, 1};
    const uint8_t region_mask[1]{1};
    const int64_t region_segments[1]{1};
    const float region[2]{2.5F, -3.0F};
    const int64_t alignment[2]{1, -1};
    trtmc::TextRegionFeaturesToPretrainingScoresRequest multimodal_input{
        text_ids,    text_mask,       text_segments, {region, 1, 2},
        region_mask, region_segments, alignment,     2};
    const auto multimodal_result = multimodal.run(multimodal_input);
    const auto predictions = multimodal_result.token_logits();
    const auto relation_scores = multimodal_result.relation_scores();
    const auto relation_labels = multimodal_result.relation_labels();
    check(
        predictions.rows == 3 && predictions.columns == 2 && predictions.values[0] == 103 &&
            predictions.values[1] == 10 && predictions.values[2] == 2.5F &&
            predictions.values[3] == -3 && predictions.values[4] == 1 &&
            predictions.values[5] == -1 && relation_scores.size() == 2 &&
            relation_scores[0] == -1 && relation_scores[1] == 0.5F && relation_labels.size() == 2 &&
            relation_labels[1] == "unrelated" &&
            multimodal_result.relation_score_kind() == TRTMC_SCORE_LOGIT,
        "multimodal pretraining preserves region data, masks, segments, alignment and both heads");
    auto no_alignment = multimodal_input;
    no_alignment.alignment = {};
    no_alignment.alignment_columns = 0;
    const auto default_result = multimodal.run(no_alignment);
    check(default_result.token_logits().values[4] == 0 && predictions.values[4] == 1,
          "empty alignment is accepted and earlier results retain their storage");
    const int64_t out_of_range_alignment[2]{2, -1};
    multimodal_input.alignment = out_of_range_alignment;
    rejects([&] { multimodal.run(multimodal_input); }, TRTMC_INVALID_ARGUMENT,
            "multimodal pretraining rejects alignment outside text tokens");
    multimodal_input.alignment = alignment;
    multimodal_input.region_features.rows = 2;
    rejects([&] { multimodal.run(multimodal_input); }, TRTMC_INVALID_ARGUMENT,
            "multimodal pretraining rejects a region shape that exceeds the input buffer");
    const auto reject_pretraining = [&](const auto& invalid, std::string_view diagnostic) {
        bool rejected = false;
        try {
            multimodal.run(invalid);
        } catch (const trtmc::Error& error) {
            rejected = error.code() == TRTMC_INVALID_ARGUMENT &&
                       std::string_view(error.what()).find(diagnostic) != std::string_view::npos;
        }
        check(rejected, diagnostic.data());
    };
    const uint8_t nonbinary_mask[]{1, 2};
    auto invalid_multimodal = no_alignment;
    invalid_multimodal.text_attention_mask = nonbinary_mask;
    reject_pretraining(invalid_multimodal, "pretraining mask must contain zero or one");
    invalid_multimodal = no_alignment;
    invalid_multimodal.text_attention_mask = region_mask;
    reject_pretraining(invalid_multimodal, "pretraining mask length mismatch");
    invalid_multimodal = no_alignment;
    invalid_multimodal.region_attention_mask = text_mask;
    reject_pretraining(invalid_multimodal, "pretraining mask length mismatch");
    invalid_multimodal = no_alignment;
    invalid_multimodal.text_segment_ids = region_segments;
    reject_pretraining(invalid_multimodal, "pretraining segment length mismatch");
    invalid_multimodal = no_alignment;
    invalid_multimodal.alignment = alignment;
    invalid_multimodal.alignment_columns = 3;
    reject_pretraining(invalid_multimodal, "pretraining alignment shape mismatch");
    auto replaced = model.task<trtmc::TextToReplacedTokenScores>().run({std::string{"a b"}});
    check(replaced.logits()[0] == -2 && replaced.logits()[1] == 2 &&
              replaced.tokens()[1].token_index == 1,
          "replaced-token logits are distinct from vocabulary scores");
    trtmc::TextPredictionPositionsToTokenScoresRequest prediction{
        {41, 9007199254740993LL}, {1, 1}, {0, 1}, {0, 1, 0, 1}, {1, 0, 1}};
    auto positions = model.task<trtmc::TextPredictionPositionsToTokenScores>().run(prediction);
    check(positions.logits().rows == 3 && positions.positions()[0].token_id == 9007199254740993LL &&
              positions.positions()[1].token_index == 0 &&
              positions.positions()[2].token_index == 1 && positions.logits().values[2] == 1,
          "XLNet positions, duplicates, integer IDs and blocked-column polarity survive");
    auto image_tokens = model.task<trtmc::ImageToTokenFeatures>().run({image});
    check(image_tokens.features().rows == 3 &&
              image_tokens.tokens()[0].role == TRTMC_IMAGE_TOKEN_CLASS &&
              image_tokens.tokens()[1].role == TRTMC_IMAGE_TOKEN_REGISTER &&
              image_tokens.tokens()[2].role == TRTMC_IMAGE_TOKEN_PATCH &&
              image_tokens.tokens()[2].x_max == 1 && image_tokens.grid_columns() == 1,
          "image feature tokens retain class/register/patch roles and spatial mapping");
    auto spatial = model.task<trtmc::ImageToSpatialFeatures>().run({image});
    check(spatial.maps().size() == 1 && spatial.maps()[0].channels == 2 &&
              spatial.maps()[0].values[1] == 0.5F && spatial.maps()[0].stride_x == 2 &&
              spatial.processed_image_width() == 2,
          "named spatial maps preserve CHW axes and processed-image stride");
    const auto transform = spatial.source_to_processed();
    check(transform.scale_x == 2 && transform.scale_y == 4 && transform.offset_x == -3 &&
              transform.offset_y == 5,
          "resize/crop transform remains separate from feature-grid stride");
    auto image_pooled = model.task<trtmc::ImageToPooledFeatures>().run({image});
    check(image_pooled.values()[0] == 12 && image_pooled.pooling() == "cls",
          "image pooled features have their own route");
    auto image_embedded = model.task<trtmc::ImageToEmbedding>().run({image});
    check(image_embedded.values()[0] == 13 && image_embedded.values()[1] == 0.5F,
          "image document embedding route preserves pixels");
    auto joint = model.task<trtmc::ImageTextToEmbedding>().run({image, "doc"});
    check(joint.values().size() == 3 && joint.values()[0] == 14 && joint.values()[2] == 3,
          "joint image/text embedding is one complete input");
    // Two points of three floats: six floats, so the float count differs from num_points.
    const float cloud[6]{1, 2, 3, 4, 5, 6};
    const auto cloud_task = model.task<trtmc::PointsToEmbedding>();
    auto cloud_embedded = cloud_task.run({{cloud}, 2, 3});
    check(cloud_embedded.values().size() == 4 && cloud_embedded.values()[0] == 19 &&
              cloud_embedded.values()[1] == 4 && cloud_embedded.values()[2] == 2 &&
              cloud_embedded.values()[3] == 3 &&
              cloud_embedded.embedding_space() == "fixture.embedding" &&
              cloud_embedded.pooling() == "mean" && cloud_embedded.normalization() == "none",
          "point-cloud embedding sends num_points, not the float count, across the C ABI");
    auto cloud_pairs = cloud_task.run({{cloud}, 3, 2}, {{"scale", 2.0}});
    check(cloud_pairs.values().size() == 4 && cloud_pairs.values()[0] == 38 &&
              cloud_pairs.values()[1] == 5 && cloud_pairs.values()[2] == 3 &&
              cloud_pairs.values()[3] == 2,
          "the same floats split by input_dim into a different point count");
    auto text_score = model.task<trtmc::TextPairToRelevance>().run({"q", "doc"});
    check(text_score.score() == 46 && text_score.kind() == TRTMC_SCORE_UNBOUNDED,
          "text query/document roles survive");
    auto image_score = model.task<trtmc::TextImageToRelevance>().run({"q", image});
    check(image_score.score() == 17.5F, "image relevance route receives the image document");
    auto joint_score = model.task<trtmc::TextImageTextToRelevance>().run({"q", image, "doc"});
    check(joint_score.score() == 48.5F, "joint relevance retains query and document text roles");
    auto documents = model.task<trtmc::TextQueryDocumentsToRelevance>().run(
        {"q", {std::string(20, 'a'), "x", std::string(30, 'z')}});
    check(documents.scores().size() == 3 && documents.scores()[0] == 1120 &&
              documents.scores()[1] == 1111 && documents.scores()[2] == 1150 &&
              documents.kind() == TRTMC_SCORE_UNBOUNDED,
          "shared-query documents use one family list call and retain unsorted input order");
    auto empty_documents = model.task<trtmc::TextQueryDocumentsToRelevance>().run({"q", {}});
    check(empty_documents.scores().empty(),
          "empty documents retain existing empty-result behavior");
    auto classes = model.task<trtmc::ImageToClassScores>().run({image});
    check(classes.scores()[0] == 18 && classes.labels()[1] == "right" &&
              classes.vocabulary_id() == "fixture.classes",
          "image class output includes label vocabulary");
    auto moved = std::move(tokens);
    check(tokens.tokens().empty() && moved.features().values[0] == 1,
          "result move clears borrowed source views");

    rejects([&] { model.task<trtmc::TextToEmbedding>().run({"x"}, {{"scale", "bad"}}); },
            TRTMC_INVALID_CONFIG, "family owns config type validation");
    prediction.blocked_attention[0] = 2;
    rejects([&] { model.task<trtmc::TextPredictionPositionsToTokenScores>().run(prediction); },
            TRTMC_INVALID_ARGUMENT, "invalid blocked-attention bool is rejected");
    prediction.blocked_attention[0] = 0;
    prediction.prediction_positions[0] = 2;
    rejects([&] { model.task<trtmc::TextPredictionPositionsToTokenScores>().run(prediction); },
            TRTMC_INVALID_ARGUMENT, "out-of-range prediction position is rejected");
    auto wrong_image = image;
    wrong_image.wire.byte_size = 1;
    rejects([&] { model.task<trtmc::ImageToEmbedding>().run({wrong_image}); },
            TRTMC_INVALID_ARGUMENT, "malformed image uses the existing checked HWC converter");
    rejects([&] { cloud_task.run({{cloud}, 3, 3}); }, TRTMC_INVALID_ARGUMENT,
            "num_points * input_dim beyond the caller span is rejected before the call");
    rejects([&] { cloud_task.run({{cloud}, 1, 3}); }, TRTMC_INVALID_ARGUMENT,
            "a span longer than num_points * input_dim is rejected");
    rejects([&] { cloud_task.run({{cloud}, 2, 0}); }, TRTMC_INVALID_ARGUMENT,
            "a zero input_dim never matches a nonempty point span");
    rejects([&] { cloud_task.run({{cloud}, 2, 3}, {{"scale", "bad"}}); }, TRTMC_INVALID_CONFIG,
            "point-cloud embedding config types use the family field table");
}
} // namespace

static int spatial_contracts(int argc, char** argv) {
    if (argc != 2)
        return 2;
    try {
        const std::filesystem::path root(argv[1]);
        auto load = [&](const char* mode) {
            const auto path = root / (std::string("spatial-cpp-") + mode + ".bundle");
            bundle(path, mode);
            trtmc::LoadOptions options;
            options.runtime_root = root.string();
            return trtmc::Model::load(path.string(), options);
        };
        float a[2]{0.2F, 0.8F}, b[2]{0.7F, 0.9F};
        trtmc::SpatialFeaturesToClassScoresRequest input{
            {{"first", {a}, 1, 1, 2}, {"second", {b}, 1, 1, 2}}};
        auto model = load("spatial_features_to_class_scores");
        auto task = model.task<trtmc::SpatialFeaturesToClassScores>();
        auto first = task.run(input);
        auto view = first.view();
        check(view.values.size == 4 && view.classes == 2 && view.height == 1 && view.width == 2,
              "retain class-major output shape");
        check(view.values.data[1] + view.values.data[3] > 1.0F,
              "independent class probabilities are not normalized");
        check(view.class_names.size == 2 && std::string_view(view.class_names.data[1].data,
                                                             view.class_names.data[1].size) == "b",
              "preserve class names in score order");
        a[0] = 0.1F;
        auto second = task.run(input);
        check(first.view().values.data[0] == 0.2F && second.view().values.data[0] == 0.1F,
              "results own storage across calls");
        auto invalid = input;
        invalid.inputs[0].width = 3;
        rejects([&] { (void)task.run(invalid); }, TRTMC_INVALID_ARGUMENT,
                "reject inconsistent CHW input sizes");
        invalid = input;
        invalid.inputs[1].name = "first";
        rejects([&] { (void)task.run(invalid); }, TRTMC_INVALID_ARGUMENT,
                "reject duplicate input names");
        invalid = input;
        invalid.inputs[0].channels = UINT64_MAX;
        invalid.inputs[0].height = 2;
        rejects([&] { (void)task.run(invalid); }, TRTMC_INVALID_ARGUMENT,
                "reject overflowing shapes before reading input values");
        for (const char* mode :
             {"spatial_bad_shape", "spatial_bad_names", "spatial_bad_probability"})
            rejects(
                [&] { (void)load(mode).task<trtmc::SpatialFeaturesToClassScores>().run(input); },
                TRTMC_INTERNAL_ERROR, "reject a malformed family result");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
    return failures ? 1 : 0;
}

int main(int argc, char** argv) {
    if (argc != 2)
        return 2;
    try {
        const std::filesystem::path root(argv[1]);
        trtmc::LoadOptions options;
        options.runtime_root = root.string();
        video_features(root, options);
        video_relevance(root, options);
        spectral_features(root, options);

        document_layout_tokens(root, options);
        document_features(root, options);

        entity_relations(root, options);
        global_pooled_contracts(root, options);
        for (const std::string mode :
             {"all", "none", "missing", "bad_shape", "bad_count", "missing_pooler",
              "bad_batch_count", "missing_batch_pooler", "padding"})
            bundle(root / ("features_" + mode + ".bundle"), mode);
        auto model = trtmc::Model::load((root / "features_all.bundle").string(), options);
        exercise(model);
        auto padded = trtmc::Model::load((root / "features_padding.bundle").string(), options);
        auto padded_rows = padded.task<trtmc::TextToTokenFeatures>().run({std::string{"x"}});
        check(padded_rows.features().rows == 2 && padded_rows.features().columns == 2 &&
                  padded_rows.features().values[2] == 37.5F &&
                  padded_rows.features().values[3] == -91.25F &&
                  padded_rows.tokens()[1].input_index == TRTMC_FEATURE_INPUT_PADDING &&
                  padded_rows.tokens()[1].token_id == 99 &&
                  padded_rows.tokens()[1].token_index == 7 &&
                  !padded_rows.tokens()[1].has_byte_offsets,
              "C++ preserves nonzero raw padding features and explicit token metadata");
        padding_contracts(padded, model, root, options);
        for (const std::string mode : {"none", "missing"}) {
            auto absent =
                trtmc::Model::load((root / ("features_" + mode + ".bundle")).string(), options);
            check(absent.tasks().empty() && !absent.supports<trtmc::TextToEmbedding>(),
                  "a loaded variant without bindings does not advertise a task");
        }
        auto bad = trtmc::Model::load((root / "features_bad_shape.bundle").string(), options);
        for (const std::string mode :
             {"head_bad_shape", "head_zero_dim", "head_empty_shape", "head_overflow",
              "head_bad_kind", "head_missing_pooling", "head_missing_normalization"}) {
            const auto path = root / (mode + ".bundle");
            bundle(path, mode);
            auto invalid = trtmc::Model::load(path.string(), options);
            rejects([&] { invalid.task<trtmc::TextToHeadScores>().run({std::string{"x"}}); },
                    TRTMC_INTERNAL_ERROR, "invalid head score shape/kind/metadata is rejected");
        }
        rejects([&] { bad.task<trtmc::TextToTokenFeatures>().run({std::string{"x"}}); },
                TRTMC_INTERNAL_ERROR,
                "malformed family result fails without exposing wrong-sized arrays");
        auto bad_count = trtmc::Model::load((root / "features_bad_count.bundle").string(), options);
        rejects(
            [&] { bad_count.task<trtmc::TextQueryDocumentsToRelevance>().run({"q", {"a", "b"}}); },
            TRTMC_INTERNAL_ERROR, "list relevance result must match document count");
        auto missing_pooler =
            trtmc::Model::load((root / "features_missing_pooler.bundle").string(), options);
        const float pixels[] = {0.5F, 0.25F, 0.125F};
        const trtmc::ImageInput image({pixels, 3}, 1, 1);
        for (const std::string mode :
             {"unnamed_classes", "blank_classes", "empty_classes", "named_classes",
              "ordinal_classes", "blank_identified_classes", "short_class_labels"}) {
            const auto path = root / ("features_" + mode + ".bundle");
            bundle(path, mode);
            auto classifier = trtmc::Model::load(path.string(), options);
            if (mode == "unnamed_classes" || mode == "named_classes" || mode == "ordinal_classes" ||
                mode == "blank_identified_classes") {
                auto single = classifier.task<trtmc::ImageToClassScores>().run({image});
                auto batch = classifier.task<trtmc::BatchImageToClassScores>().run(
                    {{{{image}, {}}, {{image}, {}}}});
                check(single.scores().size() == 2 && single.scores()[0] == 18 &&
                          single.scores()[1] == 0.5F && batch[1].count == 4 &&
                          batch[1].scores[0] == 21 && batch[1].scores[1] == 100.5F &&
                          batch[1].scores[2] == 1 && batch[1].scores[3] == 1 &&
                          single.kind() == TRTMC_SCORE_LOGIT,
                      "named, identified and model-local class ordinals preserve all raw scores");
                check((mode == "named_classes" && single.vocabulary_id().empty() &&
                       single.labels()[1] == "right") ||
                          (mode == "ordinal_classes" && single.labels().empty() &&
                           single.vocabulary_id() == "fixture.classes") ||
                          (mode == "unnamed_classes" && single.labels().empty() &&
                           single.vocabulary_id().empty()) ||
                          (mode == "blank_identified_classes" && single.labels().size() == 2 &&
                           single.labels()[0].empty() && single.labels()[1].empty() &&
                           single.vocabulary_id() == "fixture.classes"),
                      "missing class metadata is not invented and explicit identity stays valid");
            } else {
                rejects([&] { classifier.task<trtmc::ImageToClassScores>().run({image}); },
                        TRTMC_INTERNAL_ERROR,
                        "empty scores, incomplete labels and unidentified blank labels reject");
                rejects_index(
                    [&] {
                        classifier.task<trtmc::BatchImageToClassScores>().run(
                            {{{{image}, {}}, {{image}, {}}}});
                    },
                    TRTMC_INTERNAL_ERROR, 1,
                    "invalid second class result fails the batch with its item index");
            }
        }
        anonymous_class_ownership(root, options);
        auto bad_batch =
            trtmc::Model::load((root / "features_bad_batch_count.bundle").string(), options);
        rejects(
            [&] {
                bad_batch.task<trtmc::BatchImageToClassScores>().run(
                    {{{{image}, {}}, {{image}, {}}}});
            },
            TRTMC_INTERNAL_ERROR, "native batch output count must exactly match input count");
        auto bad_joint =
            trtmc::Model::load((root / "features_missing_batch_pooler.bundle").string(), options);
        rejects_index(
            [&] {
                bad_joint.task<trtmc::BatchImageToTokenAndPooledFeatures>().run(
                    {{{{image}, {}}, {{image}, {}}}});
            },
            TRTMC_INTERNAL_ERROR, 1,
            "packing identifies missing second-item pooler without returning a partial batch");
        auto after_failed_pack =
            bad_joint.task<trtmc::BatchImageToClassScores>().run({{{{image}, {}}}});
        check(after_failed_pack[0].scores[2] == 2,
              "atomic returned results do not roll back family execution effects");
        rejects([&] { missing_pooler.task<trtmc::ImageToTokenAndPooledFeatures>().run({image}); },
                TRTMC_INTERNAL_ERROR,
                "joint extraction cannot silently return tokens without mandatory pooled output");
        auto retained = [&] {
            auto transient = trtmc::Model::load((root / "features_all.bundle").string(), options);
            return transient.task<trtmc::TextToEmbedding>().run({"retained"});
        }();
        check(retained.embedding_space() == "fixture.embedding",
              "C++ result retains owned metadata after model scope");
        auto retained_head = [&] {
            auto transient = trtmc::Model::load((root / "features_all.bundle").string(), options);
            return transient.task<trtmc::TextToHeadScores>().run({std::string{"owned"}});
        }();
        auto moved_head = std::move(retained_head);
        check(moved_head.values()[1] == 5 && moved_head.shape()[2] == 2 &&
                  moved_head.pooling() == "none" && retained_head.values().empty(),
              "head values, shape and metadata remain owned after model release and result move");
        const auto unidentified_path = root / "features_unknown_embedding_space.bundle";
        bundle(unidentified_path, "unknown_embedding_space");
        auto unidentified = trtmc::Model::load(unidentified_path.string(), options);
        auto unidentified_result = unidentified.task<trtmc::TextToEmbedding>().run({"local"});
        check(unidentified_result.values().size() == 2 && unidentified_result.values()[0] == 4 &&
                  unidentified_result.embedding_space().empty() &&
                  unidentified_result.pooling() == "mean" &&
                  unidentified_result.normalization() == "none",
              "unknown checkpoint identity preserves computed embeddings without a fabricated ID");
        auto unidentified_batch = unidentified.task<trtmc::BatchTextToEmbedding>().run(
            {{{{"a", trtmc::EmbeddingRole::Default}, {}},
              {{"b", trtmc::EmbeddingRole::Query}, {}}}});
        check(unidentified_batch.size() == 2 && unidentified_batch[0].count == 4 &&
                  unidentified_batch[1].count == 4 &&
                  unidentified_batch[0].embedding_space.size == 0 &&
                  unidentified_batch[1].embedding_space.size == 0,
              "native batch also preserves unknown space metadata without inventing a shared ID");
    } catch (const std::exception& error) {
        std::cerr << "unexpected: " << error.what() << '\n';
        return 1;
    }
    check(spatial_contracts(argc, argv) == 0, "spatial feature contracts");
    return failures == 0 ? 0 : 1;
}
