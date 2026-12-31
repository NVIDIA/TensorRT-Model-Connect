/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <nlohmann/json.hpp>
#include <string>
#include <tuple>
#include <vector>

namespace {

using Json = nlohmann::json;

int failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::cerr << "FAIL: " << name << '\n';
        ++failures;
    }
}

void write_bundle(const std::filesystem::path& path,
                  const std::string& task = "time_series_forecast",
                  const std::string& family = "fake") {
    static constexpr unsigned char magic[8] = {'B', 'U', 'N', 'D', 'L', 'E', '\x01', '\0'};
    const std::string header = Json{{"format", 1},
                                    {"family", family},
                                    {"task", task},
                                    {"backend", "fake"},
                                    {"sections",
                                     {{"runtime.json", {{"offset", 0}, {"length", 2}}},
                                      {"engine.plan", {{"offset", 2}, {"length", 4}}}}}}
                                   .dump();
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(magic), sizeof(magic));
    const std::uint64_t length = header.size();
    for (int shift = 0; shift < 64; shift += 8)
        output.put(static_cast<char>((length >> shift) & 0xffU));
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    output.write("{}PLAN", 6);
    if (!output)
        throw std::runtime_error("failed to write fake bundle");
}

std::string shell_quote(const std::string& value) {
    std::string result{"'"};
    for (const char character : value)
        result += character == '\'' ? "'\\''" : std::string(1, character);
    return result + "'";
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr
            << "usage: test_benchmark_worker_e2e WORKER EXISTING_RUNTIME_ROOT SDK_RUNTIME_ROOT\n";
        return 2;
    }

    const std::filesystem::path runtime_root(argv[2]);
    const auto bundle_path = runtime_root / "benchmark_fake.bundle";
    const auto request_path = runtime_root / "benchmark_fake_request.json";
    const auto output_path = runtime_root / "benchmark_fake_result.json";
    std::filesystem::remove(bundle_path);
    std::filesystem::remove(request_path);
    std::filesystem::remove(output_path);

    try {
        write_bundle(bundle_path);
        const Json request = {
            {"schema_version", 2},
            {"case_name", "fake-forecast"},
            {"bundle", bundle_path.string()},
            {"runtime_root", runtime_root.string()},
            {"operation", "solve"},
            {"request", {{"past_values", {1.0F, 2.0F, 3.0F}}}},
            {"measurement",
             {{"warmup", 1}, {"iterations", 2}, {"timing_scope", "public_task_call_wall"}}},
        };
        {
            std::ofstream request_file(request_path);
            request_file << request << '\n';
            if (!request_file)
                throw std::runtime_error("failed to write worker request");
        }

        const std::string command = shell_quote(argv[1]) + " --request " +
                                    shell_quote(request_path.string()) + " --output " +
                                    shell_quote(output_path.string());
        check(std::system(command.c_str()) == 0, "worker process completed");

        std::ifstream output_file(output_path);
        Json result;
        output_file >> result;
        if (!output_file)
            throw std::runtime_error("failed to read worker result");

        check(result.at("schema_version") == "trtmc.benchmark-worker-result/v2", "result schema");
        check(result.at("status") == "completed", "result status");
        check(result.at("case_name") == "fake-forecast", "case identity");
        check(result.at("operation") == "solve", "public task operation");
        check(result.at("timing_scope") == "public_task_call_wall", "timing scope");
        check(result.at("observation_serialization_included") == false,
              "receipt identifies the corrected observation timing boundary");
        check(result.at("warmup") == 1, "warmup count");
        check(result.at("iterations") == 2, "iteration count");
        check(result.at("load_ms").is_number() && result.at("load_ms").get<double>() >= 0.0,
              "task load measured");

        const auto& observations = result.at("observations");
        check(observations.is_array() && observations.size() == 2, "two observations returned");
        for (const auto& observation : observations) {
            check(observation.at("windows") == 1, "forecast window returned");
            check(observation.at("forecast_elements") == 3, "forecast values returned");
            check(observation.at("shape") == Json::array({1, 3}), "forecast shape returned");
            check(observation.at("runtime_e2e_wall_ms").is_number() &&
                      observation.at("runtime_e2e_wall_ms").get<double>() >= 0.0,
                  "task call measured");
        }
        const auto& summary = result.at("output_summary");
        check(summary.at("windows") == 1, "summary window returned");
        check(summary.at("forecast_elements") == 3, "summary values returned");
        check(summary.at("shape") == Json::array({1, 3}), "summary shape returned");

        for (const auto& [task, operation, expected_values, feature_kind] : {
                 std::tuple{"encoding", "encode", Json::array({5.0, 1.0, 2.0, 3.0}), "token"},
                 std::tuple{"embedding", "embed", Json::array({5.0, 4.0}), "pooled"},
             }) {
            const auto vector_bundle =
                runtime_root / (std::string("benchmark_fake_") + task + ".bundle");
            write_bundle(vector_bundle, task);
            Json vector_request = request;
            vector_request["case_name"] = std::string("fake-") + task;
            vector_request["bundle"] = vector_bundle.string();
            vector_request["operation"] = operation;
            vector_request["request"] = {{"prompt", "Hello"}};
            {
                std::ofstream request_file(request_path);
                request_file << vector_request << '\n';
            }
            check(std::system(command.c_str()) == 0, "encoder worker process completed");
            std::ifstream vector_output_file(output_path);
            Json vector_result;
            vector_output_file >> vector_result;
            const auto& vector_summary = vector_result.at("output_summary");
            check(vector_summary.at("values") == expected_values,
                  "legacy encoder output retains values for Accuracy comparison");
            check(vector_summary.at("feature_kind") == feature_kind,
                  "legacy encoder output identifies token or pooled semantics");
            std::filesystem::remove(vector_bundle);
        }

        const auto feature_image = runtime_root / "benchmark_fake_features.ppm";
        {
            std::ofstream image(feature_image, std::ios::binary);
            image << "P6\n1 1\n255\n";
            image.write("ABC", 3);
        }
        const auto feature_bundle = runtime_root / "benchmark_fake_image_features.bundle";
        write_bundle(feature_bundle, "image_features");
        Json feature_request = request;
        feature_request["case_name"] = "fake-image-features";
        feature_request["bundle"] = feature_bundle.string();
        feature_request["operation"] = "extract_features";
        feature_request["request"] = {{"image_path", feature_image.string()}};
        {
            std::ofstream request_file(request_path);
            request_file << feature_request << '\n';
        }
        check(std::system(command.c_str()) == 0, "legacy image feature worker completed");
        std::ifstream feature_output_file(output_path);
        Json feature_result;
        feature_output_file >> feature_result;
        const auto& feature_summary = feature_result.at("output_summary");
        check(feature_summary.at("pooler_output") == Json::array({0.25F, 0.75F}),
              "legacy image feature output retains pooled values for Accuracy comparison");
        check(feature_summary.at("pooler_output_shape") == Json::array({1, 2}),
              "legacy image feature output retains pooled shape");
        std::filesystem::remove(feature_bundle);
        std::filesystem::remove(feature_image);

        const auto image_bundle = runtime_root / "benchmark_fake_image_generation.bundle";
        write_bundle(image_bundle, "image_generation");
        Json image_request = request;
        image_request["case_name"] = "fake-image-generation";
        image_request["bundle"] = image_bundle.string();
        image_request["operation"] = "generate_image";
        image_request["request"] = {{"prompt", "Hello"}};
        {
            std::ofstream request_file(request_path);
            request_file << image_request << '\n';
        }
        check(std::system(command.c_str()) == 0,
              "text-only prompt uses generation when a task also supports editing and batching");
        std::ifstream image_output_file(output_path);
        Json image_result;
        image_output_file >> image_result;
        check(image_result.at("status") == "completed" &&
                  image_result.at("output_summary").at("generated_images") == 1,
              "single image generation returns one result");
        const auto image_artifacts = image_result.at("output_summary").at("image_artifacts");
        check(image_artifacts.size() == 1 &&
                  std::filesystem::is_regular_file(runtime_root / image_artifacts.at(0)),
              "legacy image generation retains the actual PNG outside timed execution");
        std::filesystem::remove(image_bundle);

        const auto audio_bundle = runtime_root / "benchmark_fake_audio_generation.bundle";
        write_bundle(audio_bundle, "audio_generation");
        Json audio_request = request;
        audio_request["case_name"] = "fake-audio-generation";
        audio_request["bundle"] = audio_bundle.string();
        audio_request["operation"] = "generate_audio";
        audio_request["request"] = {{"prompt", "Hello"}};
        {
            std::ofstream request_file(request_path);
            request_file << audio_request << '\n';
        }
        check(std::system(command.c_str()) == 0, "legacy audio worker process completed");
        std::ifstream audio_output_file(output_path);
        Json audio_result;
        audio_output_file >> audio_result;
        const auto audio_artifact =
            audio_result.at("output_summary").at("audio_artifact").get<std::string>();
        check(audio_result.at("status") == "completed" &&
                  std::filesystem::is_regular_file(runtime_root / audio_artifact),
              "legacy audio generation retains the actual WAV outside timed execution");
        std::filesystem::remove(audio_bundle);

        const auto legacy_image = runtime_root / "benchmark_legacy_segment.ppm";
        {
            std::ofstream image(legacy_image, std::ios::binary);
            image << "P6\n2 1\n255\n";
            image.write("ABCDEF", 6);
        }
        const auto segment_bundle = runtime_root / "benchmark_fake_segmentation.bundle";
        write_bundle(segment_bundle, "segmentation");
        Json segment_request = request;
        segment_request["case_name"] = "fake-segmentation";
        segment_request["bundle"] = segment_bundle.string();
        segment_request["operation"] = "segment";
        segment_request["request"] = {{"image_path", legacy_image.string()}};
        {
            std::ofstream request_file(request_path);
            request_file << segment_request << '\n';
        }
        check(std::system(command.c_str()) == 0, "segmentation worker process completed");
        std::ifstream segment_output_file(output_path);
        Json segment_result;
        segment_output_file >> segment_result;
        check(segment_result.at("output_summary").at("mask") == Json::array({7, 7}),
              "legacy segmentation retains labels for Accuracy comparison");
        std::filesystem::remove(segment_bundle);

        const auto detection_bundle = runtime_root / "benchmark_fake_detection.bundle";
        write_bundle(detection_bundle, "object_detection");
        Json detection_request = request;
        detection_request["case_name"] = "fake-detection";
        detection_request["bundle"] = detection_bundle.string();
        detection_request["operation"] = "detect";
        detection_request["request"] = {{"image_path", legacy_image.string()}};
        {
            std::ofstream request_file(request_path);
            request_file << detection_request << '\n';
        }
        check(std::system(command.c_str()) == 0, "detection worker process completed");
        std::ifstream detection_output_file(output_path);
        Json detection_result;
        detection_output_file >> detection_result;
        const auto& detection = detection_result.at("output_summary");
        check(detection.at("boxes") == Json::array({-2, 1, 5, 1, 0, 0, 1, 1}) &&
                  detection.at("scores") == Json::array({0.75, 0.0}) &&
                  detection.at("class_ids") == Json::array({42, 7}) &&
                  detection.at("shape") == Json::array({2, 4}) &&
                  detection.at("coordinates") == "xyxy" && detection.at("units") == "pixels",
              "legacy detection retains boxes, scores and classes for Accuracy comparison");
        std::filesystem::remove(detection_bundle);

        const auto prompted_bundle = runtime_root / "benchmark_fake_prompted.bundle";
        write_bundle(prompted_bundle, "prompted_segmentation");
        Json prompted_request = request;
        prompted_request["case_name"] = "fake-prompted-segmentation";
        prompted_request["bundle"] = prompted_bundle.string();
        prompted_request["operation"] = "segment_prompted";
        prompted_request["request"] = {{"image_path", legacy_image.string()}};
        {
            std::ofstream request_file(request_path);
            request_file << prompted_request << '\n';
        }
        check(std::system(command.c_str()) == 0, "prompted segmentation worker process completed");
        std::ifstream prompted_output_file(output_path);
        Json prompted_result;
        prompted_output_file >> prompted_result;
        const auto& prompted = prompted_result.at("output_summary");
        check(prompted.at("masks") == Json::array({1, -1, -2, 2}) &&
                  prompted.at("iou_scores") == Json::array({0.5, 0.75}) &&
                  prompted.at("boxes") == Json::array({{0, 0, 1, 1}, {1, 0, 2, 1}}) &&
                  prompted.at("box_coordinates") == "original_image_pixels_xyxy",
              "legacy prompted segmentation retains masks, scores and boxes for comparison");
        std::filesystem::remove(prompted_bundle);

        const auto geometry_bundle = runtime_root / "benchmark_fake_geometry.bundle";
        write_bundle(geometry_bundle, "monocular_geometry");
        Json geometry_request = request;
        geometry_request["case_name"] = "fake-monocular-geometry";
        geometry_request["bundle"] = geometry_bundle.string();
        geometry_request["operation"] = "geometry";
        geometry_request["request"] = {{"image_path", legacy_image.string()}};
        {
            std::ofstream request_file(request_path);
            request_file << geometry_request << '\n';
        }
        check(std::system(command.c_str()) == 0, "monocular geometry worker process completed");
        std::ifstream geometry_output_file(output_path);
        Json geometry_result;
        geometry_output_file >> geometry_result;
        const auto& geometry = geometry_result.at("output_summary");
        check(geometry_result.at("task") == "monocular_geometry" &&
                  geometry_result.at("selected_task") == "monocular_geometry" &&
                  geometry.at("geometry_pixels") == 2 &&
                  geometry.at("point_shape") == Json::array({1, 2, 3}) &&
                  geometry.at("valid_pixels") == 1 &&
                  geometry.at("normalized_intrinsics") ==
                      Json::array({{1.0, 0.0, 0.5}, {0.0, 1.0, 0.5}, {0.0, 0.0, 1.0}}) &&
                  std::filesystem::file_size(geometry.at("points_artifact").get<std::string>()) ==
                      6 * sizeof(float) &&
                  std::filesystem::file_size(geometry.at("depth_artifact").get<std::string>()) ==
                      2 * sizeof(float) &&
                  std::filesystem::file_size(
                      geometry.at("valid_mask_artifact").get<std::string>()) == 2,
              "legacy monocular geometry retains complete metric artifacts");
        std::filesystem::remove(geometry.at("points_artifact").get<std::string>());
        std::filesystem::remove(geometry.at("depth_artifact").get<std::string>());
        std::filesystem::remove(geometry.at("valid_mask_artifact").get<std::string>());
        std::filesystem::remove(geometry_bundle);
        std::filesystem::remove(legacy_image);

        Json sdk = request;
        sdk["runtime_root"] = argv[3];
        sdk["operation"] = "generate";
        sdk["request"] = {{"prompt", "Hello"}, {"config", {{"suffix", "done"}}}};
        auto invoke = [&](bool expected_success = true) {
            {
                std::ofstream file(request_path);
                file << sdk;
            }
            const int status = std::system(command.c_str());
            check(expected_success ? status == 0 : status != 0, "SDK worker process status");
            std::ifstream file(output_path);
            Json value;
            file >> value;
            check(value.at("status") == (expected_success ? "completed" : "failed"),
                  "SDK success/failure receipt");
            return value;
        };
        const auto text_request = sdk;
        sdk = request;
        sdk["request"]["token_ids"] = {7};
        const auto rejected_ids = invoke(false);
        check(rejected_ids.at("error").get<std::string>().find("token_ids") != std::string::npos &&
                  !rejected_ids.contains("output_summary"),
              "existing forecast route rejects token input instead of silently dropping it");
        sdk = request;
        sdk["selected_task"] = "series_to_point_forecast";
        const auto rejected_selector = invoke(false);
        check(rejected_selector.at("error").get<std::string>().find("selected_task") !=
                      std::string::npos &&
                  !rejected_selector.contains("output_summary"),
              "explicit SDK Task selection cannot fall back through the existing interface");
        sdk = text_request;
        write_bundle(bundle_path, "text_generation", "text_fixture");
        sdk["expected_family"] = "text_fixture";
        sdk["expected_task"] = "text_generation";
        sdk["selected_task"] = "text_continuation";
        const auto compatible = invoke();
        check(
            compatible.at("task") == "text_generation" &&
                compatible.at("selected_task") == "text_continuation" &&
                compatible.at("output_summary").at("text") == "single:Hellodone",
            "a legacy header retains its identity while the selected SDK Task handles the prompt");
        sdk["expected_task"] = "text_continuation";
        check(invoke(false).at("error").get<std::string>().find("bundle identity mismatch") !=
                  std::string::npos,
              "the selected Task cannot override the expected physical header");
        sdk = text_request;
        for (const auto* id : {"text_continuation", "conditional_text_generation",
                               "corrupted_text_reconstruction", "text_summarization"}) {
            write_bundle(bundle_path, id, "text_fixture");
            const auto value = invoke();
            check(value.at("task") == id && value.at("observations").size() == 2,
                  "typed text route and count");
            const auto text = value.at("output_summary").at("text").get<std::string>();
            check(text.find("Hello") != std::string::npos && text.find("done") != std::string::npos,
                  "typed prompt and explicit family config reach benchmark output");
        }
        write_bundle(bundle_path, "images_text_to_text", "text_fixture");
        sdk["request"] = {{"token_ids", {7, 9}}, {"config", {{"suffix", "done"}}}};
        const auto text_secondary = invoke();
        check(text_secondary.at("task") == "images_text_to_text" &&
                  text_secondary.at("selected_task") == "text_continuation" &&
                  text_secondary.at("output_summary")
                          .at("text")
                          .get<std::string>()
                          .find("tokens:7:9") != std::string::npos,
              "multimodal-primary text-only default retains its actual text continuation binding");
        sdk["selected_task"] = "conditional_text_generation";
        const auto conditional_secondary = invoke();
        check(conditional_secondary.at("task") == "images_text_to_text" &&
                  conditional_secondary.at("selected_task") == "conditional_text_generation",
              "explicit generation selector overrides only execution, never physical identity");
        sdk["selected_task"] = "images_text_to_text";
        invoke(
            false); // The synthetic text fixture has no bound multimodal Task; never choose text.
        sdk.erase("selected_task");
        sdk["request"] = text_request.at("request");
        for (const auto* id : {"text_continuation", "conditional_text_generation"}) {
            write_bundle(bundle_path, id, "text_fixture");
            sdk["request"] = {{"prompt", "Hello"}, {"use_chat_template", false}};
            check(
                invoke().at("output_summary").at("text").get<std::string>().find("Hello") !=
                    std::string::npos,
                "the completions route can pass a raw prompt to a Task without a template option");
            sdk["request"]["use_chat_template"] = true;
            check(invoke(false).at("error").get<std::string>().find("use_chat_template") !=
                      std::string::npos,
                  "a template request still fails when the Task has no template option");
            sdk["request"] = {{"token_ids", {7, 9}}, {"config", {{"suffix", "done"}}}};
            const auto tokens = invoke().at("output_summary").at("text").get<std::string>();
            check(tokens.find("tokens:7:9done") != std::string::npos,
                  "text generation preserves typed token prefixes and family Config");
            sdk["request"]["token_ids"] = Json::array();
            check(invoke().at("output_summary").at("text").get<std::string>().find("tokensdone") !=
                      std::string::npos,
                  "empty token prefix is distinct from missing input");
            sdk["request"]["prompt"] = "";
            invoke(false);
            sdk["request"].erase("prompt");
            for (const auto& invalid_ids :
                 {Json::array({true}), Json::array({1.5}), Json::array({2147483648LL}),
                  Json::array({-2147483649LL})}) {
                sdk["request"]["token_ids"] = invalid_ids;
                invoke(false);
            }
        }
        for (const auto* id : {"text_summarization", "corrupted_text_reconstruction",
                               "unconditional_text_generation"}) {
            write_bundle(bundle_path, id, "text_fixture");
            sdk["request"] = {{"prompt", "Hello"}, {"token_ids", {7}}};
            invoke(false);
        }
        write_bundle(bundle_path, "unconditional_text_generation", "text_fixture");
        sdk["request"] = Json::object();
        const auto unconditional = invoke().at("output_summary");
        check(unconditional.at("text") == "unconditional!" &&
                  unconditional.at("token_ids") == Json::array({13}) &&
                  unconditional.at("output_tokens") == 1,
              "unconditional generation invokes the no-request Task and counts real result tokens");
        check(unconditional.at("segments").at(0).at("token_ids") == Json::array({13, 99}) &&
                  unconditional.at("segments").at(0).at("end_seconds") == 0.5,
              "text result segments are preserved independently of the actual output-token count");
        sdk["request"] = {{"config", {{"suffix", ""}}}};
        check(invoke().at("output_summary").at("text") == "unconditional",
              "unconditional generation preserves explicit empty Config");
        sdk["request"]["prompt"] = "";
        invoke(false);

        write_bundle(bundle_path, "context_question_answering", "text_fixture");
        sdk["operation"] = "answer_context";
        sdk["expected_family"] = "text_fixture";
        sdk["expected_task"] = "context_question_answering";
        sdk["request"] = {{"question", "Where?"}, {"context", "Paris."}, {"suffix", "?"}};
        const auto answered = invoke();
        check(answered.at("selected_task") == "context_question_answering" &&
                  answered.at("output_summary").at("text") == "answer:Where?|Paris.?" &&
                  answered.at("output_summary").at("output_tokens") == 1,
              "context question answering passes question, context and family Config");
        sdk["request"] = {{"question", "Where?"}};
        invoke(false);

        write_bundle(bundle_path, "protein_only", "text_fixture");
        sdk["operation"] = "generate_protein_text";
        sdk["expected_task"] = "protein_only";
        sdk["request"] = {{"amino_acids", "MKV"}, {"prompt", "Function?"}};
        check(invoke().at("output_summary").at("text") == "MKV|absent|Function?!",
              "protein text generation without a structure");
        sdk["request"]["structure_encoding"] = "foldseek-3di";
        sdk["request"]["structure_tokens"] = "###";
        const auto protein = invoke();
        check(protein.at("selected_task") == "protein_text_to_text" &&
                  protein.at("output_summary").at("text") == "MKV|foldseek-3di:###|Function?!",
              "protein text generation passes the aligned structure");
        sdk["request"].erase("structure_encoding");
        invoke(false);

        write_bundle(bundle_path, "images_text_to_text", "language_fixture");
        sdk["operation"] = "encode_decode_states";
        sdk["expected_family"] = "language_fixture";
        sdk["expected_task"] = "images_text_to_text";
        sdk["request"] = {{"source", {{"token_ids", {5, 6}}, {"attention_mask", {1, 0}}}},
                          {"decoder", {{"token_ids", {7}}}}};
        const auto states = invoke();
        const auto& state_summary = states.at("output_summary");
        check(states.at("selected_task") == "text_encoder_decoder_hidden_states" &&
                  state_summary.at("encoded_pairs") == 1 && state_summary.at("state_tokens") == 3 &&
                  state_summary.at("encoder").at("shape") == Json::array({2, 2}) &&
                  state_summary.at("encoder").at("values").at(2) == 1006.0F &&
                  state_summary.at("decoder").at("shape") == Json::array({1, 3}) &&
                  state_summary.at("decoder").at("token_ids") == Json::array({7}),
              "encoder-decoder hidden states keep both token axes and the source mask");
        sdk["request"]["decoder"] = {{"token_ids", {7}}, {"attention_mask", {1, 1}}};
        invoke(false);

        write_bundle(bundle_path, "text_translation", "text_fixture");
        sdk["operation"] = "translate";
        sdk["expected_family"] = "text_fixture";
        sdk["expected_task"] = "text_translation";
        sdk["request"] = {{"source_text", "Bonjour"}};
        auto translated = invoke();
        check(translated.at("task") == "text_translation" &&
                  translated.at("operation") == "translate" &&
                  translated.at("output_summary").at("text") ==
                      "translation:fixed-src->en:Bonjour!",
              "translation leaves absent source and target languages to the family");
        for (const auto& observation : translated.at("observations")) {
            check(observation.at("token_ids") == Json::array({14}) &&
                      observation.at("output_tokens") == 1 && observation.at("prefill_ms") == 2 &&
                      observation.at("decode_ms") == 3 &&
                      observation.at("runtime_e2e_wall_ms").get<double>() >= 0,
                  "translation preserves text tokens, family stages and Task-call timing");
        }
        const std::string source_text("Bon\0jour", 8);
        sdk["request"] = {{"source_text", source_text},
                          {"source_language", "fr"},
                          {"target_language", "de"},
                          {"config", {{"suffix", "done"}}}};
        translated = invoke();
        check(translated.at("output_summary").at("text") ==
                  "translation:fr->de:" + source_text + "done",
              "translation preserves explicit typed languages, embedded NUL and family Config");
        for (const auto* language : {"source_language", "target_language"}) {
            for (const auto& invalid : Json::array({nullptr, "", false, 3})) {
                sdk["request"] = {{"source_text", "Bonjour"}, {language, invalid}};
                check(invoke(false).at("error").get<std::string>().find("non-empty string") !=
                          std::string::npos,
                      "present invalid language is rejected instead of becoming absent");
            }
        }
        sdk["request"] = {{"source_text", "Bonjour"}, {"config", {{"target_language", "de"}}}};
        invoke(false); // Language operands cannot be smuggled into family Config.
        sdk["request"] = {{"source_text", "Bonjour"}};
        sdk["runtime_root"] = (runtime_root / "missing-runtime").string();
        sdk["expected_family"] = "other_family";
        check(invoke(false).at("error").get<std::string>().find("bundle identity mismatch") !=
                  std::string::npos,
              "wrong family is rejected before any DSO load");
        sdk["expected_family"] = "text_fixture";
        sdk["expected_task"] = "text_generation";
        check(invoke(false).at("error").get<std::string>().find("bundle identity mismatch") !=
                  std::string::npos,
              "old primary Task cache cannot stand in for a different requested Task");
        sdk.erase("expected_task");
        check(invoke(false).at("error").get<std::string>().find("requires both") !=
                  std::string::npos,
              "partial expected bundle identity is invalid");
        sdk.erase("expected_family");
        sdk["runtime_root"] = argv[3];
        sdk["operation"] = "generate";
        write_bundle(bundle_path, "text_continuation", "api_fixture");
        sdk["request"] = {{"prompt", "Hello"}};
        auto value = invoke();
        check(value.at("output_summary").at("decode_ms") == 4 &&
                  value.at("output_summary").at("prefill_ms") == 0.75,
              "worker does not invent unspecified generation controls");
        sdk["request"]["config"] = {{"max_new_tokens", 0},
                                    {"temperature", 0.0},
                                    {"emit_eos", false},
                                    {"suffix", ""},
                                    {"token_biases", Json::array({5, 0})},
                                    {"schedule", Json::array({0.25, 0.0})},
                                    {"labels", Json::array({"a", ""})}};
        value = invoke();
        check(value.at("output_summary").at("decode_ms") == 0 &&
                  value.at("output_summary").at("prefill_ms") == 0 &&
                  value.at("output_summary").at("text") == "Hello|a||5",
              "seven typed config kinds preserved");
        sdk["request"]["temperature"] = 1.0;
        invoke(false); // Flat and nested keys must not overwrite one another.
        sdk["request"] = {{"prompt", "Hello"}, {"config", {{"unknown", 1}}}};
        invoke(false);
        sdk["request"] = {{"prompt", "Hello"}, {"config", {{"temperature", "0.8"}}}};
        invoke(false);

        const auto image_path = runtime_root / "benchmark_input.ppm";
        {
            std::ofstream image(image_path, std::ios::binary);
            image << "P6\n1 1\n255\n";
            image.put('A');
            image.put('B');
            image.put('C');
        }
        write_bundle(bundle_path, "images_text_to_text", "language_fixture");
        sdk["request"] = {{"prompt", "Describe"}, {"image_path", image_path.string()}};
        for (bool include_assets : {false, true}) {
            sdk["measurement"]["asset_loading_included"] = include_assets;
            value = invoke();
            check(value.at("asset_loading_included") == include_assets &&
                      value.at("output_summary").at("text").get<std::string>().find("Describe") !=
                          std::string::npos,
                  "VLM input and asset timing policy preserved");
        }
        write_bundle(bundle_path, "images_text_to_text", "dataset_fixture");
        sdk["request"] = Json::object();
        const auto serve_inputs = runtime_root / "benchmark_serve_inputs.jsonl";
        {
            std::ofstream startup(request_path);
            startup << sdk;
            std::ofstream inputs(serve_inputs);
            inputs << Json{{"id", "text"}, {"request", {{"prompt", "Hello"}}}} << '\n'
                   << Json{{"id", "image"},
                           {"request",
                            {{"prompt", "Describe"}, {"image_path", image_path.string()}}}}
                   << '\n'
                   << Json{{"id", "text-again"}, {"request", {{"prompt", "Again"}}}} << '\n';
        }
        const auto serve_command =
            shell_quote(argv[1]) + " --serve " + shell_quote(request_path.string()) + " < " +
            shell_quote(serve_inputs.string()) + " > " + shell_quote(output_path.string());
        check(std::system(serve_command.c_str()) == 0, "mixed-modality serving completed");
        {
            std::ifstream replies(output_path);
            Json message;
            replies >> message;
            check(message.at("event") == "ready", "mixed-modality session opened");
            for (const auto& [id, expected] :
                 {std::tuple{"text", "Hello"}, std::tuple{"image", "image received"},
                  std::tuple{"text-again", "Again"}}) {
                replies >> message;
                check(message.at("id") == id && message.at("ok").get<bool>() &&
                          message.at("observation").at("text").get<std::string>().find(expected) !=
                              std::string::npos,
                      "persistent generate dispatch follows the request's modality");
            }
        }
        std::filesystem::remove(serve_inputs);
        std::filesystem::remove(image_path);

        sdk["operation"] = "rank_structured";
        auto feature = [&](const char* name, const char* type, Json shape, const auto& data) {
            const auto path = runtime_root / (std::string("benchmark_rank_") + name);
            std::ofstream file(path, std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file.write(reinterpret_cast<const char*>(data.data()),
                       static_cast<std::streamsize>(data.size() * sizeof(data[0])));
            return Json{
                {"name", name}, {"type", type}, {"shape", shape}, {"values_path", path.string()}};
        };
        const auto features = Json::array(
            {feature("continuous", "float32", {2, 2}, std::vector<float>{1, 2, 3, 4}),
             feature("counts", "int32", {2}, std::vector<std::int32_t>{1, 2}),
             feature("times", "int64", {2}, std::vector<std::int64_t>{1LL << 40, 2LL << 40})});
        sdk["request"] = {{"features", features}};
        write_bundle(bundle_path, "structured_ranking", "ranking_fixture");
        value = invoke();
        const auto& ranking = value.at("output_summary");
        const auto& logits = ranking.at("outputs").at(0);
        check(ranking.at("ranked_batches") == 1 && ranking.at("outputs").size() == 1 &&
                  logits.at("name") == "logits" && logits.at("type") == "float32" &&
                  logits.at("score_kind") == 1 && logits.at("shape") == Json::array({2, 2}) &&
                  logits.at("values") == Json::array({3, 4, 7, 8}) &&
                  ranking.at("shape") == logits.at("shape") &&
                  ranking.at("values") == logits.at("values"),
              "ranking vector graders receive the complete named score tensor");
        write_bundle(bundle_path, "mixed", "ranking_fixture");
        const auto mixed = invoke().at("output_summary");
        check(mixed.at("outputs").size() == 2 && mixed.at("outputs").at(0) == logits &&
                  mixed.at("outputs").at(1).at("values") == Json::array({1LL << 40, -1}) &&
                  !mixed.contains("values") && !mixed.contains("shape"),
              "mixed ranking outputs are never reduced to one grading vector");
        for (const auto& input : features)
            std::filesystem::remove(input.at("values_path").get<std::string>());

        write_bundle(bundle_path, "series_to_regression_distribution", "numeric_fixture");
        sdk["operation"] = "regress";
        sdk["request"] = {{"past_values", {1.0, nullptr, 3.0, 4.0}},
                          {"shape", {2, 2}},
                          {"observed_mask", {1, 0, 1, 1}}};
        for (const auto* distribution : {"normal", "student_t", "negative_binomial"}) {
            sdk["request"]["config"] = {{"distribution", distribution}};
            value = invoke();
            const auto& output = value.at("output_summary");
            const auto parameter_count = std::string(distribution) == "student_t" ? 3 : 2;
            check(output.at("distribution") == distribution && output.at("target_count") == 2 &&
                      output.at("axes") == Json::array({"target"}) &&
                      output.at("regression_targets") == 2 &&
                      output.at("parameter_elements") == parameter_count * 2 &&
                      output.at("parameters").size() == static_cast<std::size_t>(parameter_count) &&
                      output.at("target_names").empty() && output.at("target_units").empty() &&
                      !output.contains("forecast_elements") && !output.contains("horizon_steps"),
                  "regression distribution remains named per-target parameters without invented "
                  "forecast axes");
            const auto& first = output.at("parameters").at(0);
            if (std::string(distribution) == "normal")
                check(first.at("name") == "scale" && first.at("values") == Json::array({0.5, 1.0}),
                      "normal parameter order and raw scale values preserved");
            else if (std::string(distribution) == "student_t")
                check(first.at("name") == "degrees_of_freedom" &&
                          first.at("values") == Json::array({3, 4}),
                      "Student-t degrees of freedom are not dropped");
            else
                check(first.at("name") == "total_count" &&
                          output.at("parameters").at(1).at("values") == Json::array({-1, 1}),
                      "negative-binomial logits are not normalized");
        }
        sdk["request"]["observed_mask"] = {1, 1, 1, 1};
        invoke(false); // Null history must be explicitly masked out.
        sdk["request"]["observed_mask"] = {1, 0, 1, 1};
        sdk["request"]["shape"] = {3, 2};
        invoke(false);
        sdk["request"]["shape"] = {2, 2};
        sdk["request"]["config"] = {{"distribution", "unknown"}};
        invoke(false);

        std::vector<std::filesystem::path> latent_files;
        auto floats = [&](const char* name, std::initializer_list<float> values) {
            const auto path = runtime_root / name;
            std::ofstream file(path, std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file.write(reinterpret_cast<const char*>(values.begin()),
                       static_cast<std::streamsize>(values.size() * sizeof(float)));
            file.close();
            latent_files.push_back(path);
            return path.string();
        };
        const auto condition = floats("benchmark_condition.f32", {1, 2, 3, 4});
        const auto mask = floats("benchmark_condition_mask.f32", {1, 0.5F});
        const auto initial = floats("benchmark_initial.f32", {9, 8, 7, 6});
        const auto noise = floats("benchmark_noise.f32", {10, 11, 12, 13, 14, 15, 16, 17});
        const auto steps = floats("benchmark_steps.f32", {0, 0.25F, 0.75F, 1});
        const auto branch = floats("benchmark_branch.f32", {1, 2, 9, 8, 3, 4, 7, 6});
        const auto denoise_trunk = floats("benchmark_denoise_trunk.f32", {0.25F, 3, 0});
        const auto logits_trunk = floats("benchmark_logits_trunk.f32", {0.25F, 3, 0.8F});
        write_bundle(bundle_path, "latent_conditioned_text_generation", "numeric_fixture");
        sdk["operation"] = "generate";
        const Json conditioned{{"condition_latents_path", condition}, {"condition_mask_path", mask},
                               {"initial_latents_path", initial},     {"sde_noises_path", noise},
                               {"sampling_steps_path", steps},        {"prompt", "kept"}};
        for (const bool include_assets : {false, true}) {
            sdk["measurement"]["asset_loading_included"] = include_assets;
            sdk["request"] = conditioned;
            value = invoke();
            check(value.at("output_summary").at("text") == "conditioned" &&
                      value.at("output_summary").at("token_ids") ==
                          Json::array({1, 50, 9, 17, 25, 4}) &&
                      value.at("output_summary").at("output_tokens") == 6 &&
                      value.at("asset_loading_included") == include_assets,
                  "condition, float mask, initial state, SDE noise, schedule and prompt reach one "
                  "typed generation call");
        }
        sdk["request"]["config"] = {{"sampling_steps", {0.0, 0.5, 1.0}}};
        invoke(false); // The raw schedule cannot overwrite a declared Config entry.
        sdk["request"] = conditioned;
        sdk["request"].erase("condition_mask_path");
        invoke(false);
        sdk["request"] = {{"condition_latents_path", condition}, {"condition_mask_path", mask}};
        check(
            invoke().at("output_summary").at("token_ids") == Json::array({1, 50, -1, -1, 50, 0}),
            "missing optional replay operands retain family initialization and schedule defaults");

        write_bundle(bundle_path, "latent_replay_to_text", "numeric_fixture");
        sdk["request"] = {{"initial_latents_path", initial}};
        value = invoke();
        check(value.at("output_summary").at("text") == "|replayed" &&
                  value.at("output_summary").at("token_ids") == Json::array({9, -1, 50}),
              "initial-only replay does not invent prompt, noise or schedule");
        sdk["request"] = {
            {"sde_noises_path", noise}, {"sampling_steps_path", steps}, {"prompt", "kept"}};
        check(invoke().at("output_summary").at("token_ids") == Json::array({-1, 17, 25}),
              "SDE-only replay passes through without synthesizing initial latents");
        sdk["request"].erase("sampling_steps_path");
        invoke(false); // Family validates SDE count against its resolved schedule.
        sdk["request"] = {{"prompt", "kept"}};
        invoke(false);
        sdk["request"] = conditioned;
        invoke(false); // Conditioned input cannot silently select another Task.

        for (const bool decoder : {false, true}) {
            write_bundle(bundle_path, decoder ? "latent_to_token_logits" : "latent_denoising_step",
                         "numeric_fixture");
            sdk["operation"] = decoder ? "decode_logits" : "denoise";
            const auto& trunk = decoder ? logits_trunk : denoise_trunk;
            for (const bool include_assets : {false, true}) {
                sdk["measurement"]["asset_loading_included"] = include_assets;
                sdk["request"] = {{"branch_path", branch}, {"trunk_path", trunk}};
                value = invoke();
                const auto& output = value.at("output_summary");
                check(output.at("shape") == (decoder ? Json::array({2, 3}) : Json::array({2, 2})) &&
                          output.at("values").at(0) == 12.25 && !output.contains("output_tokens") &&
                          output.at(decoder ? "logit_elements" : "latent_elements") ==
                              (decoder ? 6 : 4),
                      "native-packed latent call preserves guidance and output width without "
                      "inventing token counts");
                if (decoder)
                    check(output.at("vocabulary_id") == "fixture-vocabulary" &&
                              output.at("axes") == Json::array({"position", "vocabulary_id"}),
                          "decoder logits retain vocabulary identity and axes");
            }
            sdk["request"] = {{"latents_path", condition},
                              {"shape", {2, 2}},
                              {"self_condition_path", initial},
                              {"timestep", 0.25},
                              {"config", {{"self_cond_cfg_scale", 3.0}}}};
            check(invoke().at("output_summary").at("values").at(0) == 12.25,
                  "logical latents with separate self-condition match native-packed call");
            sdk["request"]["shape"] = {3, 2};
            invoke(false);
            sdk["request"] = {{"branch_path", branch},
                              {"trunk_path", decoder ? denoise_trunk : logits_trunk}};
            invoke(false);
            sdk["request"] = {{"branch_path", branch},
                              {"trunk_path", trunk},
                              {"config", {{"self_cond_cfg_scale", 3.0}}}};
            invoke(false); // Raw guidance cannot overwrite explicit Config.
            sdk["request"] = {
                {"branch_path", branch}, {"trunk_path", trunk}, {"self_condition_path", initial}};
            invoke(false);
        }
        for (const auto& path : latent_files)
            std::filesystem::remove(path);

        sdk["operation"] = "solve";
        sdk["request"] = {{"past_values", {1.0F, 2.0F, 3.0F}}, {"frequency", 2}};
        for (const auto* id : {"series_to_point_forecast", "series_to_quantile_forecast",
                               "series_to_point_and_quantile_forecast"}) {
            write_bundle(bundle_path, id, "numeric_fixture");
            value = invoke();
            const auto& item = value.at("output_summary");
            check(item.at("windows") == 1 && item.at("forecast_elements").get<int>() > 0,
                  "one forecast request remains one window");
            if (std::string(id) == "series_to_point_forecast")
                check(item.at("shape") == Json::array({2, 1}) && item.at("values").at(0) == 201,
                      "point output preserves horizon/channel axes and explicit frequency");
            else if (std::string(id) == "series_to_quantile_forecast")
                check(item.at("shape") == Json::array({2, 2, 1}) &&
                          item.at("quantile_levels") == Json::array({0.1, 0.9}),
                      "quantile axis is not a batch");
            else
                check(item.contains("point") && item.contains("quantiles"),
                      "joint forecast keeps both outputs");
        }
        sdk["request"]["observed_mask"] = {1, 2, 0};
        invoke(false);
        sdk["request"].erase("observed_mask");
        sdk["request"]["shape"] = {3, 1};
        value = invoke();
        check(value.at("output_summary").at("point").at("shape") == Json::array({2, 1}),
              "scalar typed history shape is an operand, not a config key");
        const auto scalar_request = sdk["request"];
        const auto scalar_measurement = sdk["measurement"];
        sdk["request"] = {{"past_values", {1.0, 2.0, 3.0, 4.0}}, {"shape", {2, 2}}};
        value = invoke();
        check(
            value.at("output_summary").at("point").at("shape") == Json::array({2, 2}),
            "explicit scalar channel axis is consumed instead of silently treating input as flat");
        sdk["request"]["shape"] = {3, 2};
        invoke(false);
        const Json batch_request = {{"items", Json::array({{{"past_values", {1.0, 2.0, 3.0}},
                                                            {"shape", {3, 1}},
                                                            {"observed_mask", {1, 1, 1}}},
                                                           {{"past_values", {8.0, 9.0}},
                                                            {"shape", {2, 1}},
                                                            {"config", {{"frequency", 2}}}}})}};
        sdk["measurement"]["warmup"] = 0;
        sdk["measurement"]["iterations"] = 1;
        for (const std::string id :
             {"batch_series_to_point_forecast", "batch_series_to_quantile_forecast",
              "batch_series_to_point_and_quantile_forecast"}) {
            write_bundle(bundle_path, id, "numeric_fixture");
            sdk["request"] = batch_request;
            value = invoke();
            const auto& output = value.at("output_summary");
            check(value.at("observations").size() == 1 && output.at("windows") == 2 &&
                      output.at("items").size() == 2,
                  "native forecast batch uses one invocation and keeps two ordered results");
            for (size_t i = 0; i < 2; ++i) {
                const auto& item = output.at("items").at(i);
                const bool joint = id == "batch_series_to_point_and_quantile_forecast";
                const auto& point = joint ? item.at("point") : item;
                const auto& quantile = joint ? item.at("quantiles") : item;
                const float base = i == 0 ? 1001 : 1208;
                const auto& axes = joint ? point : item;
                check(axes.at("horizon_steps") == Json::array({1, 3}) &&
                          axes.at("channel_names").empty() && axes.at("channel_units").empty(),
                      "batch forecast keeps real horizon steps and unspecified channel metadata");
                if (id != "batch_series_to_quantile_forecast")
                    check(point.at("shape") == Json::array({2, 1}) &&
                              point.at("values").at(0) == base,
                          "batch point result preserves per-item values and family frequency");
                if (id != "batch_series_to_point_forecast")
                    check(quantile.at("shape") == Json::array({3, 2, 1}) &&
                              quantile.at("quantile_levels") == Json::array({0.1, 0.5, 0.9}) &&
                              quantile.at("values").at(2) == base + 5,
                          "batch quantiles retain Q,H,C and do not replace the independent point");
            }
        }
        sdk["request"]["items"][0]["past_values"][0] = nullptr;
        sdk["request"]["items"][0]["observed_mask"][0] = 0;
        value = invoke();
        check(value.at("output_summary").at("items").at(0).at("point").at("values").at(0) == 990,
              "masked missing input crosses JSON without becoming an observed zero");
        sdk["request"]["items"][1]["config"]["frequency"] = 0.5;
        value = invoke(false);
        check(value.at("error").get<std::string>().find("batch item[1]") != std::string::npos &&
                  !value.contains("output_summary") && !value.contains("observations"),
              "later item config failure identifies the item and returns no successful output");
        sdk["request"] = batch_request;
        write_bundle(bundle_path, "series_to_point_forecast", "numeric_fixture");
        invoke(false);
        sdk["request"] = scalar_request;
        sdk["measurement"] = scalar_measurement;
        write_bundle(bundle_path, "series_to_point_and_quantile_forecast", "numeric_fixture");
        if (std::filesystem::exists("/dev/full")) {
            sdk["request"].erase("observed_mask");
            {
                std::ofstream file(request_path);
                file << sdk;
            }
            const auto failed_write = shell_quote(argv[1]) + " --request " +
                                      shell_quote(request_path.string()) + " --output /dev/full";
            check(std::system(failed_write.c_str()) != 0,
                  "output flush failure cannot report success");
        }
    } catch (const std::exception& error) {
        std::cerr << "FAIL: " << error.what() << '\n';
        ++failures;
    }

    std::filesystem::remove(bundle_path);
    std::filesystem::remove(request_path);
    std::filesystem::remove(output_path);
    std::cerr << (failures == 0 ? "ALL PASSED\n" : "SOME FAILED\n");
    return failures;
}
