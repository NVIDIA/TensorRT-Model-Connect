/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cli/io.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

namespace {
using Json = nlohmann::json;
int failures = 0;
void check(bool ok, const char* message) {
    if (!ok) {
        std::cerr << "FAIL: " << message << '\n';
        ++failures;
    }
}
std::string quote(const std::string& value) {
    std::string output{"'"};
    for (char c : value)
        output += c == '\'' ? "'\\''" : std::string(1, c);
    return output + "'";
}
void bundle(const std::filesystem::path& path, const std::string& task, const std::string& family) {
    const auto header = Json{
        {"format", 1},
        {"family", family},
        {"task", task},
        {"backend", "fake"},
        {"sections",
         Json::object()}}.dump();
    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output.write("BUNDLE\x01\x00", 8);
    for (unsigned shift = 0; shift < 64; shift += 8)
        output.put(static_cast<char>((static_cast<std::uint64_t>(header.size()) >> shift) & 255U));
    output << header;
}
void image(const std::filesystem::path& path, int width, unsigned char red, int height = 1) {
    std::ofstream output(path, std::ios::binary);
    output.exceptions(std::ios::failbit | std::ios::badbit);
    output << "P6\n" << width << ' ' << height << "\n255\n";
    for (int i = 0; i < width * height; ++i) {
        output.put(static_cast<char>(red));
        output.put(0);
        output.put(0);
    }
}

void image_artifacts(const std::string& worker, const std::filesystem::path& runtime) {
    const auto directory = runtime / "benchmark_media_artifacts";
    std::filesystem::create_directories(directory);
    const auto source = directory / "source.ppm";
    const auto second_source = directory / "second-source.ppm";
    image(source, 1, 255);
    image(second_source, 1, 0);
    for (const std::string task :
         {"text_to_image", "images_text_to_image_edit", "batch_text_to_image", "text_to_video"}) {
        const bool video = task == "text_to_video", batch = task == "batch_text_to_image";
        const bool edit = task == "images_text_to_image_edit";
        const auto model = directory / (task + ".bundle");
        bundle(model, task, video ? "video_fixture" : "image_fixture");
        Json input{{"prompt", "Hello"}};
        if (edit)
            input["image_paths"] = {source.string(), second_source.string()};
        if (batch) {
            input["prompt"] = {"first", "benchmark-wide"};
            input["seeds"] = {0, 17};
            input["item_configs"] = Json::array({Json::object(), Json{{"level", 0.5}}});
        }
        const std::vector<std::vector<float>> expected =
            video ? std::vector<std::vector<float>>{{0.01F, 0.05F, 0},
                                                    {0.01F, 0.05F, 0.1F},
                                                    {0.01F, 0.05F, 0.2F}}
            : batch
                ? std::vector<std::vector<float>>{{0.25F, 0, 0},
                                                  {0.5F, 1.0F / 32, 17.0F / 255, 0.5F, 0.5F, 0.5F}}
            : edit ? std::vector<std::vector<float>>{{0.25F, 1, 0}}
                   : std::vector<std::vector<float>>{{0.25F, 5.0F / 32, 0.125F}};
        for (const bool include_assets : {false, true}) {
            const auto label = task + (include_assets ? "-assets" : "-cached");
            const auto request_path = directory / (label + ".request.json");
            const auto output_path = directory / (label + ".json");
            const Json request{
                {"schema_version", 2},
                {"case_name", label},
                {"bundle", model.string()},
                {"runtime_root", runtime.string()},
                {"operation", "generate_image"},
                {"request", input},
                {"measurement",
                 {{"warmup", 1}, {"iterations", 2}, {"asset_loading_included", include_assets}}}};
            {
                std::ofstream file(request_path);
                file << request;
            }
            const auto command = quote(worker) + " --request " + quote(request_path.string()) +
                                 " --output " + quote(output_path.string());
            check(std::system(command.c_str()) == 0, "media artifact worker completes");
            std::ifstream file(output_path);
            Json result;
            file >> result;
            check(result.at("status") == "completed" && result.at("observations").size() == 2 &&
                      result.at("observation_serialization_included") == false,
                  "media artifacts preserve measured call count and untimed serialization");
            const char* field = video ? "frame_artifacts" : "image_artifacts";
            for (std::size_t iteration = 0; iteration < 2; ++iteration) {
                const auto& observation = result.at("observations").at(iteration);
                check(observation.contains(field), "measured images or frames retain actual files");
                if (!observation.contains(field))
                    continue;
                check(observation.at(field).size() == expected.size(),
                      "all output images/frames are retained");
                for (std::size_t index = 0; index < expected.size(); ++index) {
                    const auto relative = observation.at(field).at(index).get<std::string>();
                    check(relative == label + ".image." + std::to_string(iteration + 1) + "." +
                                          std::to_string(index) + ".png",
                          "media paths are portable and distinct by iteration and image/frame");
                    const auto golden = directory / "expected.png";
                    trtmc::cli::io::save_png(golden.string(), expected[index],
                                             batch && index == 1 ? 2 : 1, 1, 3);
                    auto bytes = [](const auto& path) {
                        std::ifstream file(path, std::ios::binary);
                        return std::string(std::istreambuf_iterator<char>(file), {});
                    };
                    check(bytes(directory / relative) == bytes(golden),
                          "every PNG byte matches encoding of the complete original output pixels");
                    std::filesystem::remove(golden);
                }
                if (edit) {
                    check(observation.contains("input_image_artifacts"),
                          "image edit retains actual input image");
                    if (observation.contains("input_image_artifacts")) {
                        check(observation.at("input_image_artifacts").size() == 2,
                              "all consumed edit images are retained in input order");
                        for (std::size_t index = 0; index < 2; ++index) {
                            const auto input_image = trtmc::cli::io::read_image(
                                (directory / observation.at("input_image_artifacts")
                                                 .at(index)
                                                 .get<std::string>())
                                    .string());
                            check(input_image.width == 1 && input_image.height == 1 &&
                                      input_image.pixels ==
                                          std::vector<float>({index ? 0.0F : 1.0F, 0, 0}),
                                  "input preview is the exact RGB image passed to the task");
                        }
                    }
                }
            }
            check(result.at("output_summary").contains(field),
                  "summary references final generated media");
            if (result.at("output_summary").contains(field))
                check(
                    result.at("output_summary").at(field) ==
                        result.at("observations").back().at(field),
                    "summary refers to the final measurement without producing another frame set");
            std::vector<std::filesystem::path> produced;
            for (const auto& entry : std::filesystem::directory_iterator(directory))
                if (entry.path().filename().string().rfind(label + ".", 0) == 0 &&
                    entry.path().extension() == ".png")
                    produced.push_back(entry.path());
            check(produced.size() == 2 * (expected.size() + (edit ? 2 : 0)),
                  "only measured outputs and consumed images create PNG files");
            for (const auto& path : produced)
                std::filesystem::remove(path);
            std::filesystem::remove(request_path);
            std::filesystem::remove(output_path);
        }
        std::filesystem::remove(model);
    }
    std::filesystem::remove(source);
    std::filesystem::remove(second_source);
    std::filesystem::remove(directory);
}
void unknown_logits_identity(const std::string& worker, const std::filesystem::path& runtime) {
    const auto directory = runtime / "benchmark-local-vocabulary";
    std::filesystem::create_directories(directory);
    const auto model = directory / "model.bundle";
    const auto latents = directory / "latents.f32";
    const auto input = directory / "request.json";
    const auto output = directory / "result.json";
    {
        const float values[] = {1, 2, 3, 4};
        std::ofstream file(latents, std::ios::binary);
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.write(reinterpret_cast<const char*>(values), sizeof(values));
    }
    const auto command = quote(worker) + " --request " + quote(input.string()) + " --output " +
                         quote(output.string());
    for (const bool assets : {false, true}) {
        bundle(model, "latent_logits_unknown", "numeric_fixture");
        Json request{{"schema_version", 2},
                     {"case_name", "local-vocabulary"},
                     {"bundle", model.string()},
                     {"runtime_root", runtime.string()},
                     {"operation", "decode_logits"},
                     {"selected_task", "latent_to_token_logits"},
                     {"request",
                      {{"latents_path", latents.string()}, {"shape", {2, 2}}, {"timestep", 0.25}}},
                     {"measurement",
                      {{"warmup", 1}, {"iterations", 2}, {"asset_loading_included", assets}}}};
        {
            std::ofstream file(input);
            file << request;
        }
        const int status = std::system(command.c_str());
        check(status == 0, "benchmark accepts actual logits with unknown vocabulary identity");
        Json result;
        std::ifstream(output) >> result;
        if (status == 0) {
            check(result.at("observations").size() == 2,
                  "local-vocabulary benchmark preserves both measured calls");
            auto complete = [&](const Json& value) {
                check(value.at("vocabulary_id") == "" && value.at("shape") == Json::array({2, 3}) &&
                          value.at("axes") == Json::array({"position", "vocabulary_id"}) &&
                          value.at("values") == Json::array({1.25, 0, 0, 0, 0, 0}) &&
                          value.at("logit_elements") == 6,
                      "benchmark retains every model-local logit and its exact axes");
            };
            for (const auto& value : result.at("observations"))
                complete(value);
            complete(result.at("output_summary"));
        }
    }
    bundle(model, "latent_logits_unknown_bad_shape", "numeric_fixture");
    const int bad_status = std::system(command.c_str());
    Json malformed;
    std::ifstream(output) >> malformed;
    check(bad_status != 0 && malformed.at("status") == "failed" &&
              !malformed.contains("output_summary"),
          "unknown vocabulary does not admit malformed benchmark logits");
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "usage: test_benchmark_remaining_e2e WORKER SDK_RUNTIME_ROOT\n";
        return 2;
    }
    try {
        const std::filesystem::path runtime(argv[2]);
        image_artifacts(argv[1], runtime);
        const auto model = runtime / "benchmark_remaining.bundle";
        const auto input = runtime / "benchmark_remaining_request.json";
        const auto output = runtime / "benchmark_remaining_result.json";
        auto artifact = output;
        artifact.replace_extension(".disparity.f32");
        const auto left = runtime / "benchmark_remaining_left.ppm";
        const auto right = runtime / "benchmark_remaining_right.ppm";
        image(left, 2, 255);
        image(right, 2, 0);
        Json request{
            {"schema_version", 2},
            {"case_name", "remaining-sdk"},
            {"bundle", model.string()},
            {"runtime_root", runtime.string()},
            {"operation", "disparity"},
            {"request", {{"left_image_path", left.string()}, {"right_image_path", right.string()}}},
            {"measurement",
             {{"warmup", 1}, {"iterations", 2}, {"timing_scope", "public_task_call_wall"}}}};
        const auto command = quote(argv[1]) + " --request " + quote(input.string()) + " --output " +
                             quote(output.string());
        auto run = [&](bool success = true) {
            {
                std::ofstream file(input);
                file << request;
            }
            const int status = std::system(command.c_str());
            check(success ? status == 0 : status != 0, "worker process status");
            std::ifstream file(output);
            Json result;
            file >> result;
            check(result.at("status") == (success ? "completed" : "failed"), "receipt status");
            if (!success)
                check(!result.contains("observations"), "failure has no completed observations");
            return result;
        };
        bundle(model, "stereo_images_to_disparity", "perception_fixture");
        for (bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto result = run();
            const auto& summary = result.at("output_summary");
            check(result.at("observations").size() == 2 &&
                      result.at("observation_serialization_included") == false &&
                      summary.at("disparity_pixels") == 2 && summary.at("height") == 1 &&
                      summary.at("width") == 2 && summary.at("element_count") == 2 &&
                      summary.at("units") == "pixels" &&
                      summary.at("convention") == "x_left_minus_x_right",
                  "stereo metadata, call count and timing boundary preserved");
            std::ifstream file(artifact, std::ios::binary);
            float values[2]{};
            file.read(reinterpret_cast<char*>(values), sizeof(values));
            check(file.good() && values[0] == 1 && values[1] == 1 &&
                      std::filesystem::file_size(artifact) == sizeof(values),
                  "final actual disparity map written exactly once as F32");
        }
        if (std::filesystem::exists("/dev/full")) {
            std::filesystem::remove(artifact);
            std::filesystem::create_symlink("/dev/full", artifact);
            run(false);
            std::filesystem::remove(artifact);
        }
        std::filesystem::create_directory(artifact);
        run(false);
        std::filesystem::remove(artifact);
        request["request"]["config"] = {{"unknown", 1}};
        run(false);
        request["request"].erase("config");
        image(right, 1, 0);
        run(false);
        image(right, 2, 0);
        auto select = [&](const char* task, const char* family, const char* operation, Json args) {
            bundle(model, task, family);
            request["operation"] = operation;
            request["request"] = std::move(args);
        };
        select("document_tokens_to_token_and_pooled_features", "features_fixture",
               "encode_document_tokens",
               {{"token_ids", {8, 9}},
                {"boxes", {{0, 0, 0, 0}, {0.25, 0, 0.5, 1}}},
                {"attention_mask", {1, 0}},
                {"token_type_ids", {0, 1}}});
        const auto layout = run();
        check(layout.at("observations").size() == 2 &&
                  layout.at("observations")[0].at("encoded_documents") == 1 &&
                  !layout.at("observations")[0].contains("values") &&
                  !layout.at("observations")[1].contains("pooled_features") &&
                  layout.at("output_summary").at("shape") == Json::array({2, 4}) &&
                  layout.at("output_summary").at("values") ==
                      Json::array({8, 0, 1, 0, 9, 0.25, 0, 1}) &&
                  layout.at("output_summary").at("pooled_features") == Json::array({1.5, -2}),
              "document-token benchmark preserves both vectors in its final summary");
        select("text_to_head_scores", "features_fixture", "head_scores",
               {{"token_ids", {7, 8}}, {"config", {{"scale", 2.0}}}});
        auto head = run();
        const auto& head_output = head.at("output_summary");
        check(head.at("observations").size() == 2 &&
                  head.at("observation_serialization_included") == false &&
                  head_output.at("values") == Json::array({-4, 2, 6, -8}) &&
                  head_output.at("shape") == Json::array({1, 2, 2}) &&
                  head_output.at("score_kind") == "logit" &&
                  head_output.at("head_score_values") == 4 &&
                  !head_output.contains("embedding_vectors") && !head_output.contains("tokens"),
              "head score benchmark measures the public call and retains typed raw values/shape");
        request["request"] = {{"prompt", "abc"}, {"config", {{"representation", "unit"}}}};
        bundle(model, "text_query_documents_to_relevance", "features_fixture");
        head = run();
        check(head.at("task") == "text_query_documents_to_relevance" &&
                  head.at("selected_task") == "text_to_head_scores",
              "implicit unique head-score operation records the actual secondary Task");
        check(head.at("output_summary").at("score_kind") == "unbounded" &&
                  head.at("output_summary").at("shape") == Json::array({2}) &&
                  head.at("output_summary").at("normalization") == "l2",
              "secondary head-score binding is callable and preserves family-transformed metadata");
        request["request"]["token_ids"] = {1};
        run(false);
        request["request"] = {{"token_ids", {2147483648LL}}};
        run(false);
        request["request"] = {{"prompt", "x"}, {"config", {{"representation", "unknown"}}}};
        run(false);
        request["request"] = {{"prompt", "abc"}};
        request["selected_task"] = "text_to_pooled_features";
        check(run(false).at("error").get<std::string>().find(
                  "operation cannot execute selected Task") != std::string::npos,
              "a unique head-score operation never ignores an explicit different bound Task");
        request["selected_task"] = "text_to_head_scores";
        check(run().at("selected_task") == "text_to_head_scores",
              "explicit secondary head-score selection also succeeds");
        request.erase("selected_task");

        // 8-bit document images, for relevance runtimes that take only uint8 RGB (ColPali).
        select("text_image_to_relevance", "features_fixture", "relevance",
               {{"image_path", left.string()}, {"queries", {"ab"}}});
        const auto float_scores = run().at("output_summary").at("scores");
        request["request"]["image_format"] = "uint8";
        const auto relevance_assets = request["measurement"]["asset_loading_included"];
        for (bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            check(run().at("output_summary").at("scores") == float_scores,
                  "uint8 relevance documents carry the same pixels as float32 ones");
        }
        request["measurement"]["asset_loading_included"] = relevance_assets;
        request["request"]["image_format"] = "uint16";
        run(false);

        select("text_to_embedding", "features_fixture", "encode", {{"token_ids", {77, 88}}});
        request["expected_family"] = "features_fixture";
        request["expected_task"] = "text_to_embedding";
        request["selected_task"] = "text_to_token_features";
        auto selected = run();
        check(selected.at("task") == "text_to_embedding" &&
                  selected.at("selected_task") == "text_to_token_features" &&
                  selected.at("output_summary").at("feature_kind") == "token" &&
                  selected.at("output_summary").at("tokens")[0].at("token_id") == 77,
              "one physical embedding bundle can explicitly execute token features");
        request["selected_task"] = "text_to_pooled_features";
        selected = run();
        check(selected.at("task") == "text_to_embedding" &&
                  selected.at("selected_task") == "text_to_pooled_features" &&
                  selected.at("output_summary").at("feature_kind") == "pooled",
              "same primary and operation can explicitly execute a different bound Task");
        request["expected_task"] = "text_to_pooled_features";
        check(run(false).at("error").get<std::string>().find("bundle identity mismatch") !=
                  std::string::npos,
              "selected Task never replaces physical bundle identity validation");
        request["expected_task"] = "text_to_embedding";
        request["selected_task"] = "text_to_embedding";
        run(false); // Explicit embedding cannot take the implicit encode -> pooled alias.
        for (const auto& invalid : {Json("not_a_task"), Json("image_to_metric_geometry"), Json(""),
                                    Json(7), Json(nullptr)}) {
            request["selected_task"] = invalid;
            run(false);
        }
        request.erase("selected_task");
        selected = run();
        check(selected.at("selected_task") == "text_to_pooled_features" &&
                  selected.at("output_summary").at("feature_kind") == "pooled",
              "existing implicit embedding encode alias remains unchanged");
        request.erase("expected_family");
        request.erase("expected_task");
        const auto tracking_frame = runtime / "benchmark_tracking_frame.ppm";
        image(tracking_frame, 3, 128, 2);
        const Json tracking_input{
            {"frame_paths", std::vector<std::string>(5, tracking_frame.string())},
            {"timestamps_seconds", {0.0, 0.2, 0.5, 0.7, 1.0}}};
        select("frames_to_detected_mask_tracks", "tracking_fixture", "track_masks", tracking_input);
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto value = run().at("output_summary");
            const auto& first = value.at("frames").at(0);
            check(value.at("tracked_frames") == 5 && value.at("mask_elements") == 30 &&
                      first.at("masks") == Json::array({1, 1, 1, 1, 1, 1}) &&
                      first.at("object_ids") == Json::array({7}) &&
                      first.at("class_ids") == Json::array({2}) &&
                      first.at("source_memory") == "host" &&
                      first.at("mask_element_type") == "uint8" &&
                      value.at("frames").at(2).at("timestamp_seconds") == 0.5 &&
                      value.at("initial_detections").at(0).at("prompt_box") ==
                          Json::array({0, 0, 3, 2}),
                  "tracking preserves all host mask pixels, identities, initial detections and "
                  "explicit timestamps");
        }
        request["request"]["device_masks"] = true;
        check(run(false).at("error").get<std::string>().find("CUDA mask") != std::string::npos,
              "CPU fixture CUDA placeholders are rejected by real pointer validation, never copied "
              "as host memory");
        request["request"] = tracking_input;
        request["request"]["frame_paths"].erase(4);
        request["request"].erase("timestamps_seconds");
        run(false);
        select("single_create", "tracking_fixture", "track_masks", tracking_input);
        request["selected_task"] = "frames_to_detected_mask_tracks";
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto measured = run();
            check(measured.at("asset_loading_included") == include_assets &&
                      measured.at("observations").size() == 2 &&
                      measured.at("observation_serialization_included") == false,
                  "single-create detector retains both measured calls after warmup in either "
                  "asset-loading mode");
            for (std::size_t iteration = 0; iteration < 2; ++iteration) {
                const auto& observation = measured.at("observations").at(iteration);
                check(observation.at("tracked_frames") == 5 &&
                          observation.at("mask_elements") == 30 &&
                          observation.at("frames").size() == 5 &&
                          observation.at("device_copy_included") == false &&
                          observation.at("lifecycle_scope") ==
                              "reused_session_segment_snapshot_create_close_excluded" &&
                          observation.at("initial_detections") ==
                              Json::array({{{"frame_index", 0},
                                            {"object_id", 7},
                                            {"class_id", 2},
                                            {"score", 0.75},
                                            {"prompt_box", {0, 0, 3, 2}}}}),
                      "detector observations retain complete clips and detections with session "
                      "setup and teardown outside timing");
                for (std::size_t frame_index = 0; frame_index < 5; ++frame_index) {
                    const auto& frame = observation.at("frames").at(frame_index);
                    check(frame.at("frame_index") == frame_index && frame.at("height") == 2 &&
                              frame.at("width") == 3 &&
                              frame.at("timestamp_seconds") ==
                                  tracking_input.at("timestamps_seconds").at(frame_index) &&
                              frame.at("masks") ==
                                  Json(std::vector<int>(6, (iteration + 2 + frame_index) % 2)) &&
                              frame.at("mask_kind") == "binary" &&
                              frame.at("mask_element_type") == "uint8" &&
                              frame.at("source_memory") == "host" &&
                              frame.at("device_ordinal") == -1 && frame.at("mask_byte_size") == 6 &&
                              frame.at("object_ids") == Json::array({7}) &&
                              frame.at("class_ids") == Json::array({2}) &&
                              frame.at("boxes") == Json::array({{0, 0, 3, 2}}) &&
                              frame.at("box_coordinates") == "original_image_pixels_xyxy" &&
                              frame.at("detection_scores") == Json::array({0.875}) &&
                              frame.at("tracking_scores") ==
                                  Json::array({static_cast<double>(iteration + 2) / 8}) &&
                              frame.at("removed_object_ids") == Json::array({19}) &&
                              frame.at("suppressed_object_ids") == Json::array({23}),
                          "each measured detector call retains every mask and metadata field "
                          "after the warmup call");
                }
            }
            auto final = measured.at("observations").back();
            final.erase("runtime_e2e_wall_ms");
            check(measured.at("output_summary") == final,
                  "detector summary preserves the complete final measured snapshot");
        }
        request.erase("selected_task");
        for (const auto* task :
             {"frames_text_to_mask_tracks", "prompt_frame_text_to_mask_tracks"}) {
            auto input = tracking_input;
            input["prompt"] = "bird";
            select(task, "tracking_fixture", "track_masks", input);
            const auto value = run().at("output_summary");
            const auto& first = value.at("frames").at(0);
            check(value.at("tracked_frames") == 5 && first.at("mask_element_type") == "float32" &&
                      first.at("object_ids") == Json::array({13}) &&
                      first.at("detection_scores") == Json::array({0.875}) &&
                      first.at("tracking_scores") == Json::array({0.625}) &&
                      first.at("removed_object_ids") == Json::array({19}) &&
                      first.at("suppressed_object_ids") == Json::array({23}),
                  "text tracking preserves float masks and all per-frame metadata");
            if (std::string(task) == "prompt_frame_text_to_mask_tracks")
                check(value.at("prompt_snapshot").at("frames").at(0).at("masks").at(0) == 1.0 &&
                          first.at("masks").at(0) == 0.0 && value.at("frames").size() == 5,
                      "prompt-frame lifecycle retains the original prompt and replaces frame zero "
                      "with consolidation without prepending");
            request["request"]["prompt"] = "cat";
            run(false);
        }
        std::filesystem::remove(tracking_frame);

        std::vector<std::filesystem::path> pose_files;
        auto floats = [&](const std::vector<float>& values) {
            const auto path =
                runtime / ("benchmark_pose_" + std::to_string(pose_files.size()) + ".f32");
            std::ofstream file(path, std::ios::binary);
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file.write(reinterpret_cast<const char*>(values.data()),
                       static_cast<std::streamsize>(values.size() * sizeof(float)));
            file.close();
            pose_files.push_back(path);
            return path.string();
        };
        auto poses = [](std::initializer_list<float> xs, float y = 0) {
            std::vector<float> values(xs.size() * 16, 0);
            std::size_t n = 0;
            for (const auto x : xs) {
                for (int k = 0; k < 4; ++k)
                    values[n * 16 + k * 5] = 1;
                values[n * 16 + 3] = x;
                values[n * 16 + 7] = y;
                ++n;
            }
            return values;
        };
        auto crop = [&](const char* stage, int iteration, const std::vector<float>& query,
                        float rendered, std::initializer_list<float> observed) {
            const auto count = query.size() / 16;
            std::vector<float> a(count * 6, rendered), b(count * 6, 0.25F);
            std::size_t n = 0;
            for (const auto value : observed)
                b[n++ * 6] = value;
            return Json{{"stage", stage},
                        {"iteration", iteration},
                        {"shape", {count, 1, 1, 6}},
                        {"query_poses_path", floats(query)},
                        {"rendered_path", floats(a)},
                        {"observed_path", floats(b)}};
        };
        const auto initial_poses = poses({0.5F, 0.75F});
        const auto candidate_path = floats(initial_poses);
        const Json refine_input{
            {"candidate_poses_path", candidate_path},
            {"hypothesis_count", 2},
            {"mesh_diameter_meters", 2.0},
            {"crop_batches",
             Json::array({crop("refinement", 0, initial_poses, 0.25F, {0.25F, 0.25F}),
                          crop("refinement", 1, poses({1, 1.25F}, 0.25F), 0.5F, {0.25F, 0.25F}),
                          crop("scoring", 2, poses({2, 2.25F}, 0.5F), 0.0F, {0.25F, 0.5F})})},
            {"config", {{"refinement_iterations", 2}, {"score_hypotheses", true}}}};
        select("pose_hypotheses_crops_to_refined_poses", "perception_fixture", "refine_pose",
               refine_input);
        const auto fixed_batches = [](Json& batches) {
            for (auto& batch : batches) {
                batch.erase("query_poses_path");
                batch["pose_independent"] = true;
            }
        };
        const auto expected_queries = run().at("output_summary").at("crop_queries");
        Json fixed = refine_input;
        fixed_batches(fixed["crop_batches"]);
        request["request"] = fixed;
        check(run().at("output_summary").at("crop_queries") == expected_queries,
              "fixed crops record the model's actual serial poses at each stage");
        for (const auto& bad :
             {Json{{"iteration", 5}}, Json{{"stage", "scoring"}}, Json{{"shape", {1, 1, 1, 6}}},
              Json{{"shape", {2, 2, 1, 6}}}, Json{{"query_poses_path", candidate_path}},
              Json{{"pose_independent", 1}}}) {
            request["request"] = fixed;
            request["request"]["crop_batches"][0].update(bad);
            run(false);
        }
        request["request"] = refine_input;
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto value = run().at("output_summary");
            check(value.at("refined_hypotheses") == 2 &&
                      value.at("refined_poses") == poses({2, 2.25F}, 0.5F) &&
                      value.at("scores") == Json::array({1, 2}) && value.at("best_index") == 1 &&
                      value.at("all_poses_rigid") == true && value.at("crop_queries").size() == 3 &&
                      value.at("crop_queries").at(2).at("iteration") == 2 &&
                      value.at("refinement_ms") == 1.5 && value.at("scoring_ms") == 0.5,
                  "pose refinement consumes exact prepared callbacks and preserves full poses, "
                  "scores, selection and timing");
        }
        request["request"]["crop_batches"].erase(2);
        run(false);
        request["request"] = refine_input;
        request["request"]["crop_batches"][0]["iteration"] = 1;
        run(false);
        request["request"] = refine_input;
        request["request"]["crop_batches"].push_back(refine_input.at("crop_batches").back());
        run(false);

        const Json initialize{
            {"candidate_poses_path", candidate_path},
            {"hypothesis_count", 2},
            {"mesh_diameter_meters", 2.0},
            {"crop_batches",
             Json::array({crop("refinement", 0, initial_poses, 0.25F, {0.25F, 0.25F}),
                          crop("scoring", 0, poses({1, 1.25F}), 0.0F, {0.25F, 0.5F})})}};
        const Json pose_tracking{
            {"initialization", initialize},
            {"updates",
             Json::array({{{"crop_batches",
                            Json::array({crop("refinement", 0, poses({1.25F}), 0.5F, {0.25F}),
                                         crop("scoring", 0, poses({2.25F}), 0.0F, {0.75F})})}},
                          {{"crop_batches",
                            Json::array({crop("refinement", 0, poses({2.25F}), 0.25F, {0.25F}),
                                         crop("scoring", 0, poses({2.75F}), 0.0F, {0.5F})})}}})}};
        select("crop_pose_tracking", "tracking_fixture", "track_pose", pose_tracking);
        const auto pose_measurement = run();
        for (const auto& value : pose_measurement.at("observations")) {
            check(value.at("pose_updates") == 2 &&
                      value.at("initialization").at("best_index") == 1 &&
                      value.at("updates").at(0).at("refined_poses") == poses({2.25F}) &&
                      value.at("updates").at(1).at("refined_poses") == poses({2.75F}) &&
                      value.at("lifecycle_scope") == "fresh_create_initialize_track_all_close",
                  "each fresh pose session initializes, tracks from its selected pose and closes "
                  "with owned snapshots");
        }
        request["request"]["updates"][0]["crop_batches"][0]["query_poses_path"] = candidate_path;
        run(false);
        request["request"] = pose_tracking;
        fixed_batches(request["request"]["initialization"]["crop_batches"]);
        for (auto& update : request["request"]["updates"])
            fixed_batches(update["crop_batches"]);
        const auto fixed_tracking = run().at("output_summary");
        check(
            fixed_tracking.at("updates").at(0).at("crop_queries") ==
                    pose_measurement.at("output_summary").at("updates").at(0).at("crop_queries") &&
                fixed_tracking.at("updates").at(1).at("refined_poses") == poses({2.75F}),
            "fixed tracking crops get the actual selected pose on consecutive updates");
        request["request"] = pose_tracking;
        request["request"]["updates"] = Json::array();
        run(false);
        for (const auto& path : pose_files)
            std::filesystem::remove(path);

        select("image_to_embedding", "features_fixture", "embed_image",
               {{"image_path", left.string()}});
        for (const bool include_assets : {true, false}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto receipt = run();
            check(receipt.at("observations").size() == 2 &&
                      receipt.at("output_summary").at("embedding_vectors") == 1 &&
                      receipt.at("output_summary").at("dim") == 2,
                  "image embedding records each measured call and the embedding");
        }
        request["request"]["text"] = "abc";
        run(false); // Text needs the image-text Task.
        request["selected_task"] = "image_text_to_embedding";
        {
            const auto receipt = run();
            check(receipt.at("selected_task") == "image_text_to_embedding" &&
                      receipt.at("output_summary").at("values").back() == 3.0F,
                  "image-text embedding passes the text with the image");
        }
        request.erase("selected_task");
        const auto keypoint_first = runtime / "benchmark_keypoint_first.ppm";
        const auto keypoint_second = runtime / "benchmark_keypoint_second.ppm";
        image(keypoint_first, 5, 128, 4);
        image(keypoint_second, 5, 0, 4);
        select("images_to_keypoint_matches", "perception_fixture", "match_keypoints",
               {{"first_image_path", keypoint_first.string()},
                {"second_image_path", keypoint_second.string()}});
        {
            const auto summary = run().at("output_summary");
            check(summary.at("image_pairs") == 1 && summary.at("keypoint_matches") == 1 &&
                      summary.at("first_keypoint_count") == 2 &&
                      summary.at("second_keypoint_count") == 3 &&
                      summary.at("matches").at(0).at("second_index") == 2 &&
                      summary.at("matches").at(0).at("second") == Json::array({4.0F, 3.0F}),
                  "keypoint matches keep every match of the measured pair");
        }
        const auto exemplar_labels = runtime / "benchmark_exemplar_labels.i32";
        {
            const std::int32_t labels[2]{3, 7};
            std::ofstream file(exemplar_labels, std::ios::binary);
            file.write(reinterpret_cast<const char*>(labels), sizeof(labels));
        }
        select("image_mask_exemplar_to_semantic_segmentation", "perception_fixture",
               "segment_exemplar",
               {{"image_path", left.string()},
                {"exemplar_image_path", right.string()},
                {"exemplar_mask_path", exemplar_labels.string()}});
        {
            const auto summary = run().at("output_summary");
            check(summary.at("segmented_images") == 1 && summary.at("mask_pixels") == 2 &&
                      summary.at("mask") == Json::array({7, 7}),
                  "exemplar segmentation reads the int32 exemplar labels");
        }
        image(right, 1, 0);
        run(false); // The labels no longer match the exemplar image size.
        image(right, 2, 0);
        std::filesystem::remove(exemplar_labels);
        const auto region_features = runtime / "benchmark_region_features.f32";
        {
            const float values[2]{0.5F, 1.5F};
            std::ofstream file(region_features, std::ios::binary);
            file.write(reinterpret_cast<const char*>(values), sizeof(values));
        }
        select("text_region_features_to_pretraining_scores", "features_fixture",
               "region_pretraining_scores",
               {{"token_ids", {101, 102}},
                {"text_attention_mask", {1, 1}},
                {"text_segment_ids", {0, 1}},
                {"region_attention_mask", {1}},
                {"region_segment_ids", {1}},
                {"alignment", {{0, 1}}},
                {"region_count", 1},
                {"region_width", 2},
                {"region_features_path", region_features.string()}});
        {
            const auto summary = run().at("output_summary");
            check(summary.at("scored_sequences") == 1 &&
                      summary.at("token_logits_shape") == Json::array({3, 2}) &&
                      summary.at("relation_scores") == Json::array({-1.0F, 3.0F}),
                  "region pretraining scores pass the text and region operands");
        }
        request["request"].erase("region_features_path");
        request["request"]["region_seed"] = 5;
        check(run().at("output_summary").at("relation_scores").size() == 2,
              "seeded region features stand in for an absent feature file");
        std::filesystem::remove(region_features);
        select("trajectory_to_control_predictions", "action_fixture", "predict_trajectory",
               {{"length", 3},
                {"state_dim", 2},
                {"action_dim", 1},
                {"seed", 4},
                {"start_timestep", 10},
                {"attention_mask", {0, 1, 1}}});
        {
            const auto summary = run().at("output_summary");
            check(summary.at("trajectory_rows") == 3 &&
                      summary.at("states_shape") == Json::array({3, 2}) &&
                      summary.at("actions_shape") == Json::array({3, 1}),
                  "seeded trajectory keeps every row and component width");
        }
        select("frames_points_to_mask_tracks", "tracking_fixture", "track_points",
               {{"frame_paths", std::vector<std::string>(4, left.string())},
                {"points", {{1.0, 0.0, 1.0}}},
                {"object_id", 9}});
        for (const bool include_assets : {true, false}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto summary = run().at("output_summary");
            check(summary.at("tracked_frames") == 4 && summary.at("frames").size() == 4 &&
                      summary.at("frames").at(3).at("frame_index") == 3 &&
                      summary.at("prompt_snapshot").at("tracked_frames") == 1,
                  "point tracking propagates the prompt through the whole clip");
        }
        request["request"]["frame_index"] = 4;
        run(false);
        select("image_to_relative_depth", "perception_fixture", "depth",
               {{"image_path", left.string()}});
        for (const bool include_assets : {true, false}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto receipt = run();
            const auto& calls = receipt.at("observations");
            check(calls.size() == 2, "relative depth records each measured call");
            for (const auto& call : calls) {
                check(call.at("depth_images") == 1 && call.at("depth_pixels") == 2 &&
                          call.at("runtime_e2e_wall_ms").get<double>() >= 0 &&
                          !call.contains("depth"),
                      "relative depth retains timing and counts per call without duplicating the "
                      "raster");
            }
            const auto& summary = receipt.at("output_summary");
            check(summary.at("depth_images") == 1 && summary.at("height") == 1 &&
                      summary.at("width") == 2 && summary.at("depth_pixels") == 2 &&
                      summary.at("depth") == Json::array({4.0F, 3.0F}),
                  "relative depth summary retains the second measured raster after one warmup");
        }
        select("image_to_metric_geometry", "perception_fixture", "geometry",
               {{"image_path", left.string()}, {"config", {{"fov_x", 42.0}}}});
        std::filesystem::path geometry_prefix(output);
        geometry_prefix.replace_extension(".geometry");
        const auto points_path = geometry_prefix.string() + ".points.f32";
        const auto depth_path = geometry_prefix.string() + ".depth.f32";
        const auto mask_path = geometry_prefix.string() + ".mask.u8";
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto value = run();
            const auto& geometry = value.at("output_summary");
            check(geometry.at("geometry_pixels") == 2 && geometry.at("valid_pixels") == 1 &&
                      geometry.at("point_shape") == Json::array({1, 2, 3}) &&
                      geometry.at("units") == "meters" &&
                      geometry.at("camera_axes") == Json::array({"right", "down", "forward"}) &&
                      geometry.at("intrinsics_coordinates") == "normalized_uv" &&
                      std::abs(geometry.at("normalized_intrinsics").at(0).at(0).get<double>() -
                               0.42) < 1e-6,
                  "geometry preserves metric axes, normalized intrinsics and actual output grid");
            float points[6]{}, depth[2]{};
            unsigned char mask[2]{};
            std::ifstream(points_path, std::ios::binary)
                .read(reinterpret_cast<char*>(points), sizeof(points));
            std::ifstream(depth_path, std::ios::binary)
                .read(reinterpret_cast<char*>(depth), sizeof(depth));
            std::ifstream(mask_path, std::ios::binary)
                .read(reinterpret_cast<char*>(mask), sizeof(mask));
            check(
                std::isinf(points[0]) && std::isinf(points[1]) && std::isinf(points[2]) &&
                    points[3] == 2 && std::isinf(depth[0]) && depth[1] == 2 && mask[0] == 0 &&
                    mask[1] == 1 && std::filesystem::file_size(points_path) == sizeof(points) &&
                    std::filesystem::file_size(depth_path) == sizeof(depth) &&
                    std::filesystem::file_size(mask_path) == sizeof(mask),
                "raw geometry artifacts retain invalid infinities and authoritative validity mask");
            check(value.at("asset_loading_included") == include_assets &&
                      value.at("observation_serialization_included") == false &&
                      value.at("observations").size() == 2 &&
                      value.at("observations").at(0).at("geometry_images") == 1,
                  "geometry maps are serialized after measured typed calls");
        }
        request["request"]["config"] = {{"fov_x", "wrong"}};
        run(false);
        for (const auto& path : {points_path, depth_path, mask_path})
            std::filesystem::remove(path);

        select("image_to_boxes", "image_boxes_fixture", "detect", {{"image_path", left.string()}});
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto value = run();
            const auto& detected = value.at("output_summary");
            check(detected.at("detected_images") == 1 && detected.at("detections") == 2 &&
                      detected.at("boxes") == Json::array({-2, 1, 5, 1, 0, 0, 1, 1}) &&
                      detected.at("scores") == Json::array({0.75, 0.0}) &&
                      detected.at("class_ids") == Json::array({42, 7}) &&
                      detected.at("image_height") == 1 && detected.at("image_width") == 2 &&
                      detected.at("coordinates") == "xyxy" && detected.at("units") == "pixels",
                  "image-only detection preserves out-of-frame boxes, zero scores and numeric "
                  "class IDs");
            check(value.at("observations").size() == 2 &&
                      value.at("asset_loading_included") == include_assets,
                  "detection preserves per-call observations and asset timing policy");
        }
        request["request"]["config"] = {{"empty", true}};
        const auto empty_detection = run().at("output_summary");
        check(empty_detection.at("detections") == 0 && empty_detection.at("boxes").empty() &&
                  empty_detection.at("scores").empty() && empty_detection.at("image_width") == 2,
              "empty detections remain a valid result with original image dimensions");
        request["request"]["config"] = {{"score", 0.0}};
        check(run().at("output_summary").at("scores") == Json::array({0.0, 0.0}),
              "explicit zero detector score is not replaced by a default");
        request["request"]["prompt"] = "";
        run(false);
        request["request"].erase("prompt");
        request["request"]["config"] = {{"score", "wrong"}};
        run(false);

        const auto document = runtime / "benchmark_structure.b2rq";
        {
            std::ofstream file(document, std::ios::binary);
            file.write("B2RQ\0\x7f", 6);
        }
        auto read_document = [](const std::string& path) {
            std::ifstream file(path, std::ios::binary);
            if (!file)
                throw std::runtime_error("cannot read structure artifact");
            return std::string{std::istreambuf_iterator<char>(file),
                               std::istreambuf_iterator<char>()};
        };
        select("molecular_document_to_structure", "structure_fixture", "predict_structure",
               {{"document_path", document.string()}, {"source_path", "relative/original.yaml"}});
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto value = run();
            const auto& structure = value.at("output_summary");
            const auto contents = read_document(structure.at("structure_artifact"));
            const auto metadata = Json::parse(read_document(structure.at("metadata_artifact")));
            check(contents == "data_fixture\n# b2rq:42325251007f\n" &&
                      structure.at("document_bytes") == 6 &&
                      structure.at("structure_bytes") == contents.size() &&
                      structure.at("format") == "mmcif" &&
                      structure.at("input_encoding") == "b2rq" &&
                      structure.at("source_path") == "relative/original.yaml" &&
                      metadata.at("source_path") == "relative/original.yaml" &&
                      metadata.at("seed") == 42 && metadata.at("sampling_steps") == 200,
                  "structure input bytes including NUL, source provenance and family defaults are "
                  "preserved");
            const auto& confidence = structure.at("confidence");
            check(confidence.size() == 8 && confidence.at("plddt") == Json::array({88, 0, 99}) &&
                      confidence.at("complex_plddt") == 66 &&
                      confidence.at("complex_iplddt") == 77 &&
                      std::abs(confidence.at("confidence_score").get<double>() - 0.1) < 1e-6,
                  "all confidence fields retain family units and valid zero entries");
            check(value.at("observations").size() == 2 &&
                      value.at("observations").at(0).at("structures") == 1 &&
                      value.at("asset_loading_included") == include_assets &&
                      value.at("observation_serialization_included") == false,
                  "structure bytes are written after the measured public Task calls");
        }
        request["request"]["input_encoding"] = "yaml";
        request["request"]["source_path"] = "";
        request["request"]["config"] = {{"seed", 0},
                                        {"include_confidence", false},
                                        {"output_format", "pdb"},
                                        {"sampling_steps", 7}};
        auto structure = run().at("output_summary");
        check(structure.at("format") == "pdb" && structure.at("confidence").is_null() &&
                  structure.at("source_path") == "" && structure.at("input_encoding") == "yaml" &&
                  read_document(structure.at("structure_artifact")) ==
                      "HEADER fixture\nREMARK yaml:42325251007f\n",
              "explicit encoding and empty provenance are not inferred again; absent confidence is "
              "null");
        auto metadata = Json::parse(read_document(structure.at("metadata_artifact")));
        check(metadata.at("seed") == 0 && metadata.at("sampling_steps") == 7,
              "structure Config preserves explicit zero and sampling-step values");
        const std::string provenance("source\0path", 11);
        request["request"]["source_path"] = provenance;
        structure = run().at("output_summary");
        const auto raw_metadata = read_document(structure.at("metadata_artifact"));
        check(raw_metadata.find(provenance) != std::string::npos &&
                  raw_metadata.size() == structure.at("metadata_bytes") &&
                  structure.at("source_path") == provenance,
              "metadata result bytes and source-path view are never truncated at NUL");
        request["request"]["source_path"] = "";
        request["request"]["input_encoding"] = "";
        run(false);
        request["request"]["input_encoding"] = "other";
        run(false);
        request["request"]["input_encoding"] = "b2rq";
        request["request"]["seed"] = 0;
        run(false); // A duplicate flat/nested Config value must not be overwritten.
        request["request"].erase("seed");
        request["request"]["config"] = {{"seed", "0"}};
        run(false);
        std::filesystem::path structure_prefix(output);
        structure_prefix.replace_extension(".structure");
        for (const auto* suffix : {".cif", ".pdb", ".metadata.json"})
            std::filesystem::remove(structure_prefix.string() + suffix);
        std::filesystem::remove(document);

        select("series_to_regression_values", "numeric_fixture", "regress",
               {{"past_values", {1, 2, 3, 4}},
                {"shape", {2, 2}},
                {"observed_mask", {1, 0, 1, 1}},
                {"config", {{"scale", 2.0}}}});
        auto summary = run().at("output_summary");
        check(summary.at("kind") == "regression_values" && summary.at("values").size() == 2 &&
                  summary.at("values")[0] == 16 && summary.at("target_count") == 2 &&
                  summary.at("regression_targets") == 2 && summary.at("parameter_elements") == 0 &&
                  summary.at("axes") == Json::array({"target"}) &&
                  summary.at("target_names").empty() && summary.at("target_units").empty() &&
                  !summary.contains("distribution") && !summary.contains("horizon_steps"),
              "deterministic target regression retains full target values, mask and semantic axes");
        request["request"]["batch_size"] = 2;
        run(false);
        request["request"].erase("batch_size");
        request["request"]["config"]["distribution"] = "normal";
        run(false);

        select("series_to_point_forecast", "numeric_fixture", "regress",
               {{"past_values", {1, 2, 3, 4}},
                {"shape", {2, 2}},
                {"observed_mask", {1, 0, 1, 1}},
                {"config", {{"scale", 2.0}}}});
        request["selected_task"] = "series_to_regression_values";
        auto target_values = run();
        check(target_values.at("task") == "series_to_point_forecast" &&
                  target_values.at("selected_task") == "series_to_regression_values" &&
                  target_values.at("output_summary").at("kind") == "regression_values" &&
                  target_values.at("output_summary").at("values")[0] == 16,
              "deterministic regression is selectable independently of physical forecast primary");
        request["selected_task"] = "series_to_regression_distribution";
        request["request"]["config"] = {{"distribution", "normal"}};
        auto target_distribution = run();
        check(target_distribution.at("task") == "series_to_point_forecast" &&
                  target_distribution.at("selected_task") == "series_to_regression_distribution" &&
                  target_distribution.at("output_summary").at("distribution") == "normal",
              "same physical numeric model can select its other regression contract");
        request["selected_task"] = "series_to_point_forecast";
        run(false); // No fallback to distribution when an explicit Task conflicts with regress.
        request.erase("selected_task");

        select("image_to_class_scores", "features_fixture", "classify",
               {{"image_path", left.string()}});
        auto result = run();
        summary = result.at("output_summary");
        check(summary.at("scores") == Json::array({18, 1}) && summary.at("score_kind") == "logit" &&
                  summary.at("top_class") == 0 && summary.at("top_score") == 18 &&
                  summary.at("labels") == Json::array({"left", "right"}),
              "classification retains raw labeled logits without softmax");
        request["request"] = {{"image_path", right.string()}, {"config", {{"scale", 0.0}}}};
        check(run().at("output_summary").at("top_class") == 0,
              "classification ties choose first index");
        request["request"]["batch_size"] = 2;
        run(false);

        select("unnamed_classes", "features_fixture", "classify", {{"image_path", left.string()}});
        request["selected_task"] = "image_to_class_scores";
        const auto anonymous = run();
        auto anonymous_outputs = anonymous.at("observations");
        check(anonymous_outputs.size() == 2 &&
                  anonymous.at("selected_task") == "image_to_class_scores",
              "anonymous classification executes every requested measurement");
        anonymous_outputs.push_back(anonymous.at("output_summary"));
        for (const auto& item : anonymous_outputs) {
            check(item.at("scores") == Json::array({18, 1}) && item.at("score_kind") == "logit" &&
                      item.at("top_class") == 0 && item.at("top_score") == 18 &&
                      item.at("labels") == Json::array() && item.at("vocabulary_id") == "",
                  "every anonymous output preserves raw class order without invented identity");
        }
        request.erase("selected_task");

        select("image_to_token_and_pooled_features", "features_fixture", "extract_features",
               {{"image_path", left.string()}, {"config", {{"scale", 0.5}}}});
        for (bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            summary = run().at("output_summary");
            check(summary.at("last_hidden_state") == Json::array({10, 3}) &&
                      summary.at("pooler_output") == Json::array({10, 3, 1}) &&
                      summary.at("feature_elements") == 5 &&
                      summary.at("last_hidden_state_shape") == Json::array({1, 1, 2}) &&
                      summary.at("pooler_output_shape") == Json::array({1, 3}),
                  "one joint feature call returns both arrays with a matching invocation marker");
        }
        select("global_pooled", "features_fixture", "extract_features",
               {{"image_path", left.string()}, {"config", {{"scale", 0.5}}}});
        request["selected_task"] = "image_to_token_and_pooled_features";
        const auto global_pooled_tokens =
            Json::array({Json{{"role", "global_pooled"}},
                         Json{{"role", "patch"},
                              {"grid_row", 0},
                              {"grid_column", 0},
                              {"source_normalized_box", {0, 0, 0.5, 1}}},
                         Json{{"role", "patch"},
                              {"grid_row", 0},
                              {"grid_column", 1},
                              {"source_normalized_box", {0.5, 0, 1, 1}}}});
        for (bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto measured = run();
            check(measured.at("selected_task") == "image_to_token_and_pooled_features" &&
                      measured.at("observations").size() == 2 &&
                      measured.at("observation_serialization_included") == false,
                  "global pooled benchmark records both measured calls through the existing Task");
            int invocation = 2;
            for (const auto& observation : measured.at("observations")) {
                check(
                    observation.at("last_hidden_state") ==
                            Json::array({10, invocation, 9, invocation - 1, 11, invocation + 1}) &&
                        observation.at("pooler_output") == Json::array({10, invocation}),
                    "each global pooled observation retains every matrix row and joint call "
                    "marker");
                ++invocation;
            }
            summary = measured.at("output_summary");
            check(summary.at("last_hidden_state") == Json::array({10, 3, 9, 2, 11, 4}) &&
                      summary.at("last_hidden_state_shape") == Json::array({1, 3, 2}) &&
                      summary.at("axes") == Json::array({"batch", "token", "feature"}) &&
                      summary.at("pooler_output") == Json::array({10, 3}) &&
                      summary.at("pooler_output_shape") == Json::array({1, 2}) &&
                      summary.at("feature_elements") == 8 && summary.at("processed_images") == 1 &&
                      summary.at("pooling") == "mean" && summary.at("normalization") == "none",
                  "benchmark preserves the complete global pooled prefix, patch matrix and pooled "
                  "output");
            check(
                summary.at("tokens") == global_pooled_tokens &&
                    summary.at("grid_shape") == Json::array({1, 2}),
                "benchmark labels the prefix global_pooled and retains ordered patch coordinates");
        }
        select("unknown_image_role", "features_fixture", "extract_features",
               {{"image_path", left.string()}});
        run(false);
        request.erase("selected_task");
        for (const auto* task :
             {"image_to_token_features", "image_to_pooled_features", "image_to_spatial_features"}) {
            select(task, "features_fixture", "extract_features", {{"image_path", left.string()}});
            summary = run().at("output_summary");
            check(summary.at("processed_images") == 1 &&
                      summary.at("feature_elements").get<int>() > 0,
                  "distinct image feature representation has actual element count");
            if (std::string(task) == "image_to_token_features")
                check(summary.at("tokens").size() == 3 &&
                          summary.at("tokens").at(2).at("role") == "patch",
                      "image token roles and grid metadata retained");
            else if (std::string(task) == "image_to_spatial_features")
                check(summary.at("maps").at(0).at("shape") == Json::array({2, 1, 1}) &&
                          summary.at("source_to_processed").at("offset_x") == -3,
                      "spatial maps preserve their axes and source-image transform");
        }
        select("text_to_pooled_features", "features_fixture", "encode", {{"prompt", "Hello"}});
        summary = run().at("output_summary");
        check(summary.at("values") == Json::array({3, 5}) && summary.at("dim") == 2 &&
                  summary.at("feature_kind") == "pooled" && summary.at("embedding_vectors") == 1,
              "pooled encoding stays a pooled result rather than token features");
        select("text_to_token_features", "features_fixture", "encode", {{"prompt", "Hello"}});
        summary = run().at("output_summary");
        check(summary.at("shape") == Json::array({1, 2}) && summary.at("dim") == 2 &&
                  summary.at("feature_kind") == "token" && summary.at("tokens").size() == 1,
              "explicit token features retain token metadata and feature dimension");
        request["request"] = {{"token_ids", {77, 88}}, {"config", {{"scale", 2.0}}}};
        summary = run().at("output_summary");
        check(summary.at("values") == Json::array({2, 2}) &&
                  summary.at("tokens").at(0).at("token_id") == 77,
              "token feature benchmark preserves caller token IDs without retokenizing");
        select("text_to_embedding", "features_fixture", "encode", {{"token_ids", {77, 88}}});
        summary = run().at("output_summary");
        check(summary.at("values") == Json::array({3, 2}) && summary.at("feature_kind") == "pooled",
              "embedding bundle's existing encode operation uses its actual pooled Task");
        request["request"]["prompt"] = "";
        run(false);
        select("text_to_embedding", "features_fixture", "embed",
               {{"prompt", "Hello"}, {"role", "document"}});
        summary = run().at("output_summary");
        check(summary.at("values") == Json::array({4, 2}) && summary.contains("embedding_space"),
              "embedding role is typed input and embedding space is not discarded");
        request["request"]["role"] = "unsupported";
        run(false);
        request["request"] = {{"prompt", "Hello"}, {"scale", 2.0}, {"config", {{"scale", 3.0}}}};
        run(false);
        select("text_query_documents_to_relevance", "features_fixture", "rerank",
               {{"query", "q"}, {"documents", {"ab", "c"}}});
        summary = run().at("output_summary");
        check(summary.at("documents") == 2 && summary.at("scores") == Json::array({3102, 3111}) &&
                  summary.at("order") == "input_documents",
              "rerank list is one family call and preserves document order without claiming native "
              "batching");
        request["request"]["documents"] = Json::array();
        check(run().at("output_summary").at("scores").empty(), "empty document list stays empty");
        request["request"]["documents"] = Json::array({17});
        run(false);

        select("image_to_semantic_segmentation", "perception_fixture", "segment",
               {{"image_path", left.string()}});
        summary = run().at("output_summary");
        check(summary.at("mask") == Json::array({255, 5}) && summary.at("ignore_label") == 255 &&
                  summary.at("class_ids") == Json::array({0, 5}) &&
                  summary.at("class_scores").size() == 4,
              "semantic segmentation preserves labels, vocabulary and separate class-score grid");
        for (const std::string mode : {"semantic_unknown_named", "semantic_unknown_unnamed"}) {
            select(mode.c_str(), "perception_fixture", "segment", {{"image_path", left.string()}});
            request["selected_task"] = "image_to_semantic_segmentation";
            const auto measured = run();
            check(measured.at("observations").size() == 2,
                  "unknown semantic vocabulary retains each measured observation");
            for (const auto& observation : measured.at("observations")) {
                check(
                    observation.at("vocabulary_id") == "" &&
                        observation.at("mask") == Json::array({255, 5}) &&
                        observation.at("class_ids") == Json::array({0, 5}) &&
                        observation.at("class_names") ==
                            (mode == "semantic_unknown_named"
                                 ? Json::array({"background", "object"})
                                 : Json::array()) &&
                        observation.at("class_scores") == Json::array({-2, -2, -2, -2}) &&
                        observation.at("ignore_label") == 255 &&
                        observation.at("background_label") == 0,
                    "benchmark retains complete model-local labels and optional vocabulary names");
            }
        }
        request.erase("selected_task");
        select("image_points_to_masks", "perception_fixture", "segment",
               {{"image_path", left.string()}, {"config", {{"benchmark_masks", "first_vs_best"}}}});
        summary = run().at("output_summary");
        check(summary.at("mask") == Json::array({0, 1}) && summary.at("num_masks") == 1 &&
                  summary.at("returned_mask_count") == 2 && summary.at("mask_pixels") == 2 &&
                  summary.at("selected_mask_index") == 0 &&
                  summary.at("iou_scores").at(0) < summary.at("iou_scores").at(1) &&
                  summary.at("masks").at(2) == 1 && summary.at("point").at("x") == 1,
              "center helper takes first family mask, not higher-IoU mask, and thresholds at zero");
        request["request"]["config"]["benchmark_masks"] = "empty";
        summary = run().at("output_summary");
        check(summary.at("mask").empty() && summary.at("num_masks") == 0 &&
                  summary.at("selected_mask_index").is_null() && summary.at("mask_pixels") == 0,
              "empty masks are not replaced by zero images");
        request["request"]["point_x"] = 0.5;
        run(false); // Fixed center helper does not silently ignore explicit point controls.
        request["operation"] = "segment_prompted";
        request["request"] = {{"image_path", left.string()},
                              {"point_x", 0.75},
                              {"point_y", 0.25},
                              {"is_foreground", false}};
        summary = run().at("output_summary");
        check(summary.at("generated_masks") == 2 && summary.at("mask_pixels") == 4 &&
                  summary.at("point").at("x") == 1 && summary.at("point").at("y") == 0 &&
                  summary.at("low_res_logits").at(0) == -7,
              "prompted masks retain all outputs, quantized original-pixel point and foreground "
              "flag");
        request["request"]["is_foreground"] = "false";
        run(false);
        request["request"] = {{"image_path", left.string()}, {"point_x", "0.5"}};
        run(false);
        select("image_text_to_instance_masks", "perception_fixture", "segment_prompted",
               {{"image_path", left.string()}, {"prompt", "object"}});
        summary = run().at("output_summary");
        check(summary.at("confidence").size() == 2 && summary.at("iou_scores").empty() &&
                  summary.at("object_ids") == Json::array({100, 101}),
              "instance confidence is not relabeled as IoU and object identities survive");

        select("image_text_to_boxes", "perception_fixture", "detect_prompted",
               {{"image_path", left.string()}, {"prompt", "object"}});
        summary = run().at("output_summary");
        check(summary.at("detections") == 1 &&
                  summary.at("boxes") == Json::array({0.25, 0.5, 2.75, 1.75}) &&
                  summary.at("labels") == Json::array({"object"}) &&
                  summary.at("scores") == Json::array({nullptr}) &&
                  summary.at("raw_response") == "raw grounding text" &&
                  summary.at("parse_complete") == true,
              "grounded boxes keep the prompt label, the raw response and an absent confidence");
        request["request"]["prompt"] = "malformed";
        summary = run().at("output_summary");
        check(summary.at("detections") == 0 && summary.at("parse_complete") == false,
              "an incomplete parse is reported, not silently emptied");

        const auto one = runtime / "benchmark_remaining_one.ppm";
        const auto zero = runtime / "benchmark_remaining_zero.ppm";
        image(one, 1, 255);
        image(zero, 1, 0);
        const auto state = runtime / "benchmark_remaining_state.f32";
        {
            const float values[]{1, 2};
            std::ofstream file(state, std::ios::binary);
            file.write(reinterpret_cast<const char*>(values), sizeof(values));
        }
        select("image_state_to_action_chunk", "action_fixture", "control",
               {{"image_path", one.string()},
                {"state_path", state.string()},
                {"config", {{"tag", "bench"}}}});
        summary = run().at("output_summary");
        check(summary.at("action_steps") == 2 && summary.at("action_dim") == 2 &&
                  summary.at("actions") == Json::array({2, -3, 2, 8}) &&
                  summary.at("within_training_bounds") == false &&
                  summary.at("inference_ms") == 103 &&
                  summary.at("schema").at("domain") == "fixture.bench" &&
                  summary.at("schema").at("normalization") == "unnormalized",
              "stateless action chunk retains values, schema, bounds and fresh-call timing");
        bundle(model, "image_state_action_queue", "action_fixture");
        run(false);

        const auto next_state = runtime / "benchmark_remaining_next_state.f32";
        {
            const float values[]{20, 40};
            std::ofstream file(next_state, std::ios::binary);
            file.write(reinterpret_cast<const char*>(values), sizeof(values));
        }
        const Json queue_input{
            {"observations",
             Json::array({{{"image_path", one.string()}, {"state_path", state.string()}},
                          {{"image_path", zero.string()}, {"state_path", next_state.string()}},
                          {{"image_path", one.string()}, {"state_path", next_state.string()}}})},
            {"config", {{"tag", "session"}}}};
        select("image_state_action_queue", "action_fixture", "control_queue", queue_input);
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto measured = run();
            for (const auto& observation : measured.at("observations")) {
                const auto& steps = observation.at("steps");
                check(observation.at("action_steps") == 3 &&
                          observation.at("lifecycle_scope") == "fresh_create_act_all_close" &&
                          steps.at(0).at("actions") == Json::array({2, -3}) &&
                          steps.at(1).at("actions") == Json::array({2, 8}) &&
                          steps.at(2).at("actions") == Json::array({21, -3}),
                      "action queue uses its queued prediction before refilling from the next "
                      "observation");
                check(steps.at(0).at("inference_ms") == 1 && steps.at(1).at("inference_ms") == 0 &&
                          steps.at(2).at("inference_ms") == 2 &&
                          steps.at(0).at("started_new_chunk") == true &&
                          steps.at(1).at("started_new_chunk") == false &&
                          steps.at(2).at("started_new_chunk") == true,
                      "every measured iteration starts with a fresh queue and releases the "
                      "previous session");
                check(steps.at(0).at("schema").at("domain") == "fixture.session" &&
                          steps.at(0).at("within_training_bounds") == true &&
                          steps.at(1).at("within_training_bounds") == false,
                      "per-step schema, timing and bounds remain owned after session close");
            }
        }
        request["request"]["observations"][0]["config"] = {{"tag", "not-an-act-option"}};
        run(false);
        request["request"] = queue_input;
        request["request"]["observations"] = Json::array();
        run(false);
        request["request"] = queue_input;
        request["request"]["observations"][1].erase("state_path");
        run(false);
        std::filesystem::remove(next_state);

        select("text_to_image", "image_fixture", "generate_image", {{"prompt", "Hello"}});
        summary = run().at("output_summary");
        check(summary.at("generated_images") == 1 && summary.at("generated_frames") == 1 &&
                  summary.at("output_elements") == 3 && summary.at("media_type") == "image",
              "scalar image counts an actual image");
        request["request"]["prompt"] = "benchmark-worker";
        run(false);
        request["request"] = {{"prompt", "Hello"}, {"media_type", "video"}};
        run(false);
        const auto latents = runtime / "benchmark_remaining_latents.f32";
        {
            const float values[]{0.1F, 0.2F, 0.3F};
            std::ofstream file(latents, std::ios::binary);
            file.write(reinterpret_cast<const char*>(values), sizeof(values));
        }
        request["request"] = {{"prompt", "Hello"}, {"initial_latents_path", latents.string()}};
        run();
        select("images_text_to_image_edit", "image_fixture", "generate_image",
               {{"prompt", "Edit"}, {"image_path", one.string()}});
        run();
        request["request"] = {{"prompt", "Edit"},
                              {"image_paths", {one.string(), zero.string()}},
                              {"initial_latents_path", latents.string()}};
        run();
        // 8-bit source images, for edit runtimes that take only uint8 RGB.
        request["request"]["image_format"] = "uint8";
        const auto asset_loading = request["measurement"]["asset_loading_included"];
        for (bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            run();
        }
        request["measurement"]["asset_loading_included"] = asset_loading;
        request["request"]["image_format"] = "uint16";
        run(false);
        request["request"].erase("image_format");
        request["request"]["image_path"] = left.string();
        run(false);
        select("batch_text_to_image", "image_fixture", "generate_image",
               {{"prompt", {"first", "benchmark-wide"}},
                {"seeds", {0, 17}},
                {"batch_size", 2},
                {"item_configs", Json::array({Json::object(), Json{{"level", 0.5}}})}});
        summary = run().at("output_summary");
        check(summary.at("generated_images") == 2 && summary.at("generated_frames") == 2 &&
                  summary.at("output_elements") == 9 &&
                  summary.at("images").at(0).at("width") == 1 &&
                  summary.at("images").at(1).at("width") == 2,
              "one native batch transports exact per-item seed/config and unequal output shapes");
        request["request"]["seed"] = 0;
        run(false);
        request["request"].erase("seed");
        request["request"]["config"] = {{"level", 0.25}};
        run(false);
        request["request"].erase("config");
        request["request"]["seeds"] = {0};
        run(false);
        request["request"] = {{"prompt", {"first", "benchmark-worker"}}};
        run(false);
        request["request"] = {{"prompt", {"first"}}, {"initial_latents_path", latents.string()}};
        run(false);
        request["request"] = {{"prompt", {"first"}}, {"item_configs", Json::array({17})}};
        run(false);

        {
            const float values[]{0.1F, 0.2F, 0.3F, 0.4F, 0.5F, 0.6F};
            std::ofstream file(latents, std::ios::binary);
            file.write(reinterpret_cast<const char*>(values), sizeof(values));
        }
        select("text_to_video", "video_fixture", "generate_image",
               {{"prompt", "Hello"},
                {"media_type", "video"},
                {"initial_latents_path", latents.string()}});
        summary = run().at("output_summary");
        check(summary.at("generated_images") == 1 && summary.at("generated_frames") == 3 &&
                  summary.at("output_elements") == 9 &&
                  summary.at("timestamps_seconds") == Json::array({0, 0.1, 0.3}) &&
                  summary.at("media_type") == "video",
              "video retains actual nonuniform timeline, frame count and clip-count metric");
        request["request"] = {{"prompt", "benchmark-worker"}, {"media_type", "video"}};
        run(false);
        select("image_text_action_to_video", "video_fixture", "generate_image",
               {{"prompt", "Drive"},
                {"image_path", one.string()},
                {"action", "forward"},
                {"camera_intrinsics", {100, 100, 0.5, 0.5}},
                {"media_type", "video"}});
        run();
        request["request"]["camera_intrinsics"] = Json::array({100, 0, 0.5, 0, 100, 0.5, 0, 0, 1});
        run();
        request["request"]["camera_intrinsics"] = Json::array({1, 2, 3});
        run(false);
        request["request"]["camera_intrinsics"] = Json::array({true, 100, 0.5, 0.5});
        run(false);
        request["request"]["camera_intrinsics"] = Json::array({100, 100, 0.5, 0.5});
        request["request"]["action"] = "";
        run(false);
        // Existing-runtime Tasks: generation, conditioned forecast and audio-video embedding.
        select("audio_diffusion_generation", "audio_diffusion_fixture", "generate_audio",
               {{"prompt", "defaults"}});
        auto diffusion = run();
        check(diffusion.at("observations").size() == 2 &&
                  diffusion.at("output_summary").at("output_samples") == 4 &&
                  diffusion.at("output_summary").contains("audio_artifact"),
              "audio diffusion uses the generate_audio operation of the diffusion interface");
        request["request"] = {{"prompt", "defaults"}, {"num_steps", 3}};
        run(false);
        select("conditional_time_series_forecast", "conditional_forecast_fixture", "solve",
               {{"past_values", {1, 2}},
                {"past_time_features", {{1, 10}, {2, 20}}},
                {"future_time_features", {{3, 30}}},
                {"static_categorical_features", {7}}});
        auto forecast = run();
        check(forecast.at("observations").size() == 2 &&
                  forecast.at("observations")[0].at("windows") == 1 &&
                  forecast.at("output_summary").at("values") ==
                      Json::array({2, 2, 1, 2, 1, 2, 1, 10, 2, 20, 3, 30, 7}),
              "conditioned forecast passes past, future and static covariates");
        request["request"].erase("future_time_features");
        run(false);
        select("audio_video_text_embedding", "audio_video_embedding_fixture", "embed_audio_video",
               {{"text", "abc"}});
        check(run().at("output_summary").at("values") == Json::array({3, 0.5}),
              "audio-video embedding times the text tower");
        const auto av_audio = runtime / "benchmark_remaining_av.wav";
        const auto av_frame = runtime / "benchmark_remaining_av.ppm";
        const float av_samples[]{0.25F, 0.5F};
        trtmc::cli::io::write_wav_interleaved({av_samples, 2}, 16000, 1, av_audio.string());
        image(av_frame, 1, 255);
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            request["request"] = {{"audio_path", av_audio.string()},
                                  {"frame_paths", {av_frame.string(), av_frame.string()}}};
            const auto media = run();
            check(media.at("observations").size() == 2 &&
                      media.at("output_summary").at("embedding_vectors") == 1 &&
                      media.at("output_summary").at("values") ==
                          Json::array({2, 16000, 0.25, 1, 1}),
                  "audio-video embedding times the paired media tower");
        }
        request["measurement"]["asset_loading_included"] = false;
        request["request"] = {{"text", "abc"}, {"audio_path", av_audio.string()}};
        run(false);

        // Conditioned image/video generation reuses generate_image and its metrics.
        select("class_image", "image_fixture", "generate_image",
               {{"class_id", 51}, {"media_type", "image"}, {"batch_size", 1}});
        request["selected_task"] = "class_id_to_image";
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto receipt = run();
            summary = receipt.at("output_summary");
            check(receipt.at("observations").size() == 2 &&
                      receipt.at("selected_task") == "class_id_to_image" &&
                      summary.at("generated_images") == 1 && summary.at("media_type") == "image" &&
                      summary.at("output_elements") == 3 && summary.contains("image_artifacts"),
                  "class-conditioned image counts one generated image per call");
        }
        request["measurement"]["asset_loading_included"] = false;
        request["request"]["class_id"] = -1;
        run(false);
        request["request"] = {{"class_id", 1}, {"prompt", "unused"}};
        run(false);
        request["request"] = {{"class_id", 1}, {"media_type", "video"}};
        run(false);
        select("embedding_image", "image_fixture", "generate_image",
               {{"embedding", {0.5, 0.25}}, {"negative_embedding", {0.25, 0.0}}, {"level", 0.5}});
        request["selected_task"] = "embedding_to_image";
        summary = run().at("output_summary");
        check(summary.at("generated_images") == 1 && summary.at("output_elements") == 3,
              "embedding-conditioned image passes both embeddings and the declared Config");
        const auto embedding = runtime / "benchmark_remaining_embedding.f32";
        {
            const float values[]{0.5F, 0.25F};
            std::ofstream file(embedding, std::ios::binary);
            file.write(reinterpret_cast<const char*>(values), sizeof(values));
        }
        request["request"] = {{"embedding_path", embedding.string()}};
        run();
        request["request"] = {{"embedding", {0.5, 0.25}}, {"embedding_path", embedding.string()}};
        run(false);
        request["request"] = {{"negative_embedding", {0.5, 0.25}}};
        run(false);
        request.erase("selected_task");

        const auto speech = runtime / "benchmark_remaining_speech.wav";
        {
            const float samples[]{0.1F, -0.1F, 0.2F, -0.2F};
            trtmc::cli::io::write_wav_interleaved({samples, 4}, 16000, 1, speech.string());
        }
        select("audio_image_text_to_video", "video_fixture", "generate_image",
               {{"prompt", "Speak"},
                {"image_path", one.string()},
                {"audio_path", speech.string()},
                {"media_type", "video"},
                {"gain", 1.0}});
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            summary = run().at("output_summary");
            check(summary.at("generated_images") == 1 && summary.at("media_type") == "video" &&
                      summary.at("generated_frames").get<int>() > 0 &&
                      summary.contains("frame_artifacts"),
                  "audio and portrait conditioned video counts its generated frames");
        }
        request["measurement"]["asset_loading_included"] = false;
        request["request"].erase("audio_path");
        run(false);
        select("initial_image_text_to_audio_video", "video_fixture", "generate_image",
               {{"prompt", "Waves"}, {"image_path", one.string()}, {"media_type", "video"}});
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            summary = run().at("output_summary");
            check(summary.at("generated_images") == 1 && summary.at("media_type") == "video" &&
                      summary.at("generated_frames").get<int>() > 0 &&
                      summary.contains("audio_sample_rate") && summary.contains("frame_artifacts"),
                  "initial-image audio-video counts its clip, frames and audio");
        }
        request["measurement"]["asset_loading_included"] = false;
        request["request"].erase("image_path");
        run(false);
        request["request"]["image_paths"] = {one.string()};
        run();
        request["request"]["image_paths"] = {one.string(), one.string()};
        run(false);
        select("video_text_to_future_video", "video_fixture", "generate_image",
               {{"prompt", "Continue"},
                {"frame_paths", {one.string(), zero.string()}},
                {"media_type", "video"}});
        summary = run().at("output_summary");
        check(summary.at("generated_images") == 1 && summary.at("media_type") == "video" &&
                  summary.at("conditioned_prefix_frames") == 1,
              "video continuation reports the generated clip and its conditioned prefix");
        request["request"] = {
            {"prompt", "Continue"}, {"image_path", one.string()}, {"num_frames", 3}};
        run();
        request["request"] = {{"prompt", "Continue"}};
        run(false);

        select("text_to_mesh", "point_cloud_fixture", "generate_mesh",
               {{"prompt", "colored triangle"}});
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto receipt = run();
            summary = receipt.at("output_summary");
            check(receipt.at("observations").size() == 2 && summary.at("generated_meshes") == 1 &&
                      summary.at("vertices") == 3 && summary.at("triangles") == 1 &&
                      summary.at("colored_vertices") == 3,
                  "mesh generation counts the generated mesh and its geometry");
        }
        request["measurement"]["asset_loading_included"] = false;
        request["request"] = {{"prompt", "invalid index"}};
        run(false);
        request["request"] = {{"prompt", "chair"}, {"seed", 1}};
        run(false);

        select("temporal_span", "video_fixture", "ground_video",
               {{"frame_paths", {one.string(), zero.string()}},
                {"query", "find it"},
                {"duration_seconds", 4.0},
                {"timestamps_seconds", {0.0, 1.0}}});
        request["selected_task"] = "text_video_to_temporal_span";
        for (const bool include_assets : {false, true}) {
            request["measurement"]["asset_loading_included"] = include_assets;
            const auto receipt = run();
            summary = receipt.at("output_summary");
            check(receipt.at("observations").size() == 2 && summary.at("grounded_queries") == 1 &&
                      summary.at("query") == "find it" && summary.at("start_seconds") == 1.0 &&
                      summary.at("end_seconds") == 3.0,
                  "video grounding returns the span of one query per call");
        }
        request["measurement"]["asset_loading_included"] = false;
        request["request"] = {{"image_path", one.string()},
                              {"num_frames", 2},
                              {"query", "find it"},
                              {"duration_seconds", 4.0}};
        summary = run().at("output_summary");
        check(summary.at("end_seconds") == 4.0, "a repeated still image forms an untimed clip");
        request["request"]["duration_seconds"] = 0.0;
        run(false);
        request["request"].erase("duration_seconds");
        run(false);
        request.erase("selected_task");
        std::filesystem::remove(embedding);
        std::filesystem::remove(speech);
        unknown_logits_identity(argv[1], runtime);
        std::cout << (failures ? "FAILED\n" : "ALL PASSED\n");
        return failures ? 1 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
