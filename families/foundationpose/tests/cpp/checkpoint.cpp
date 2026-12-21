/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "checkpoint.h"

#include "trtmc/tracking.hpp"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
std::vector<float> read(const std::filesystem::path& path, std::size_t count) {
    std::vector<float> data(count);
    std::ifstream stream(path, std::ios::binary);
    stream.read(reinterpret_cast<char*>(data.data()),
                static_cast<std::streamsize>(count * sizeof(float)));
    if (!stream || stream.peek() != std::char_traits<char>::eof())
        throw std::runtime_error("invalid qualification capture: " + path.string());
    return data;
}
struct Batch {
    std::vector<float> poses, rendered, observed;
    std::uint32_t stage;
    std::size_t iteration;
    foundationpose_batch view() const {
        return {poses.data(),      rendered.data(), observed.data(),
                poses.size() / 16, stage,           iteration};
    }
    trtmc::PoseCrops provide(const trtmc::PoseCropQuery& query) const {
        require(query.poses.count == poses.size() / 16 && query.iteration == iteration &&
                    static_cast<std::uint32_t>(query.stage) == stage &&
                    query.poses.values.size() == poses.size() &&
                    std::equal(poses.begin(), poses.end(), query.poses.values.data()),
                "provider did not receive the reference poses, stage and iteration");
        return {rendered, observed, query.poses.count, 160, 160, 6};
    }
};
void matches(const trtmc::RefinedPosesResult& result, const std::vector<float>& poses,
             const std::vector<float>& scores, std::int64_t best) {
    const auto view = result.view();
    require(view.refined_poses.value_count == poses.size() &&
                view.refined_poses.count == poses.size() / 16 &&
                view.score_count == scores.size() &&
                std::equal(poses.begin(), poses.end(), view.refined_poses.values) &&
                (scores.empty() || std::equal(scores.begin(), scores.end(), view.scores)) &&
                view.best_index == best && view.all_poses_rigid,
            "public result differs from the original family qualification");
}
void check(const char* bundle, const char* runtime, const std::filesystem::path& dir,
           std::size_t count, std::size_t iterations, float diameter) {
    require(count >= 1 && count <= 252 && iterations >= 1 && iterations <= 10,
            "qualification capture exceeds the model profile");
    std::vector<Batch> batches;
    const auto candidates = read(dir / "candidate_poses.f32", count * 16);
    const auto refined = read(dir / "trt_refined_poses.f32", count * 16);
    const auto scores = read(dir / "trt_scores.f32", count);
    const auto tracked = read(dir / "tracking_result.f32", 16);
    const auto best = std::max_element(scores.begin(), scores.end()) - scores.begin();
    constexpr std::size_t crop_size = 160 * 160 * 6;
    for (std::size_t i = 0; i <= iterations; ++i) {
        const bool scoring = i == iterations;
        const auto suffix = (scoring ? "scoring-" : "refinement-") + std::to_string(i) + ".f32";
        batches.push_back({read(dir / ("query_poses." + suffix), count * 16),
                           read(dir / ("rendered_features." + suffix), count * crop_size),
                           read(dir / ("observed_features." + suffix), count * crop_size),
                           scoring ? TRTMC_POSE_CROP_SCORING : TRTMC_POSE_CROP_REFINEMENT, i});
    }
    require(candidates == batches.front().poses, "first query differs from initial candidates");
    Batch update{{refined.begin() + best * 16, refined.begin() + (best + 1) * 16},
                 read(dir / "tracking_rendered.f32", crop_size),
                 read(dir / "tracking_observed.f32", crop_size),
                 TRTMC_POSE_CROP_REFINEMENT,
                 0};

    std::vector<foundationpose_batch> views;
    for (const auto& batch : batches)
        views.push_back(batch.view());
    const foundationpose_capture capture{views.data(),   views.size(),  update.view(),
                                         refined.data(), scores.data(), tracked.data(),
                                         best,           diameter};
    require(foundationpose_check_c(bundle, runtime, &capture), "public C11 client failed");

    trtmc::LoadOptions load;
    load.runtime_root = runtime;
    auto model = trtmc::Model::load(bundle, load);
    std::size_t cursor = 0;
    const trtmc::PoseHypothesesCropsToRefinedPosesRequest input{
        {{candidates.data(), candidates.size()}, count},
        diameter,
        [&](const trtmc::PoseCropQuery& query) { return batches.at(cursor++).provide(query); }};
    const trtmc::Config config{{"refinement_iterations", static_cast<std::int64_t>(iterations)}};
    auto retained = model.task<trtmc::PoseHypothesesCropsToRefinedPoses>().run(input, config);
    require(cursor == batches.size(), "incomplete refinement callback sequence");
    auto task = model.task<trtmc::CropPoseTracking>();
    auto session = task.create();
    cursor = 0;
    matches(session.initialize(input, config), refined, scores, best);
    require(cursor == batches.size(), "incomplete tracking initialization callback sequence");
    const trtmc::PoseCropsProvider next = [&](const trtmc::PoseCropQuery& query) {
        return update.provide(query);
    };
    const trtmc::Config unscored{{"score_hypotheses", false}};
    matches(session.track(next, unscored), tracked, {}, 0);
    session.reset();
    session.close();
    auto other = task.create();
    bool uninitialized = false;
    try {
        (void)other.track(next, unscored);
    } catch (const trtmc::Error& error) {
        uninitialized = error.code() == TRTMC_INVALID_ARGUMENT;
    }
    require(uninitialized, "new tracking session inherited a pose");
    cursor = 0;
    matches(other.initialize(input, config), refined, scores, best);
    other.close();
    matches(retained, refined, scores, best);
    std::cout << TRTMC_TASK_POSE_HYPOTHESES_CROPS_TO_REFINED_POSES << '\n'
              << TRTMC_TASK_CROP_POSE_TRACKING << '\n';
}
} // namespace
int main(int argc, char** argv) {
    if (argc != 7)
        return 2;
    try {
        check(argv[1], argv[2], argv[3], std::stoul(argv[4]), std::stoul(argv[5]),
              std::stof(argv[6]));
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
