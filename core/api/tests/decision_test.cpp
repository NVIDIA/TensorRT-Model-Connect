/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/trtmc.hpp"

#include <fstream>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
std::string bundle(const std::string& root, const std::string& name, std::string_view task) {
    const auto path = root + "/" + name + ".bundle";
    const std::string json = "{\"format\":1,\"family\":\"decision_fixture\",\"task\":\"" +
                             std::string(task) + "\",\"backend\":\"fake\",\"sections\":{}}";
    std::ofstream out(path, std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.write("BUNDLE\1\0", 8);
    for (unsigned shift = 0; shift < 64; shift += 8)
        out.put(static_cast<char>(static_cast<uint64_t>(json.size()) >> shift));
    out << json;
    return path;
}
template <class F>
void rejects(F&& f, trtmc_status expected) {
    try {
        f();
    } catch (const trtmc::Error& e) {
        check(e.code() == expected, "unexpected error code");
        return;
    }
    throw std::runtime_error("expected request rejection");
}
} // namespace
int main(int argc, char** argv) {
    using namespace trtmc;
    try {
        if (argc != 2)
            return 2;
        LoadOptions load;
        load.runtime_root = argv[1];
        auto plain = Model::load(
            bundle(argv[1], "decision-text-cpp", DecisionRecordToScoredAnswers::kTask), load);
        check(plain.supports<DecisionRecordToScoredAnswers>() &&
                  !plain.supports<VisualDecisionRecordToScoredAnswers>(),
              "text-only discovery");
        auto task = plain.task<DecisionRecordToScoredAnswers>();
        check(task.config_fields().size() == 1, "missing fixture configuration");
        for (auto text : {"\"bad-width\"", "\"bad-number\"", "\"bad-count\""})
            rejects([&] { (void)task.run({text}); }, TRTMC_INTERNAL_ERROR);
        rejects([&] { (void)task.run({"{}"}, {{"max_state_tokens", int64_t{-2}}}); },
                TRTMC_INVALID_CONFIG);
        auto empty = task.run({"{}"});
        check(empty.scores().empty() && empty.input_tokens() == 0 && empty.document() == "{}",
              "empty questions result");
        const std::string record = "{\"opaque\":\"réponse\"}";
        auto result = [&] {
            auto model = Model::load(
                bundle(argv[1], "decision-visual-cpp", VisualDecisionRecordToScoredAnswers::kTask),
                load);
            check(model.supports<DecisionRecordToScoredAnswers>() &&
                      model.supports<VisualDecisionRecordToScoredAnswers>(),
                  "visual discovery");
            auto visual = model.task<VisualDecisionRecordToScoredAnswers>();
            rejects([&] { (void)visual.run({record, {}, {}}); }, TRTMC_INVALID_ARGUMENT);
            const uint8_t a[] = {7, 0, 0}, b[] = {9, 0, 0}, c[] = {11, 0, 0};
            ImageInput i1{Span<const uint8_t>{a}, 1, 1}, i2{Span<const uint8_t>{b}, 1, 1},
                i3{Span<const uint8_t>{c}, 1, 1};
            VideoInput first;
            first.frames = {i2, i3};
            VideoInput second;
            second.frames = {i1};
            return visual.run({record, {i3, i1}, {first, second}},
                              {{"max_state_tokens", int64_t{5}}});
        }();
        check(result.document() == record && result.input_tokens() == 5 &&
                  result.scores().size() == 3,
              "result after model release");
        const auto row = result.scores()[2];
        const std::vector<float> expected{11, 7, 9, 11, 7};
        check(row.logits.size == expected.size() &&
                  std::equal(expected.begin(), expected.end(), row.logits.data),
              "ordered images/clips/frames");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
