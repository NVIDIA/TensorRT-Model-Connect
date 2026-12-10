/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "pipeline.h"

#include <array>
#include <stdexcept>
#include <string_view>

namespace {

using namespace trtmc::cosmos2_5;

class RejectPrompt final : public Guardrails {
  public:
    void check_prompt(std::string_view prompt) override {
        if (prompt != "test prompt") {
            throw std::logic_error("Safety checker received the wrong prompt");
        }
        throw std::runtime_error("rejected");
    }

    void check_video(trtmc::ImageResult&) override {
        throw std::logic_error("Video safety check ran before generation");
    }
};

} // namespace

int main() {
    Geometry geometry{5, 16, 16, {}, {}};
    geometry.stddev.fill(1.0F);
    auto loader = [](const char*) -> std::unique_ptr<trtmc::ITrtModule> {
        throw std::logic_error("Generation began before the prompt was accepted");
    };
    auto tokens = [](std::string_view) -> std::vector<std::int32_t> {
        throw std::logic_error("Tokenization began before the prompt was accepted");
    };
    auto edges = [](trtmc::internal::VideoView, const Geometry&) -> std::vector<float> {
        throw std::logic_error("Preprocessing began before the prompt was accepted");
    };
    bool failed_closed = false;
    try {
        Pipeline pipeline(geometry, loader, tokens, edges, nullptr);
    } catch (const std::invalid_argument&) {
        failed_closed = true;
    }
    if (!failed_closed) {
        throw std::logic_error("The C++ Task accepted a missing safety checker");
    }

    Pipeline pipeline(geometry, loader, tokens, edges, std::make_unique<RejectPrompt>(),
                      "Reference negative conditioning");
    const auto bindings = pipeline.task_bindings();
    const auto* negative =
        trtmc::internal::find_config_field(bindings.at(0).fields, "negative_prompt");
    if (!negative || !negative->default_value ||
        std::get<std::string_view>(*negative->default_value) != "Reference negative conditioning") {
        throw std::logic_error("The native task must expose the bundle default negative prompt");
    }
    std::array<trtmc::internal::ImageView, 5> source;
    try {
        pipeline.run({{{source.data(), source.size()}, {}}, "test prompt"}, {});
    } catch (const std::runtime_error& err) {
        if (std::string_view(err.what()) == "rejected") {
            return 0;
        }
        throw;
    }
    throw std::logic_error("The C++ Task accepted a rejected prompt");
}
