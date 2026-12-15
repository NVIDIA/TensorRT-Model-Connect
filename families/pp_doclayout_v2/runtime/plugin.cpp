/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pp_doclayout_v2/runtime/inference.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/perception.h"

#include <algorithm>
#include <stdexcept>
#include <string>

namespace trtmc::pp_doclayout_v2 {
namespace {

class Pipeline final : public IDocumentLayout,
                       public internal::IModel,
                       public internal::IImageToBoxes {
  public:
    explicit Pipeline(const FamilyContext& context)
        : primary_(primary_task(context)), inference_(context) {}

    const char* task() const noexcept override { return primary_.c_str(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::IImageToBoxes>(*this)};
    }

    DocumentLayoutResult analyze_layout(const float* image, int height, int width) override {
        auto [candidates, ranks] = inference_.run(image, height, width, true);
        std::stable_sort(
            candidates.begin(), candidates.end(),
            [&ranks](const auto& a, const auto& b) { return ranks[a.slot] < ranks[b.slot]; });
        DocumentLayoutResult result{{}, height, width};
        result.regions.reserve(candidates.size());
        for (const auto& candidate : candidates)
            result.regions.push_back({candidate.box, {}});
        return result;
    }

    internal::DetectedBoxesResult run(const internal::ImageToBoxesRequest& request,
                                      internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("PP-DocLayoutV2 has no runtime configuration");
        const auto& image = request.image;
        if (image.format != internal::ImageFormat::Float32 || image.channels != 3 || !image.data ||
            image.height == 0 || image.width == 0 || image.height > kMaxImageSide ||
            image.width > kMaxImageSide ||
            image.byte_size !=
                static_cast<std::size_t>(image.height) * image.width * 3 * sizeof(float))
            throw std::invalid_argument("PP-DocLayoutV2 requires a contiguous RGB float32 image");
        const auto height = static_cast<int>(image.height);
        const auto width = static_cast<int>(image.width);
        const auto output =
            inference_.run(static_cast<const float*>(image.data), height, width, false);
        internal::DetectedBoxesResult result{{}, height, width};
        result.boxes.reserve(output.first.size());
        for (const auto& candidate : output.first)
            result.boxes.push_back(candidate.box);
        return result;
    }

  private:
    static std::string primary_task(const FamilyContext& context) {
        if (context.kv_cache_size_bytes != 0)
            throw std::invalid_argument("pp_doclayout_v2 does not support --kv-cache-size");
        const auto& task = context.reader.info().task;
        if (task != IDocumentLayout::kTask && task != internal::IImageToBoxes::kTask)
            throw std::invalid_argument("PP-DocLayoutV2 bundle has an unsupported Task");
        return task;
    }

    const std::string primary_;
    Inference inference_;
};

} // namespace
} // namespace trtmc::pp_doclayout_v2

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    return new trtmc::pp_doclayout_v2::Pipeline(context);
}
