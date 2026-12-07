/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/swin2sr/runtime/contract.h"
#include "trtmc/internal/image.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace trtmc::swin2sr {
namespace {

using EditTask = internal::IImagesTextToImageEdit;

const float* validate_input(const internal::ImageView& image, Geometry geometry) {
    if (image.height != static_cast<std::uint32_t>(geometry.height) ||
        image.width != static_cast<std::uint32_t>(geometry.width))
        throw std::invalid_argument("swin2sr input must match the bundle's build dimensions");
    const auto bytes =
        static_cast<std::size_t>(geometry.height) * geometry.width * 3 * sizeof(float);
    if (image.format != internal::ImageFormat::Float32 || image.channels != 3 ||
        image.data == nullptr || image.byte_size != bytes)
        throw std::invalid_argument("swin2sr requires contiguous float32 RGB input");
    return static_cast<const float*>(image.data);
}

class Pipeline final : public internal::IModel, public internal::IImagesTextToImageEdit {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, Geometry geometry)
        : engine_(std::move(engine)), geometry_(geometry) {}

    const char* task() const noexcept override { return EditTask::kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<EditTask>(*this)};
    }

    ImageResult run(const internal::ImagesTextToImageEditRequest& request,
                    internal::ConfigView config) override {
        if (!config.empty())
            throw internal::ConfigError("swin2sr has no runtime configuration");
        if (request.images.size() != 1 || !request.prompt.empty() ||
            !request.initial_latents.empty())
            throw std::invalid_argument(
                "swin2sr requires one image, an empty prompt and no latents");
        auto planar = prepare_image(validate_input(request.images[0], geometry_), geometry_);
        const int height = geometry_.padded_height();
        const int width = geometry_.padded_width();
        const Tensor input{planar.data(), {1, 3, height, width}, DType::kFloat32};
        const std::vector<std::int64_t> shape{1, 3, kScale * height, kScale * width};

        const auto outputs = engine_->forward({{"pixel_values", input}});
        const auto& output = outputs.at("reconstruction");
        if (output.dtype != DType::kFloat32 || output.shape != shape)
            throw std::runtime_error(
                "swin2sr engine reconstruction has an unexpected shape or dtype");
        return unpack_image(static_cast<const float*>(output.data), geometry_);
    }

  private:
    std::unique_ptr<ITrtModule> engine_;
    Geometry geometry_;
};

std::vector<char> require_section(const BundleReader& bundle, const char* name) {
    const auto* section = bundle.find_section(name);
    if (section == nullptr || section->length == 0)
        throw std::runtime_error(std::string("swin2sr bundle requires section ") + name);
    return bundle.read_section(name);
}

} // namespace
} // namespace trtmc::swin2sr

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc;
    using namespace trtmc::swin2sr;
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("swin2sr does not support --kv-cache-size");
    if (context.reader.info().task != EditTask::kTask)
        throw std::invalid_argument("swin2sr requires task images_text_to_image_edit");
    const auto raw_config = require_section(context.reader, "runtime.json");
    const auto geometry = parse_geometry(std::string_view(raw_config.data(), raw_config.size()));
    const auto plan = require_section(context.reader, "model.plan");
    auto engine = context.backend.create_module(plan.data(), plan.size(), ModuleCreateOptions{});
    if (!engine || !engine->ok())
        throw std::runtime_error("swin2sr engine failed to load");
    validate_bindings(engine->input_info(), engine->output_info(), geometry);
    return new Pipeline(std::move(engine), geometry);
}
