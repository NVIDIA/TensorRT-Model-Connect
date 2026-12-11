/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "mesh.h"
#include "tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <nlohmann/json.hpp>
#include <random>
#include <stdexcept>

namespace trtmc::shap_e {
namespace {

constexpr int kEmbeddingSize = 768;
constexpr int kNumLatents = 1024;
constexpr int kLatentDim = 1024;
constexpr int kLatentSize = kNumLatents * kLatentDim;
constexpr int kSteps = 8;
constexpr std::array<int, 4> kWeightDims{93, 256, 256, 256};
constexpr std::array<const char*, 4> kWeightNames{"weight_0", "weight_1", "weight_2", "weight_3"};

const internal::ConfigField kFields[] = {
    {"seed", internal::ConfigKind::I64, internal::ConfigValue{int64_t{0}},
     "Seed for the initial Gaussian latent"},
    {"guidance_scale", internal::ConfigKind::F64, internal::ConfigValue{4.0},
     "Classifier-free guidance from 1 through 16"},
};

struct RuntimeConfig {
    std::array<float, 2 * kSteps> sigmas;
    std::array<float, 2 * kSteps - 1> timesteps;
    float initial_sigma;
    MeshCases cases;
};

RuntimeConfig load_config(const BundleReader& bundle) {
    const auto bytes = bundle.read_section("runtime.json");
    const auto json = nlohmann::json::parse(bytes.begin(), bytes.end());
    RuntimeConfig config{json.at("sigmas"), json.at("timesteps"), json.at("initial_sigma"),
                         json.at("cases")};
    if (!std::isfinite(config.initial_sigma) || config.initial_sigma <= 0 ||
        config.sigmas.back() != 0)
        throw std::invalid_argument("Shap-E bundle has an invalid noise schedule");
    for (size_t i = 0; i < config.timesteps.size(); ++i) {
        if (!std::isfinite(config.timesteps[i]) || !std::isfinite(config.sigmas[i]) ||
            config.sigmas[i] <= 0 || config.sigmas[i] < config.sigmas[i + 1])
            throw std::invalid_argument("Shap-E bundle has invalid sampling coefficients");
    }
    for (const auto& edges : config.cases) {
        if (edges.size() % 3 || edges.size() > 15 ||
            std::any_of(edges.begin(), edges.end(), [](int edge) { return edge < 0 || edge > 11; }))
            throw std::invalid_argument("Shap-E bundle has an invalid marching cubes table");
    }
    return config;
}

std::unique_ptr<Tokenizer> load_tokenizer(const BundleReader& bundle) {
    const auto bytes = bundle.read_section("tokenizer.json");
    return std::make_unique<Tokenizer>(std::string_view(bytes.data(), bytes.size()));
}

std::unique_ptr<ITrtModule> load_module(const FamilyContext& context, const char* name) {
    const auto bytes = context.reader.read_section(name);
    auto module = context.backend.create_module(bytes.data(), bytes.size(), {});
    if (!module || !module->ok())
        throw std::runtime_error(std::string("Shap-E could not load ") + name);
    return module;
}

std::vector<float> output(const TensorMap& tensors, const char* name, size_t count) {
    const auto& tensor = tensors.at(name);
    if (!tensor.data || tensor.dtype != DType::kFloat32 || tensor.numel() != count)
        throw std::runtime_error(std::string("Invalid Shap-E tensor: ") + name);
    const auto* values = static_cast<const float*>(tensor.data);
    if (!std::all_of(values, values + count, [](float value) { return std::isfinite(value); }))
        throw std::runtime_error(std::string("Nonfinite Shap-E tensor: ") + name);
    return {values, values + count};
}

std::vector<float> initial_sample(uint32_t seed, float sigma) {
    std::mt19937 generator(seed);
    std::vector<float> sample(kLatentSize);
    constexpr double inverse_range = 1.0 / 4294967296.0;
    constexpr double tau = 6.2831853071795864769;
    for (size_t i = 0; i < sample.size(); i += 2) {
        const double u = (generator() + 0.5) * inverse_range;
        const double angle = tau * ((generator() + 0.5) * inverse_range);
        const double radius = std::sqrt(-2 * std::log(u));
        sample[i] = static_cast<float>(radius * std::cos(angle)) * sigma;
        sample[i + 1] = static_cast<float>(radius * std::sin(angle)) * sigma;
    }
    return sample;
}

std::vector<float> predicted(ITrtModule& prior, const std::vector<float>& sample,
                             std::vector<float>& embedding, float sigma, float timestep) {
    const float normalization = std::sqrt(sigma * sigma + 1.0F);
    std::vector<float> scaled(kLatentSize * 2);
    std::transform(sample.begin(), sample.end(), scaled.begin(),
                   [normalization](float value) { return value / normalization; });
    std::copy_n(scaled.begin(), kLatentSize, scaled.begin() + kLatentSize);
    return output(
        prior.forward({{"latents", {scaled.data(), {2, kNumLatents, kLatentDim}, DType::kFloat32}},
                       {"timestep", {&timestep, {1}, DType::kFloat32}},
                       {"embedding", {embedding.data(), {2, kEmbeddingSize}, DType::kFloat32}}}),
        "predicted_sample", 2 * kLatentSize);
}

std::vector<float> denoise(ITrtModule& prior, std::vector<float>& embedding,
                           const RuntimeConfig& cfg, uint32_t seed, float guidance) {
    auto sample = initial_sample(seed, cfg.initial_sigma);
    std::vector<float> previous(kLatentSize), derivative(kLatentSize);
    for (size_t step = 0; step < cfg.timesteps.size(); ++step) {
        const float sigma = cfg.sigmas[step];
        const auto prediction = predicted(prior, sample, embedding, sigma, cfg.timesteps[step]);
        const bool corrector = step % 2 != 0;
        const float delta = corrector ? sigma - cfg.sigmas[step - 1] : cfg.sigmas[step + 1] - sigma;
        for (size_t i = 0; i < sample.size(); ++i) {
            const float unconditional = prediction[i];
            const float conditioned = prediction[kLatentSize + i];
            const float estimate =
                std::clamp(unconditional + guidance * (conditioned - unconditional), -1.0F, 1.0F);
            const float slope = (sample[i] - estimate) / sigma;
            if (corrector) {
                sample[i] = previous[i] + 0.5F * (derivative[i] + slope) * delta;
            } else {
                previous[i] = sample[i];
                derivative[i] = slope;
                sample[i] += slope * delta;
            }
        }
    }
    return sample;
}

using Weights = std::array<std::vector<float>, kWeightDims.size()>;

Weights project(ITrtModule& projection, std::vector<float>& latent) {
    const auto tensors = projection.forward(
        {{"latents", {latent.data(), {1, kNumLatents, kLatentDim}, DType::kFloat32}}});
    Weights weights;
    for (size_t i = 0; i < weights.size(); ++i)
        weights[i] = output(tensors, kWeightNames[i], 256 * kWeightDims[i]);
    return weights;
}

std::vector<float> query(ITrtModule& field, Weights& weights, std::vector<float>& positions) {
    TensorMap inputs{{"positions", {positions.data(), {kFieldBatch, 3}, DType::kFloat32}}};
    for (size_t i = 0; i < weights.size(); ++i)
        inputs.emplace(kWeightNames[i],
                       Tensor{weights[i].data(), {256, kWeightDims[i]}, DType::kFloat32});
    return output(field.forward(inputs), "sdf_and_rgb", kFieldBatch * 4);
}

std::array<int, 3> voxel(int index) {
    return {index / (kFieldGrid * kFieldGrid), (index / kFieldGrid) % kFieldGrid,
            index % kFieldGrid};
}

std::vector<float> signed_distance(ITrtModule& field, Weights& weights) {
    constexpr int volume = kFieldGrid * kFieldGrid * kFieldGrid;
    static_assert(volume % kFieldBatch == 0);
    std::vector<float> distance(kPaddedVolume, -1.0F);
    std::vector<float> positions(kFieldBatch * 3);
    for (int begin = 0; begin < volume; begin += kFieldBatch) {
        for (int i = 0; i < kFieldBatch; ++i) {
            const auto pos = voxel(begin + i);
            for (int axis = 0; axis < 3; ++axis)
                positions[i * 3 + axis] =
                    (static_cast<float>(pos[axis]) / (kFieldGrid - 1)) * 2 - 1;
        }
        const auto samples = query(field, weights, positions);
        for (int i = 0; i < kFieldBatch; ++i) {
            const auto pos = voxel(begin + i);
            const auto index = ((pos[0] + 1) * kPaddedGrid + pos[1] + 1) * kPaddedGrid + pos[2] + 1;
            distance[index] = samples[i * 4];
        }
    }
    return distance;
}

float linear_color(float value) {
    return value <= 0.04045F ? value / 12.92F : std::pow((value + 0.055F) / 1.055F, 2.4F);
}

void texture(ITrtModule& field, Weights& weights, internal::TriangleMesh& mesh) {
    const size_t count = mesh.vertices_xyz.size() / 3;
    mesh.vertex_rgb.resize(mesh.vertices_xyz.size());
    std::vector<float> positions(kFieldBatch * 3);
    for (size_t start = 0; start < count; start += kFieldBatch) {
        const auto batch = std::min<size_t>(kFieldBatch, count - start);
        std::copy_n(mesh.vertices_xyz.data() + start * 3, batch * 3, positions.data());
        const auto samples = query(field, weights, positions);
        for (size_t i = 0; i < batch; ++i)
            for (size_t channel = 0; channel < 3; ++channel)
                mesh.vertex_rgb[(start + i) * 3 + channel] =
                    linear_color(samples[i * 4 + 1 + channel]);
    }
}

class Pipeline final : public internal::IModel, public internal::ITextToMesh {
  public:
    explicit Pipeline(const FamilyContext& context)
        : tokenizer_(load_tokenizer(context.reader)), config_(load_config(context.reader)),
          text_(load_module(context, "text_encoder.plan")),
          prior_(load_module(context, "prior.plan")),
          projection_(load_module(context, "projection.plan")),
          field_(load_module(context, "field.plan")) {}

    const char* task() const noexcept override { return kTask.data(); }

    std::vector<internal::TaskInstance> task_bindings() override {
        return {internal::bind<internal::ITextToMesh>(*this, kFields)};
    }

    internal::TriangleMesh run(const internal::TextToMeshRequest& input,
                               internal::ConfigView options) override {
        internal::validate_config(kFields, options);
        const auto seed = *internal::config_get<int64_t>(options, kFields, "seed");
        const auto guidance = *internal::config_get<double>(options, kFields, "guidance_scale");
        if (seed < 0 || seed > std::numeric_limits<uint32_t>::max() || !std::isfinite(guidance) ||
            guidance < 1 || guidance > 16)
            throw std::invalid_argument("Shap-E seed or guidance is outside the documented range");
        auto ids = tokenizer_->encode(input.prompt);
        auto embedding =
            output(text_->forward({{"token_ids", {ids.data(), {1, kTextLength}, DType::kInt32}}}),
                   "embedding", 2 * kEmbeddingSize);
        auto latent = denoise(*prior_, embedding, config_, static_cast<uint32_t>(seed),
                              static_cast<float>(guidance));
        auto weights = project(*projection_, latent);
        const auto distance = signed_distance(*field_, weights);
        auto mesh = polygonize({distance.data(), distance.size()}, config_.cases);
        texture(*field_, weights, mesh);
        return mesh;
    }

  private:
    std::unique_ptr<Tokenizer> tokenizer_;
    RuntimeConfig config_;
    std::unique_ptr<ITrtModule> text_, prior_, projection_, field_;
};

} // namespace
} // namespace trtmc::shap_e

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.kv_cache_size_bytes != 0)
        throw std::invalid_argument("shap_e does not support --kv-cache-size");
    return new trtmc::shap_e::Pipeline(context);
}
