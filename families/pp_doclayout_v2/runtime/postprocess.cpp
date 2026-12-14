/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/pp_doclayout_v2/runtime/postprocess.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>

namespace trtmc::pp_doclayout_v2 {
namespace {

struct Kernel {
    std::array<int, 4> indices;
    std::array<double, 4> weights;
};

double cubic(double x) {
    constexpr double a = -0.75;
    x = std::abs(x);
    if (x < 1)
        return ((a + 2) * x - (a + 3)) * x * x + 1;
    return ((a * x - 5 * a) * x + 8 * a) * x - 4 * a;
}

std::array<Kernel, kImageSize> resize_kernels(int input_length) {
    const double scale = static_cast<double>(input_length) / kImageSize;
    std::array<Kernel, kImageSize> kernels{};
    for (int index = 0; index < kImageSize; ++index) {
        // Torchvision uses half-pixel coordinates and border replication for
        // the non-antialiased bicubic path on the checkpoint's image processor.
        const double center = (index + 0.5) * scale - 0.5;
        const int first = static_cast<int>(std::floor(center)) - 1;
        for (int tap = 0; tap < 4; ++tap) {
            const int source = first + tap;
            kernels[index].indices[tap] = std::clamp(source, 0, input_length - 1);
            kernels[index].weights[tap] = cubic(source - center);
        }
    }
    return kernels;
}

std::uint8_t u8_pixel(double pixel) {
    pixel = std::clamp(pixel, 0.0, 255.0);
    const int floor = static_cast<int>(pixel);
    const double fraction = pixel - floor;
    return static_cast<std::uint8_t>(floor + (fraction > 0.5 || (fraction == 0.5 && floor % 2)));
}

float probability(float logit) {
    // Avoid the overflow in exp(-logit) at the negative tail.
    const float term = std::exp(-std::abs(logit));
    return logit < 0 ? term / (1 + term) : 1 / (1 + term);
}

void check_dimensions(const float* rgb, int height, int width) {
    if (!rgb || height < 1 || width < 1 || height > kMaxImageSide || width > kMaxImageSide ||
        static_cast<std::size_t>(height) * width > (64U << 20))
        throw std::invalid_argument("PP-DocLayoutV2 invalid RGB image dimensions");
}

DetectionBox detection_box(std::span<const float> values) {
    const auto cx = values[0], cy = values[1], dx = 0.5F * values[2], dy = 0.5F * values[3];
    return {cx - dx, cy - dy, cx + dx, cy + dy};
}

void write_geometry(OrderInputs& out, DetectionBox box, std::size_t slot) {
    const auto x1 = std::clamp(box.x_min * 1000.F, 0.F, 1000.F);
    const auto y1 = std::clamp(box.y_min * 1000.F, 0.F, 1000.F);
    const auto x2 = std::clamp(box.x_max * 1000.F, 0.F, 1000.F);
    const auto y2 = std::clamp(box.y_max * 1000.F, 0.F, 1000.F);
    const auto ix1 = static_cast<std::int32_t>(x1), iy1 = static_cast<std::int32_t>(y1);
    const auto ix2 = static_cast<std::int32_t>(x2), iy2 = static_cast<std::int32_t>(y2);
    const std::array indices{ix1, iy1, ix2, iy2, iy2 - iy1, ix2 - ix1};
    std::copy(indices.begin(), indices.end(), out.spatial_ids.begin() + 6 * slot);
    out.centers[2 * slot] = (x1 + x2) * 0.5F;
    out.centers[2 * slot + 1] = (y1 + y2) * 0.5F;
    out.extents[2 * slot] = std::max(1e-3F, x2 - x1);
    out.extents[2 * slot + 1] = std::max(1e-3F, y2 - y1);
}

} // namespace

std::vector<float> prepare_image(const float* rgb, int height, int width) {
    check_dimensions(rgb, height, width);
    const auto values = static_cast<std::size_t>(height) * width * 3;
    std::vector<std::uint8_t> bytes(values);
    for (std::size_t index = 0; index < values; ++index) {
        const float pixel = rgb[index];
        if (!std::isfinite(pixel) || pixel < 0.F || pixel > 1.F)
            throw std::invalid_argument("PP-DocLayoutV2 expects finite RGB values in [0, 1]");
        bytes[index] = u8_pixel(pixel * 255.);
    }
    const auto horizontal = resize_kernels(width);
    const auto vertical = resize_kernels(height);
    std::vector<std::uint8_t> rows(static_cast<std::size_t>(height) * kImageSize * 3);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < kImageSize; ++x) {
            const auto& kernel = horizontal[x];
            for (int c = 0; c < 3; ++c) {
                double value = 0;
                for (std::size_t j = 0; j < kernel.weights.size(); ++j)
                    value +=
                        kernel.weights[j] *
                        bytes[(static_cast<std::size_t>(y) * width + kernel.indices[j]) * 3 + c];
                rows[(static_cast<std::size_t>(y) * kImageSize + x) * 3 + c] = u8_pixel(value);
            }
        }
    }
    constexpr std::size_t plane = kImageSize * kImageSize;
    std::vector<float> result(3 * plane);
    for (int y = 0; y < kImageSize; ++y) {
        const auto& kernel = vertical[y];
        for (int x = 0; x < kImageSize; ++x) {
            for (int c = 0; c < 3; ++c) {
                double value = 0;
                for (std::size_t j = 0; j < kernel.weights.size(); ++j)
                    value +=
                        kernel.weights[j] * rows[((kernel.indices[j]) * kImageSize + x) * 3 + c];
                result[c * plane + y * kImageSize + x] = u8_pixel(value) * (1.F / 255.F);
            }
        }
    }
    return result;
}

Regions prepare_regions(std::span<const float> logits, std::span<const float> boxes,
                        std::span<const float, kClasses> thresholds,
                        std::span<const std::int32_t, kClasses> mapping) {
    if (logits.size() != kQueries * kClasses || boxes.size() != kQueries * 4 ||
        !std::ranges::all_of(logits, [](float value) { return std::isfinite(value); }) ||
        !std::ranges::all_of(boxes, [](float v) { return v >= 0.F && v <= 1.F; }))
        throw std::invalid_argument("PP-DocLayoutV2 detector returned invalid logits or boxes");

    std::array<int, kQueries> classes{};
    std::array<bool, kQueries> valid{};
    std::array<std::size_t, kQueries> indices{};
    std::iota(indices.begin(), indices.end(), 0);
    for (const auto index : indices) {
        const auto values = logits.subspan(index * kClasses, kClasses);
        const auto best = std::ranges::max_element(values);
        classes[index] = static_cast<int>(best - values.begin());
        valid[index] = probability(*best) >= thresholds[classes[index]];
    }
    // The official CPU reference uses an unstable descending argsort of the
    // validity mask. Equal entries can change places before position encoding.
    std::sort(indices.begin(), indices.end(),
              [&valid](std::size_t left, std::size_t right) { return valid[left] > valid[right]; });

    Regions result;
    auto& inputs = result.order;
    inputs.token_ids.fill(1);
    inputs.position_ids.fill(1);
    inputs.label_ids.fill(mapping[0]);
    inputs.extents.fill(1e-3F);
    inputs.attention_mask.fill(std::numeric_limits<float>::lowest());
    inputs.token_ids[0] = 0;
    const auto detected = static_cast<std::size_t>(std::ranges::count(valid, true));
    for (std::size_t token = 0; token <= detected + 1; ++token) {
        inputs.position_ids[token] = static_cast<std::int32_t>(token + 2);
        inputs.attention_mask[token] = 0.F;
    }
    inputs.token_ids[detected + 1] = 2;

    for (std::size_t slot = 0; slot < indices.size(); ++slot) {
        const auto index = indices[slot];
        auto box = detection_box(boxes.subspan(index * 4, 4));
        if (valid[index]) {
            inputs.token_ids[slot + 1] = 3;
            inputs.label_ids[slot] = mapping[classes[index]];
            write_geometry(inputs, box, slot + 1);
        }
        const auto scores = logits.subspan(index * kClasses, kClasses);
        for (std::size_t label = 0; label < scores.size(); ++label) {
            const float score = probability(scores[label]);
            if (score >= 0.5F) {
                box.score = score;
                box.class_id = static_cast<std::int32_t>(label);
                result.candidates.push_back({box, slot});
            }
        }
    }
    std::stable_sort(
        result.candidates.begin(), result.candidates.end(),
        [](const Candidate& a, const Candidate& b) { return a.box.score > b.box.score; });
    if (result.candidates.size() > kQueries)
        result.candidates.resize(kQueries);
    return result;
}

std::vector<std::size_t> reading_ranks(std::span<const float> logits, std::size_t queries) {
    if (queries > kQueries || logits.size() != queries * queries)
        throw std::invalid_argument("PP-DocLayoutV2 invalid reading-order tensor shape");
    std::vector<double> votes(queries);
    for (std::size_t i = 0; i < queries; ++i) {
        for (std::size_t j = i + 1; j < queries; ++j) {
            const auto logit = logits[i * queries + j];
            if (!std::isfinite(logit))
                throw std::runtime_error("PP-DocLayoutV2 non-finite reading-order logit");
            votes[j] += probability(logit);
            votes[i] += probability(-logit);
        }
    }
    std::vector<std::size_t> indices(queries), ranks(queries);
    std::iota(indices.begin(), indices.end(), 0);
    std::stable_sort(indices.begin(), indices.end(),
                     [&votes](auto left, auto right) { return votes[left] < votes[right]; });
    for (std::size_t i = 0; i < queries; ++i)
        ranks[indices[i]] = i;
    return ranks;
}

DetectionBox scale_box(DetectionBox box, int height, int width) {
    box.x_min *= static_cast<float>(width);
    box.y_min *= static_cast<float>(height);
    box.x_max *= static_cast<float>(width);
    box.y_max *= static_cast<float>(height);
    return box;
}

} // namespace trtmc::pp_doclayout_v2
