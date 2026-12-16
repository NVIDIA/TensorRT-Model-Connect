/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mirage/runtime/proposals.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <set>
#include <stdexcept>
#include <string>

namespace trtmc::mirage {
namespace {

constexpr double kPi = 3.14159265358979323846;

void require_all_finite(const float* data, std::size_t count, const char* name) {
    if (data == nullptr)
        throw std::runtime_error(std::string("mirage ") + name + " pointer is null");
    for (std::size_t i = 0; i < count; ++i) {
        if (!std::isfinite(data[i]))
            throw std::runtime_error(std::string("mirage ") + name + " contains non-finite values");
    }
}

float sigmoid_f(float x) {
    return 1.0F / (1.0F + std::exp(-x));
}

std::vector<Proposal> extract_proposals(const float* det_map, std::int32_t kind, float conf,
                                        std::int32_t max_n, const LetterboxResult& lb,
                                        std::int32_t canvas) {
    const std::int32_t vh8 = (lb.lb_height + 7) / 8;
    const std::int32_t vw8 = (lb.lb_width + 7) / 8;

    struct Peak {
        float logit;
        float score;
        std::int32_t row;
        std::int32_t col;
    };
    std::vector<Peak> peaks;
    for (std::int32_t i = 0; i < vh8; ++i) {
        for (std::int32_t j = 0; j < vw8; ++j) {
            const float v = det_map[(static_cast<std::size_t>(i) * 64 + j) * 10 + kind];
            const float sc = sigmoid_f(v);
            if (sc < conf)
                continue;
            bool is_max = true;
            for (std::int32_t di = -1; di <= 1 && is_max; ++di) {
                for (std::int32_t dj = -1; dj <= 1; ++dj) {
                    if (di == 0 && dj == 0)
                        continue;
                    const std::int32_t a = i + di;
                    const std::int32_t b = j + dj;
                    if (a >= 0 && b >= 0 && a < vh8 && b < vw8 &&
                        det_map[(static_cast<std::size_t>(a) * 64 + b) * 10 + kind] > v) {
                        is_max = false;
                        break;
                    }
                }
            }
            if (is_max)
                peaks.push_back({v, sc, i, j});
        }
    }

    std::stable_sort(peaks.begin(), peaks.end(),
                     [](const Peak& a, const Peak& b) { return a.logit > b.logit; });

    const double cw = static_cast<double>(lb.lb_width) / canvas;
    const double ch = static_cast<double>(lb.lb_height) / canvas;
    std::vector<Proposal> out;
    for (const auto& p : peaks) {
        if (static_cast<std::int32_t>(out.size()) >= max_n)
            break;
        const float* row = det_map + (static_cast<std::size_t>(p.row) * 64 + p.col) * 10;
        const double w = std::abs(static_cast<double>(row[2 + kind * 2]));
        const double h = std::abs(static_cast<double>(row[3 + kind * 2]));
        const double xc = static_cast<double>(p.col) + static_cast<double>(row[6 + kind * 2]);
        const double yc = static_cast<double>(p.row) + static_cast<double>(row[7 + kind * 2]);
        const double bx0 = std::max(0.0, (xc - w * 0.5) / 64.0);
        const double by0 = std::max(0.0, (yc - h * 0.5) / 64.0);
        const double bx1 = std::min(cw, (xc + w * 0.5) / 64.0);
        const double by1 = std::min(ch, (yc + h * 0.5) / 64.0);
        if (bx1 <= bx0 || by1 <= by0)
            continue;
        const double px0 = bx0 * canvas / lb.scale_x;
        const double py0 = by0 * canvas / lb.scale_y;
        const double px1 = std::min<double>(lb.orig_width, bx1 * canvas / lb.scale_x);
        const double py1 = std::min<double>(lb.orig_height, by1 * canvas / lb.scale_y);

        Proposal prop;
        prop.score = p.score;
        prop.row = p.row;
        prop.col = p.col;
        prop.norm_box = {static_cast<float>(bx0), static_cast<float>(by0), static_cast<float>(bx1),
                         static_cast<float>(by1)};
        prop.bbox = {
            static_cast<std::int32_t>(std::llround(px0 / lb.orig_width * 1000.0)),
            static_cast<std::int32_t>(std::llround(py0 / lb.orig_height * 1000.0)),
            static_cast<std::int32_t>(std::llround(px1 / lb.orig_width * 1000.0)),
            static_cast<std::int32_t>(std::llround(py1 / lb.orig_height * 1000.0)),
        };
        prop.is_text = (kind == 1);
        out.push_back(prop);
    }

    std::sort(out.begin(), out.end(), [](const Proposal& a, const Proposal& b) {
        return a.row != b.row ? a.row < b.row : a.col < b.col;
    });
    return out;
}

} // namespace

MemoryPlan build_memory_plan(const float* encoder_memory, const float* dense_map,
                             const float* det_map, const LetterboxResult& lb,
                             const ProposalConfig& cfg) {
    const std::size_t max_slots = static_cast<std::size_t>(cfg.max_objects + cfg.max_text_lines);
    const std::size_t coarse_cells =
        static_cast<std::size_t>(cfg.coarse_grid) * static_cast<std::size_t>(cfg.coarse_grid);
    const std::size_t feat_dim = static_cast<std::size_t>(cfg.dense_dim) + 64;
    const std::size_t dim = static_cast<std::size_t>(cfg.dim);

    require_all_finite(det_map, 64ULL * 64ULL * 10ULL, "det_map");
    require_all_finite(dense_map, 64ULL * 64ULL * static_cast<std::size_t>(cfg.dense_dim),
                       "dense_map");
    require_all_finite(encoder_memory, coarse_cells * dim, "encoder_memory");

    MemoryPlan plan;
    plan.objects = extract_proposals(det_map, 0, cfg.conf, cfg.max_objects, lb, cfg.canvas);
    plan.texts = extract_proposals(det_map, 1, cfg.text_conf, cfg.max_text_lines, lb, cfg.canvas);

    plan.slot_features.assign(max_slots * feat_dim, 0.0F);
    plan.slot_pooled.assign(max_slots * dim, 0.0F);
    plan.slot_ref_ids.assign(max_slots, 0);
    plan.cross_valid.assign(coarse_cells + max_slots, 0);

    for (std::int32_t r = 0; r < cfg.coarse_grid; ++r) {
        for (std::int32_t c = 0; c < cfg.coarse_grid; ++c) {
            if (r < lb.grid_h && c < lb.grid_w)
                plan.cross_valid[static_cast<std::size_t>(r) * cfg.coarse_grid + c] = 1;
        }
    }

    plan.allowed_vocab.assign(static_cast<std::size_t>(cfg.vocab_size), 1);
    for (std::int32_t id = cfg.lang_tag_start; id < cfg.vocab_size; ++id)
        plan.allowed_vocab[static_cast<std::size_t>(id)] = 0;
    for (const std::int32_t bad : {cfg.pad_id, cfg.bos_id, cfg.unk_id}) {
        if (bad >= 0 && bad < cfg.vocab_size)
            plan.allowed_vocab[static_cast<std::size_t>(bad)] = 0;
    }

    std::vector<Proposal*> all_slots;
    for (std::size_t k = 0; k < plan.objects.size(); ++k) {
        plan.objects[k].ref_id = cfg.ref_base + static_cast<std::int32_t>(k);
        all_slots.push_back(&plan.objects[k]);
    }
    for (std::size_t k = 0; k < plan.texts.size(); ++k) {
        plan.texts[k].ref_id = cfg.ref_base + cfg.max_objects + static_cast<std::int32_t>(k);
        all_slots.push_back(&plan.texts[k]);
    }

    for (std::size_t idx = 0; idx < all_slots.size(); ++idx) {
        const Proposal& p = *all_slots[idx];
        plan.cross_valid[coarse_cells + idx] = 1;
        plan.slot_ref_ids[idx] = p.ref_id;
        plan.allowed_vocab[static_cast<std::size_t>(p.ref_id)] = 1;
        plan.ref_bboxes[p.ref_id] = p.bbox;

        float* f_dst = plan.slot_features.data() + idx * feat_dim;
        const float* dm_src =
            dense_map + (static_cast<std::size_t>(p.row) * 64 + p.col) * cfg.dense_dim;
        std::copy(dm_src, dm_src + cfg.dense_dim, f_dst);
        for (std::size_t c = 0; c < 4; ++c) {
            const std::size_t base = static_cast<std::size_t>(cfg.dense_dim) + c * 16;
            for (std::size_t r = 0; r < 8; ++r) {
                const double angle =
                    static_cast<double>(1U << r) * kPi * static_cast<double>(p.norm_box[c]);
                f_dst[base + r] = static_cast<float>(std::sin(angle));
                f_dst[base + 8 + r] = static_cast<float>(std::cos(angle));
            }
        }

        std::set<std::size_t> cells;
        for (std::int32_t ii = 0; ii < lb.grid_h; ++ii) {
            const float cy = (static_cast<float>(ii) + 0.5F) / static_cast<float>(cfg.coarse_grid);
            if (cy < p.norm_box[1] || cy > p.norm_box[3])
                continue;
            for (std::int32_t jj = 0; jj < lb.grid_w; ++jj) {
                const float cx =
                    (static_cast<float>(jj) + 0.5F) / static_cast<float>(cfg.coarse_grid);
                if (cx >= p.norm_box[0] && cx <= p.norm_box[2])
                    cells.insert(static_cast<std::size_t>(ii) * cfg.coarse_grid + jj);
            }
        }
        const std::int32_t ci = std::min(lb.grid_h - 1, p.row >> 2);
        const std::int32_t cj = std::min(lb.grid_w - 1, p.col >> 2);
        cells.insert(static_cast<std::size_t>(ci) * cfg.coarse_grid + cj);

        float* p_dst = plan.slot_pooled.data() + idx * dim;
        const float inv = 1.0F / static_cast<float>(cells.size());
        for (const std::size_t cell : cells) {
            const float* src = encoder_memory + cell * dim;
            for (std::size_t c = 0; c < dim; ++c)
                p_dst[c] += src[c];
        }
        for (std::size_t c = 0; c < dim; ++c)
            p_dst[c] *= inv;
    }

    return plan;
}

} // namespace trtmc::mirage
