/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/irodori_tts/runtime/duration.h"

#include <cmath>
#include <iostream>
#include <vector>

int main() {
    using namespace trtmc::irodori_tts;

    // Bracket codes: 10='[', 11='sigh', 12=']', 20='<fast>', 21='</fast>', 5='hello', 6='world'.
    std::vector<std::int8_t> codes(30, 0);
    codes[10] = 1 | 4; // open + inside_after
    codes[12] = 2;     // close_first

    const std::vector<std::int32_t> ids{1, 20, 5, 21, 10, 11, 12, 6};
    const auto layout = build_duration_token_layout(ids, codes, {20}, {21});

    // Positions: 0(bos): plain; 1(<fast>): silent; 2(5): scope_source=1; 3(</fast>): silent;
    // 4([), 5(sigh), 6(]): unit 0 & silent; 7(6): plain.
    if (layout.silent[0] || !layout.silent[1] || layout.silent[2] || !layout.silent[3] ||
        !layout.silent[4] || !layout.silent[5] || !layout.silent[6] || layout.silent[7]) {
        std::cerr << "Unexpected silent mask\n";
        return 1;
    }
    if (layout.unit[4] != 0 || layout.unit[5] != 0 || layout.unit[6] != 0 || layout.unit[2] != -1) {
        std::cerr << "Unexpected unit assignment\n";
        return 1;
    }
    if (layout.scope_source[2][0] != 1 || layout.scope_source[0][0] != -1 ||
        layout.scope_source[7][0] != -1) {
        std::cerr << "Unexpected scope_source\n";
        return 1;
    }

    const std::int64_t hdim = 2;
    std::vector<float> hidden(ids.size() * hdim, 1.0F);
    std::vector<float> token_logits(ids.size(), 0.0F); // softplus(0) = ln(2)
    std::vector<float> scope_alpha(ids.size(), 0.0F);
    scope_alpha[1] = std::log(2.0F);                         // 2x rate on position 2
    DurationUnitHead head{{1.0F, 1.0F}, {0.0F, 0.0F}, 0.0F}; // unit softplus(0) = ln(2)

    const double total =
        sum_duration_frames(hidden, token_logits, scope_alpha, layout, head, hdim, 1e-5F);
    // Active plain tokens: pos 0 (ln2), pos 2 (2*ln2), pos 7 (ln2) + 1 bracket unit (ln2) = 5*ln2.
    const double expected = 5.0 * std::log(2.0);
    if (std::fabs(total - expected) > 1e-5) {
        std::cerr << "Duration sum mismatch: got " << total << ", expected " << expected << '\n';
        return 1;
    }

    // Non-finite duration predictor outputs (NaN logits, scope_alpha, or hidden) must throw.
    for (int which = 0; which < 3; ++which) {
        auto h_nan = hidden;
        auto l_nan = token_logits;
        auto a_nan = scope_alpha;
        if (which == 0)
            l_nan[0] = std::nanf("");
        else if (which == 1)
            a_nan[1] = std::nanf("");
        else
            h_nan[0] = std::nanf("");
        bool nan_rejected = false;
        try {
            (void)sum_duration_frames(h_nan, l_nan, a_nan, layout, head, hdim, 1e-5F);
        } catch (const std::runtime_error&) {
            nan_rejected = true;
        }
        if (!nan_rejected) {
            std::cerr << "Expected rejection of NaN duration output case " << which << '\n';
            return 1;
        }
    }

    // find_flattening_point: 30 active frames followed by 25 zero frames.
    std::vector<float> latent(55 * 4, 0.0F);
    for (int f = 0; f < 30; ++f) {
        latent[f * 4 + 0] = 1.0F;
        latent[f * 4 + 1] = -1.0F;
    }
    const auto flat = find_flattening_point(latent, 55, 4);
    if (flat != 30) {
        std::cerr << "Expected flattening point 30, got " << flat << '\n';
        return 1;
    }

    // Internal pause followed by later activity must NOT be trimmed: 20 active, 20 flat,
    // 20 active, 20 flat -> trim only the trailing flat suffix at frame 60.
    std::vector<float> paused(80 * 4, 0.0F);
    for (int f = 0; f < 20; ++f) {
        paused[f * 4 + 0] = 1.0F;
        paused[f * 4 + 1] = -1.0F;
    }
    for (int f = 40; f < 60; ++f) {
        paused[f * 4 + 0] = 1.0F;
        paused[f * 4 + 1] = -1.0F;
    }
    const auto paused_flat = find_flattening_point(paused, 80, 4);
    if (paused_flat != 60) {
        std::cerr << "Expected flattening point 60 after internal pause, got " << paused_flat
                  << '\n';
        return 1;
    }

    // Quiet interval followed by a final active frame (+/-0.2 -> stdev 0.2) must NOT be trimmed
    // by zero-padding dilution.
    std::vector<float> final_active(31 * 4, 0.0F);
    final_active[30 * 4 + 0] = 0.2F;
    final_active[30 * 4 + 1] = -0.2F;
    final_active[30 * 4 + 2] = 0.2F;
    final_active[30 * 4 + 3] = -0.2F;
    const auto final_active_flat = find_flattening_point(final_active, 31, 4);
    if (final_active_flat != 31) {
        std::cerr << "Expected final active frame preserved (31), got " << final_active_flat
                  << '\n';
        return 1;
    }

    // Short active frame (+/-0.2) followed by 19 zero frames has a 20-frame window stdev of
    // ~0.0447 (< 0.05), so per-frame quietness must stop trimming right after that active frame.
    std::vector<float> short_active_tail(30 * 4, 0.0F);
    short_active_tail[10 * 4 + 0] = 0.2F;
    short_active_tail[10 * 4 + 1] = -0.2F;
    short_active_tail[10 * 4 + 2] = 0.2F;
    short_active_tail[10 * 4 + 3] = -0.2F;
    const auto short_active_flat = find_flattening_point(short_active_tail, 30, 4);
    if (short_active_flat != 11) {
        std::cerr << "Expected short active frame before silence preserved (11), got "
                  << short_active_flat << '\n';
        return 1;
    }

    // Excessive scope pairs (> 64) must be rejected to bound layout allocation.
    std::vector<std::int32_t> too_many_open(65, 20);
    std::vector<std::int32_t> too_many_close(65, 21);
    bool rejected = false;
    try {
        (void)build_duration_token_layout(ids, codes, too_many_open, too_many_close);
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    if (!rejected) {
        std::cerr << "Expected rejection of > 64 scope pairs\n";
        return 1;
    }
    return 0;
}
