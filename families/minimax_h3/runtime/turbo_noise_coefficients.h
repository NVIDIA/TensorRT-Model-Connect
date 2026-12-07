/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 SFU-Sim contributors
 * SPDX-License-Identifier: MIT
 *
 * MIT License
 *
 * Copyright (c) 2026 SFU-Sim contributors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to deal
 * in the Software without restriction, including without limitation the rights
 * to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
 * copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 */

#pragma once

#include <array>
#include <cstdint>

namespace trtmc::minimax_h3 {

// Only the 64 SIN/COS segments from SFU-Sim, revision
// 42926e7c95e210e21b2a5a624368d60b24cbabfa, lib/libmufu_model.a.
// In the archive member model_lib.o, the .rodata offsets of the quadratic,
// linear, and constant arrays are 0x320, 0x3a0, and 0x420, respectively.
// https://github.com/hzX40000000/SFU-Sim/tree/42926e7c95e210e21b2a5a624368d60b24cbabfa
struct TurboSineSegment {
    std::int64_t constant;
    std::int16_t linear;
    std::int16_t quadratic;
};

inline constexpr std::array<TurboSineSegment, 64> kTurboSineSegments{
    {{0LL, 25737, -14},
     {3372904448LL, 25730, -48},
     {6743801856LL, 25706, -76},
     {10110623744LL, 25668, -110},
     {13471358976LL, 25613, -137},
     {16823984128LL, 25544, -171},
     {20166463488LL, 25459, -201},
     {23496810496LL, 25358, -229},
     {26812993536LL, 25243, -262},
     {30113038336LL, 25112, -292},
     {33394933760LL, 24966, -322},
     {36656717824LL, 24805, -352},
     {39896412160LL, 24629, -381},
     {43112091648LL, 24438, -410},
     {46301777920LL, 24233, -441},
     {49463582720LL, 24013, -470},
     {52595609600LL, 23778, -497},
     {55695945728LL, 23529, -525},
     {58762719232LL, 23266, -553},
     {61794107392LL, 22989, -581},
     {64788275200LL, 22698, -608},
     {67743399936LL, 22394, -637},
     {70657728512LL, 22076, -664},
     {73529516032LL, 21744, -688},
     {76356976640LL, 21400, -715},
     {79138471936LL, 21042, -738},
     {81872281600LL, 20672, -763},
     {84556783616LL, 20290, -790},
     {87190335488LL, 19895, -812},
     {89771380736LL, 19489, -839},
     {92298346496LL, 19070, -859},
     {94769717248LL, 18640, -881},
     {97184010240LL, 18199, -904},
     {99539755008LL, 17747, -926},
     {101835546624LL, 17284, -946},
     {104069984256LL, 16811, -967},
     {106241736704LL, 16328, -988},
     {108349513728LL, 15834, -1004},
     {110391992320LL, 15332, -1025},
     {112367996928LL, 14820, -1043},
     {114276302848LL, 14299, -1059},
     {116115795968LL, 13769, -1074},
     {117885313024LL, 13232, -1093},
     {119583838208LL, 12686, -1107},
     {121210322944LL, 12133, -1123},
     {122763804672LL, 11572, -1136},
     {124243337216LL, 11004, -1148},
     {125648027648LL, 10430, -1162},
     {126977036288LL, 9849, -1172},
     {128229548032LL, 9263, -1185},
     {129404821504LL, 8671, -1196},
     {130502160384LL, 8073, -1203},
     {131520880640LL, 7471, -1213},
     {132460384256LL, 6864, -1220},
     {133320069120LL, 6254, -1230},
     {134099484672LL, 5639, -1236},
     {134798106624LL, 5021, -1242},
     {135415529472LL, 4400, -1247},
     {135951388672LL, 3776, -1250},
     {136405348352LL, 3151, -1258},
     {136777142272LL, 2523, -1260},
     {137066565632LL, 1893, -1260},
     {137273401344LL, 1263, -1263},
     {137397559296LL, 632, -1265}}};

} // namespace trtmc::minimax_h3
