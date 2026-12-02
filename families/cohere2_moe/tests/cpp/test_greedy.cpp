/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/cohere2_moe/runtime/greedy.h"

int main() {
    const float logits[] = {0.1F, 0.4F, -0.3F, 100.0F, 123.0F};
    return trtmc::cohere2_moe::greedy_id(logits, 3) == 1 ? 0 : 1;
}
