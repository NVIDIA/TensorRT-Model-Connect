/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/rag/runtime/pipeline.h"

#include <stdexcept>
int main() {
    trtmc::rag::RuntimeConfig config;
    config.prefix = " ";
    config.title_sep = " / ";
    config.doc_sep = " // ";
    if (trtmc::rag::format_context(config, "What   city?", "A  B") != " / A B // What  city?")
        return 1;
    bool rejected = false;
    try {
        trtmc::rag::format_context(config, "Q?", "");
    } catch (const std::invalid_argument&) {
        rejected = true;
    }
    return rejected ? 0 : 1;
}
