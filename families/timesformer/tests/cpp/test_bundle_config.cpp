/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/timesformer/runtime/bundle_config.h"

#include <stdexcept>
#include <string_view>

int main() {
    using trtmc::timesformer::validate_bundle_config;
    validate_bundle_config(R"({"schema_version":1})");
    for (std::string_view invalid :
         {R"({"schema_version":2,"schema_version":1})", R"({"schema_version":1.0})",
          R"({"schema_version":true})", R"({"schema_version":1,"frames":8})", R"([])"}) {
        try {
            validate_bundle_config(invalid);
            return 1;
        } catch (const std::invalid_argument&) {
        }
    }
    return 0;
}
