/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <memory>
#include <string>
#include <string_view>

namespace trtmc::anyflow {

class PromptCleaner {
  public:
    explicit PromptCleaner(std::string_view tables);
    ~PromptCleaner();

    std::string clean(std::string_view prompt) const;

  private:
    struct Tables;
    std::unique_ptr<Tables> tables_;
};

} // namespace trtmc::anyflow
