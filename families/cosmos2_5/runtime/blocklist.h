/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace trtmc::cosmos2_5 {

class Blocklist {
  public:
    Blocklist(std::vector<std::string> custom, std::vector<std::string> exact,
              std::vector<std::string> whitelist);
    void check(std::string_view input) const;

  private:
    std::vector<std::vector<std::string>> custom_;
    std::vector<std::vector<std::string>> exact_;
    std::vector<std::string> whitelist_;
};

} // namespace trtmc::cosmos2_5
