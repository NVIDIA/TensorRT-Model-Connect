/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "families/flint/runtime/tokenizer.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/text.h"

#include <functional>

namespace trtmc::flint {
class Continuation final : public internal::ITextContinuation {
  public:
    using Decode =
        std::function<TextResult(const std::vector<std::int32_t>&, const TextGenerationConfig&)>;
    Continuation(const ITokenizer& tokenizer, std::int32_t vocab, std::int32_t limit,
                 Decode decode);
    internal::TaskInstance binding();
    TextResult run(const internal::TextContinuationRequest& request,
                   internal::ConfigView config) override;
    TextResult generate(std::string_view prompt, const TextGenerationConfig& config);

  private:
    void check_context_bytes(std::size_t bytes) const;
    void validate_count(std::size_t count, const TextGenerationConfig& config) const;
    TextResult decode(const std::vector<std::int32_t>& ids,
                      const TextGenerationConfig& config) const;
    const ITokenizer& tokenizer_;
    std::int32_t vocab_, limit_;
    Decode decode_;
};
} // namespace trtmc::flint
