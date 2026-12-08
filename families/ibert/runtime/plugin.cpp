/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/ibert/runtime/config.h"
#include "families/ibert/runtime/pipeline.h"
#include "families/ibert/runtime/tokenizer.h"
#include "trtmc/runtime/family_factory.h"

#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace trtmc::ibert {
namespace {

constexpr std::size_t kMaxRuntimeConfigBytes = 64 * 1024;
constexpr std::size_t kMaxTokenizerBytes = 16 * 1024 * 1024;
constexpr std::size_t kMaxEnginePlanBytes = 4ULL * 1024 * 1024 * 1024;

std::vector<char> require_section(const BundleReader& bundle, const char* name,
                                  std::size_t max_bytes) {
    const auto* entry = bundle.find_section(name);
    if (entry == nullptr || entry->length == 0) {
        throw std::invalid_argument(std::string("Missing I-BERT bundle section: ") + name);
    }
    if (entry->length > max_bytes) {
        throw std::invalid_argument(std::string("I-BERT bundle section exceeds size limit: ") +
                                    name);
    }
    return bundle.read_section(name);
}

} // namespace
} // namespace trtmc::ibert

extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    using namespace trtmc::ibert;
    if (context.kv_cache_size_bytes != 0) {
        throw std::invalid_argument("ibert does not support --kv-cache-size");
    }
    if (context.reader.info().task != trtmc::internal::IMaskedTextToTokenScores::kTask) {
        throw std::invalid_argument("Unsupported I-BERT task");
    }

    const auto config_bytes =
        require_section(context.reader, "runtime.json", kMaxRuntimeConfigBytes);
    const auto config = parse_runtime_config({config_bytes.data(), config_bytes.size()});

    const auto tok_bytes = require_section(context.reader, "tokenizer.json", kMaxTokenizerBytes);
    auto tokenizer = std::make_shared<ByteLevelBpeTokenizer>(
        std::string_view(tok_bytes.data(), tok_bytes.size()), config.vocab_size,
        config.bos_token_id, config.eos_token_id, config.mask_token_id);

    const auto plan = require_section(context.reader, "model.plan", kMaxEnginePlanBytes);
    auto encoder = context.backend.create_module(plan.data(), plan.size(), {});
    return new IBertPipeline(std::move(encoder), std::move(tokenizer), config);
}
