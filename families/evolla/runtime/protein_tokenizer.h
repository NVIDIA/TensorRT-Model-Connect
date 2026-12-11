/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/text.h"

#include <stdexcept>
#include <unordered_map>

namespace trtmc::evolla {
struct ProteinTokens {
    std::vector<int32_t> ids, mask;
};
inline ProteinTokens encode_protein(const internal::ProteinSequenceView& input,
                                    const std::vector<std::string>& vocabulary) {
    const auto count = input.amino_acids.size();
    if (count < 1 || count > 254)
        throw std::invalid_argument("evolla requires 1 through 254 residues");
    if (input.structure &&
        (input.structure->encoding != "foldseek-3di" || input.structure->tokens.size() != count))
        throw std::invalid_argument("evolla requires aligned foldseek-3di structural tokens");
    std::unordered_map<std::string, int32_t> lookup;
    for (size_t i = 0; i < vocabulary.size(); ++i)
        lookup.emplace(vocabulary[i], static_cast<int32_t>(i));
    std::string combined;
    for (size_t i = 0; i < count; ++i) {
        char residue = input.amino_acids[i],
             structure = input.structure ? input.structure->tokens[i] : '#';
        if (residue >= 'a' && residue <= 'z')
            residue -= 32;
        if (structure >= 'A' && structure <= 'Z')
            structure += 32;
        if (std::string_view("ACDEFGHIKLMNPQRSTVWYX#").find(residue) == std::string_view::npos ||
            std::string_view("pynwrklagdtmfshivecq#").find(structure) == std::string_view::npos)
            throw std::invalid_argument("evolla received unsupported residue or structure symbols");
        combined.push_back(residue);
        combined.push_back(structure);
    }
    // EsmTokenizer isolates vocabulary entries with its added-token trie;
    // an unmatched contiguous span becomes one unknown token. In particular,
    // adjacent unknown residues do not produce one unknown ID per residue.
    ProteinTokens result{{0}, {1}};
    bool unmatched = false;
    for (size_t position = 0; position < combined.size();) {
        auto found = lookup.find(combined.substr(position, 2));
        if (position + 1 < combined.size() && found != lookup.end()) {
            if (unmatched) {
                result.ids.push_back(3);
                result.mask.push_back(1);
                unmatched = false;
            }
            result.ids.push_back(found->second);
            result.mask.push_back(1);
            position += 2;
        } else {
            unmatched = true;
            ++position;
        }
    }
    if (unmatched) {
        result.ids.push_back(3);
        result.mask.push_back(1);
    }
    if (result.ids.size() >= 256) {
        result.ids.resize(255);
        result.mask.resize(255);
    }
    result.ids.push_back(2);
    result.mask.push_back(1);
    result.ids.resize(256, 1);
    result.mask.resize(256, 0);
    return result;
}
} // namespace trtmc::evolla
