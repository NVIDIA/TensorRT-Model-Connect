/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/evolla/runtime/protein_tokenizer.h"
#include "families/evolla/runtime/tokenizer.h"

#include <algorithm>
#include <string>

int main() {
    const std::string fixture = R"json({
      "model":{"type":"BPE","vocab":{"C":0,"A":1,"T":2,"CA":3,"CAT":4,"<s>":5},"merges":[["C","A"],["CA","T"]]},
      "pre_tokenizer":{"type":"ByteLevel","add_prefix_space":false,"use_regex":true},
      "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":true},
      "added_tokens":[{"id":5,"content":"<s>","special":true}]
    })json";
    auto tokenizer = trtmc::evolla::CreateBpeTokenizer(fixture.data(), fixture.size(), false);
    if (tokenizer->encode("<s>CAT") != std::vector<int32_t>{5, 4} ||
        tokenizer->decode({4}) != "CAT")
        return 1;
    std::vector<std::string> vocabulary(446);
    for (size_t i = 0; i < vocabulary.size(); ++i)
        vocabulary[i] = "unused" + std::to_string(i);
    vocabulary[5] = "Ap";
    vocabulary[25] = "A#";
    vocabulary[46] = "C#";
    auto absent = trtmc::evolla::encode_protein({"aCX", {}}, vocabulary);
    if (absent.ids.size() != 256 || absent.mask.size() != 256 ||
        !std::equal(absent.ids.begin(), absent.ids.begin() + 5,
                    std::vector<int32_t>{0, 25, 46, 3, 2}.begin()) ||
        absent.ids[5] != 1 || absent.mask[4] != 1 || absent.mask[5] != 0)
        return 1;
    auto unknown_run = trtmc::evolla::encode_protein({"AXXC", {}}, vocabulary);
    if (!std::equal(unknown_run.ids.begin(), unknown_run.ids.begin() + 5,
                    std::vector<int32_t>{0, 25, 3, 46, 2}.begin()) ||
        unknown_run.mask[5] != 0)
        return 1;
    trtmc::internal::ProteinSequenceView explicit_structure{
        "ACX", trtmc::internal::ProteinStructureView{"foldseek-3di", "P#y"}};
    auto present = trtmc::evolla::encode_protein(explicit_structure, vocabulary);
    if (present.ids[1] != 5 || present.ids[2] != 46 || present.ids[3] != 3)
        return 1;
    for (const auto input : std::vector<trtmc::internal::ProteinSequenceView>{
             {"", {}},
             {"A$", {}},
             {"AC", trtmc::internal::ProteinStructureView{"foldseek-3di", "#"}},
             {"AC", trtmc::internal::ProteinStructureView{"unknown", "##"}},
             {"AC", trtmc::internal::ProteinStructureView{"foldseek-3di", "#!"}}}) {
        bool rejected = false;
        try {
            (void)trtmc::evolla::encode_protein(input, vocabulary);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected)
            return 1;
    }
    return 0;
}
