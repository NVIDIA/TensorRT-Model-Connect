/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/exaone4/runtime/plan_storage.h"

#include <algorithm>
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>

namespace {
std::vector<char> read(const char* path) {
    std::ifstream file(path, std::ios::binary);
    if (!file)
        throw std::runtime_error("cannot open plan fixture");
    return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void reject(const std::vector<char>& encoded, std::uint64_t size) {
    try {
        auto ignored = trtmc::exaone4::decode_plan(encoded, size);
    } catch (const std::exception&) {
        return;
    }
    throw std::runtime_error("invalid plan frame was accepted");
}
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 3)
            throw std::invalid_argument("expected encoded and raw fixtures");
        auto encoded = read(argv[1]);
        const auto raw = read(argv[2]);
        const auto decoded = trtmc::exaone4::decode_plan(encoded, raw.size());
        if (decoded.size != raw.size() || !std::equal(raw.begin(), raw.end(), decoded.data.get()))
            throw std::runtime_error("plan bytes changed during storage round trip");
        reject(encoded, raw.size() + 1);
        reject(encoded, 0);
        reject({}, raw.size());
        reject({'b', 'a', 'd'}, raw.size());
        auto truncated = encoded;
        truncated.pop_back();
        reject(truncated, raw.size());
        encoded.back() ^= 1; // Corrupt the checksum without changing the content-size header.
        reject(encoded, raw.size());
        std::cout << "lossless plan storage passed\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
