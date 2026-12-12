/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include <fstream>
#include <iostream>
#include <nlohmann/json.hpp>
#include <trtmc/trtmc.hpp>
extern "C" trtmc_model* open_llada2_c(const char*, const char*);
extern "C" void close_llada2_c(trtmc_model*);
extern "C" int check_llada2_moe_c(trtmc_model**, int, trtmc_string_view, trtmc_i32_view,
                                  const trtmc_config_view_v1*, const trtmc_config_view_v1*,
                                  trtmc_i32_view, trtmc_string_view);
namespace {
trtmc::Config config(const nlohmann::json& fields, bool text) {
    trtmc::Config out;
    for (auto it = fields.begin(); it != fields.end(); ++it) {
        const auto& v = it.value();
        if (!text && (it.key() == "use_chat_template" || it.key() == "system_prompt"))
            continue;
        if (v.is_boolean())
            out.add(it.key(), v.get<bool>());
        else if (v.is_number_integer())
            out.add(it.key(), v.get<std::int64_t>());
        else if (v.is_number_float())
            out.add(it.key(), v.get<double>());
        else if (v.is_string())
            out.add(it.key(), v.get<std::string>());
        else
            throw std::invalid_argument("unexpected fixture Config value");
    }
    return out;
}
struct Fixture {
    explicit Fixture(const nlohmann::json& row)
        : prompt(row.at("prompt").get<std::string>()), text(row.at("text").get<std::string>()),
          prefix(row.at("source_ids").get<std::vector<int32_t>>()),
          expected(row.at("target_ids").get<std::vector<int32_t>>()),
          text_controls(config(row.at("config"), true)),
          id_controls(config(row.at("config"), false)) {}
    std::string prompt, text;
    std::vector<int32_t> prefix, expected;
    trtmc::Config text_controls, id_controls;
};
struct CModel {
    trtmc_model* handle;
    ~CModel() { close_llada2_c(handle); }
};
} // namespace
int main(int argc, char** argv) {
    try {
        if (argc != 5)
            throw std::invalid_argument(
                "usage: test_llada2_moe_sdk BUNDLE RUNTIME_ROOT FIXTURES c|cpp");
        std::ifstream input(argv[3]);
        auto rows = nlohmann::json::parse(input);
        if (!rows.is_array())
            rows = nlohmann::json::array({std::move(rows)});
        if (rows.empty())
            throw std::invalid_argument("expected at least one checkpoint fixture");
        const std::string mode = argv[4];
        if (mode == "c") {
            CModel model{open_llada2_c(argv[1], argv[2])};
            if (!model.handle)
                throw std::runtime_error("C11 could not load the checkpoint");
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const Fixture f(rows[i]);
                const auto text_entries = f.text_controls.c_entries(),
                           id_entries = f.id_controls.c_entries();
                const auto text_config = text_entries.view(), id_config = id_entries.view();
                if (!check_llada2_moe_c(
                        &model.handle, i + 1 == rows.size(), {f.prompt.data(), f.prompt.size()},
                        {f.prefix.data(), f.prefix.size()}, &text_config, &id_config,
                        {f.expected.data(), f.expected.size()}, {f.text.data(), f.text.size()}))
                    throw std::runtime_error("C11 continuation differs from its reference");
            }
        } else if (mode == "cpp") {
            trtmc::LoadOptions options;
            options.runtime_root = argv[2];
            auto task = trtmc::Model::load(argv[1], options).task<trtmc::TextContinuation>();
            for (const auto& row : rows) {
                const Fixture f(row);
                auto validate = [&](const trtmc::TextContinuationRequest& q,
                                    const trtmc::Config& cfg) {
                    auto result = task.run(q, cfg);
                    const auto ids = result.token_ids();
                    if (!std::equal(ids.begin(), ids.end(), f.expected.begin(), f.expected.end()) ||
                        result.text() != f.text)
                        throw std::runtime_error("C++ continuation differs from its reference");
                };
                validate({f.prompt}, f.text_controls);
                validate({f.prefix}, f.id_controls);
            }
        } else
            throw std::invalid_argument("expected SDK language c or cpp");
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
}
