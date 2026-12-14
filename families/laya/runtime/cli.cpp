/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/cli.h"

#include "families/laya/runtime/record.h"
#include "trtmc/bundle.h"
#include "trtmc/decision.hpp"
#include "trtmc/runtime/family_loader.h"
#include "trtmc/task.h"

#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>

extern "C" int trtmc_family_cli_v1(const char* handler, const char* values_json,
                                   const char* default_runtime_root, void* context,
                                   trtmc_cli_write_v1 output, trtmc_cli_write_v1 error) {
    try {
        if (std::string(handler) != "decide")
            throw std::invalid_argument("unknown Laya command");
        const auto values = nlohmann::json::parse(values_json);
        const auto bundle = values.at("bundle").get<std::string>();
        trtmc::BundleReader reader(bundle);
        if (reader.info().family != "laya")
            throw std::invalid_argument("Laya command requires a laya bundle");
        std::ifstream file(values.at("record").get<std::string>(),
                           std::ios::binary | std::ios::ate);
        if (!file)
            throw std::invalid_argument("cannot read Laya record");
        const auto length = file.tellg();
        if (length <= 0 || length > static_cast<std::streamoff>(trtmc::laya::kMaxRecordBytes))
            throw std::invalid_argument("Laya requires a decision record of at most 4 MiB");
        std::string document(static_cast<std::size_t>(length), '\0');
        if (!file.seekg(0).read(document.data(), static_cast<std::streamsize>(document.size())) ||
            file.peek() != std::char_traits<char>::eof())
            throw std::invalid_argument("cannot read complete Laya record");
        const auto runtime_root = values.value("runtime_root", std::string(default_runtime_root));
        std::string response;
        if (reader.info().task == trtmc::IStructuredDecision::kTask) {
            auto loaded = trtmc::load_task(reader, runtime_root);
            auto* model = dynamic_cast<trtmc::IStructuredDecision*>(loaded.get());
            if (!model)
                throw std::runtime_error("Laya bundle lacks the structured-decision interface");
            response = model->decide({document, {}, {}, -1}).document;
        } else {
            trtmc::LoadOptions options;
            options.runtime_root = runtime_root;
            auto model = trtmc::Model::load(bundle, options);
            const auto result = model.task<trtmc::DecisionRecordToScoredAnswers>().run({document});
            response = result.document();
        }
        response.push_back('\n');
        output(context, response.data(), response.size());
        return 0;
    } catch (const std::exception& exception) {
        const auto message = std::string("Error: ") + exception.what() + '\n';
        error(context, message.data(), message.size());
        return 1;
    }
}
