/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include "trtmc/core.hpp"
#include "trtmc/mesh.h"

namespace trtmc {

struct TextToMeshRequest {
    std::string prompt;
};
using TextToMeshResult = detail::ViewResult<trtmc_triangle_mesh_view_v1>;

class TextToMesh {
  public:
    static constexpr std::string_view kTask = TRTMC_TASK_TEXT_TO_MESH;
    static constexpr uint32_t kMajor = 1, kMinor = 0;

    static void validate_table(const trtmc_api_header* table) {
        if (!table || table->major != kMajor || table->minor != kMinor ||
            table->byte_size < sizeof(trtmc_text_to_mesh_api_v1))
            throw Error(TRTMC_VERSION_MISMATCH, "incompatible mesh Task table");
    }
    std::vector<ConfigField> config_fields() const {
        return detail::config_fields(state_, kTask, kMajor, kMinor);
    }
    TextToMeshResult run(const TextToMeshRequest& input, const Config& config = {}) const {
        const trtmc_text_to_mesh_request_v1 request{detail::c_string(input.prompt)};
        const auto entries = config.c_entries();
        const auto options = entries.view();
        trtmc_result* raw = nullptr;
        trtmc_error* error = nullptr;
        const auto status = api_->run(state_->handle, &request, &options, &raw, &error);
        detail::ResultOwner owner(state_, raw);
        detail::check(state_->api, status, error);
        return TextToMeshResult(std::move(owner), api_->result_view);
    }

  private:
    friend class Model;
    TextToMesh(std::shared_ptr<detail::ModelState> state, const trtmc_api_header* table) noexcept
        : state_(std::move(state)),
          api_(reinterpret_cast<const trtmc_text_to_mesh_api_v1*>(table)) {}
    std::shared_ptr<detail::ModelState> state_;
    const trtmc_text_to_mesh_api_v1* api_;
};

} // namespace trtmc
