/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

#include "trtmc/internal/model.h"
#include "trtmc/internal/structure.h"
#include "trtmc/runtime/trt_module.h"

#include <memory>
#include <string>
#include <vector>

namespace trtmc::rfd4_proteina {
struct RuntimeConfig {
    std::int32_t max_sequence_length{64};
    std::vector<std::string> residue_names;
    std::vector<std::vector<std::string>> atom_names;
};
class Pipeline final : public internal::IModel, public internal::IMolecularDocumentToStructure {
  public:
    Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config);
    const char* task() const noexcept override { return "molecular_document_to_structure"; }
    std::vector<internal::TaskInstance> task_bindings() override;
    internal::MolecularStructureResult run(const internal::MolecularDocumentToStructureRequest&,
                                           internal::ConfigView) override;

  private:
    std::unique_ptr<ITrtModule> engine_;
    RuntimeConfig config_;
};
} // namespace trtmc::rfd4_proteina
