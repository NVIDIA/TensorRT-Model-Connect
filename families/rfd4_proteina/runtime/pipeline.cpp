/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/rfd4_proteina/runtime/pipeline.h"

#include <cmath>
#include <iomanip>
#include <locale>
#include <nlohmann/json.hpp>
#include <set>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace trtmc::rfd4_proteina {
namespace {
float finite_number(const nlohmann::json& value) {
    if (!value.is_number())
        throw std::invalid_argument("rfd4_proteina features must be numeric");
    const auto result = value.get<float>();
    if (!std::isfinite(result))
        throw std::invalid_argument("rfd4_proteina features must be finite float32");
    return result;
}
} // namespace
Pipeline::Pipeline(std::unique_ptr<ITrtModule> engine, RuntimeConfig config)
    : engine_(std::move(engine)), config_(std::move(config)) {
    if (!engine_ || !engine_->ok() || config_.max_sequence_length < 1 ||
        config_.max_sequence_length > 1024 || config_.residue_names.size() != 22 ||
        config_.atom_names.size() != 22)
        throw std::invalid_argument(
            "rfd4_proteina requires a valid atom37 decoder and protein vocabulary");
    for (std::size_t i = 1; i < 22; ++i) {
        if (config_.residue_names[i].size() != 3 || config_.atom_names[i].size() != 37 ||
            config_.atom_names[i][1] != "CA")
            throw std::invalid_argument("rfd4_proteina protein atom slots are invalid");
    }
}
std::vector<internal::TaskInstance> Pipeline::task_bindings() {
    return {internal::bind<internal::IMolecularDocumentToStructure>(*this)};
}
internal::MolecularStructureResult
Pipeline::run(const internal::MolecularDocumentToStructureRequest& request,
              internal::ConfigView config) {
    if (!config.empty())
        throw internal::ConfigError(
            "rfd4_proteina local-latent decoding has no runtime configuration");
    if (request.encoding != "json" || request.document.empty() || !request.document.data() ||
        request.document.size() >
            static_cast<std::size_t>(config_.max_sequence_length) * 8192 + 1024)
        throw std::invalid_argument(
            "rfd4_proteina requires a bounded prepared local-latent JSON document");
    const auto document = nlohmann::json::parse(request.document.begin(), request.document.end());
    const std::set<std::string> required{"format", "ca_coors_nm", "z_latent", "condition_sequence"};
    if (!document.is_object() || document.size() != required.size())
        throw std::invalid_argument(
            "rfd4_proteina document fields do not match its local-latent schema");
    for (auto item = document.begin(); item != document.end(); ++item)
        if (!required.count(item.key()))
            throw std::invalid_argument("rfd4_proteina received an unsupported document field");
    if (document.at("format") != "rfd4-proteina-local-latents-v1")
        throw std::invalid_argument("rfd4_proteina document format is unsupported");
    const auto& latent = document.at("z_latent");
    const auto& ca = document.at("ca_coors_nm");
    const auto& sequence = document.at("condition_sequence");
    const auto count = latent.size();
    if (!latent.is_array() || count == 0 ||
        count > static_cast<std::size_t>(config_.max_sequence_length) || !ca.is_array() ||
        ca.size() != count || !sequence.is_array() || sequence.size() != count)
        throw std::invalid_argument(
            "rfd4_proteina feature lengths are outside the built residue profile");
    std::vector<float> z(count * 32), coordinates(count * 3);
    std::vector<std::int32_t> conditioned(count);
    for (std::size_t i = 0; i < count; ++i) {
        if (!latent[i].is_array() || latent[i].size() != 32 || !ca[i].is_array() ||
            ca[i].size() != 3 || !sequence[i].is_number_integer() ||
            sequence[i].get<std::int64_t>() < 0 || sequence[i].get<std::int64_t>() > 21)
            throw std::invalid_argument("rfd4_proteina requires 32 local latents, XYZ backbone "
                                        "positions and protein classes 0 through 21");
        conditioned[i] = sequence[i].get<std::int32_t>();
        for (std::size_t j = 0; j < 32; ++j)
            z[i * 32 + j] = finite_number(latent[i][j]);
        for (std::size_t j = 0; j < 3; ++j)
            coordinates[i * 3 + j] = finite_number(ca[i][j]);
    }
    const auto length = static_cast<std::int64_t>(count);
    Tensor latent_input{z.data(), {1, length, 32}, DType::kFloat32};
    Tensor ca_input{coordinates.data(), {1, length, 3}, DType::kFloat32};
    Tensor sequence_input{conditioned.data(), {1, length}, DType::kInt32};
    const auto outputs = engine_->forward({{"z_latent", latent_input},
                                           {"ca_coors_nm", ca_input},
                                           {"condition_sequence", sequence_input}});
    auto output = [&](const char* name, std::int64_t channels) {
        const auto found = outputs.find(name);
        if (found == outputs.end() || !found->second.data ||
            found->second.dtype != DType::kFloat32 ||
            found->second.shape != std::vector<std::int64_t>{1, length, channels})
            throw std::runtime_error("rfd4_proteina decoder returned an invalid tensor");
        const auto* values = static_cast<const float*>(found->second.data);
        for (std::size_t i = 0; i < count * channels; ++i)
            if (!std::isfinite(values[i]))
                throw std::runtime_error("rfd4_proteina decoder output is not finite");
        return values;
    };
    const auto* logits = output("residue_logits", 147);
    const auto* relative = output("relative_coordinates", 111);
    const auto* presence = output("atom_presence_logits", 37);
    std::vector<std::int32_t> residue_types(count);
    std::vector<std::vector<bool>> atom_masks(count, std::vector<bool>(37));
    std::ostringstream cif;
    cif.imbue(std::locale::classic());
    cif << std::fixed << std::setprecision(8);
    cif << "data_rfd4_proteina\n#\nloop_\n_atom_site.group_PDB\n_atom_site.id\n_atom_site.type_"
           "symbol\n"
           "_atom_site.label_atom_id\n_atom_site.label_alt_id\n_atom_site.label_comp_id\n_atom_"
           "site.label_asym_id\n"
           "_atom_site.label_entity_id\n_atom_site.label_seq_id\n_atom_site.Cartn_x\n_atom_site."
           "Cartn_y\n"
           "_atom_site.Cartn_z\n_atom_site.occupancy\n_atom_site.B_iso_or_equiv\n_atom_site.pdbx_"
           "PDB_model_num\n";
    std::size_t serial = 0;
    for (std::size_t i = 0; i < count; ++i) {
        std::int32_t predicted = 1;
        for (std::int32_t label = 2; label <= 21; ++label)
            if (logits[i * 147 + label] > logits[i * 147 + predicted])
                predicted = label;
        residue_types[i] = conditioned[i] == 0 ? predicted : conditioned[i];
        const auto& atoms = config_.atom_names[residue_types[i]];
        for (std::size_t atom = 0; atom < 37; ++atom) {
            const auto present =
                atoms[atom] != "-" && (atom == 1 || presence[i * 37 + atom] > 0.0F);
            atom_masks[i][atom] = present;
            if (!present)
                continue;
            cif << "ATOM " << ++serial << ' ' << atoms[atom][0] << ' ' << atoms[atom] << " . "
                << config_.residue_names[residue_types[i]] << " A 1 " << i + 1;
            for (std::size_t d = 0; d < 3; ++d) {
                const float delta = atom == 1 ? 0.0F : relative[(i * 37 + atom) * 3 + d];
                const float value = coordinates[i * 3 + d] + delta;
                if (!std::isfinite(value))
                    throw std::runtime_error("rfd4_proteina decoded coordinates overflow float32");
                cif << ' ' << static_cast<double>(value) * 10.0; // nm -> Angstrom
            }
            cif << " 1.0 0.0 1\n";
        }
    }
    cif << "#\n";
    internal::MolecularStructureResult result;
    result.structure = cif.str();
    result.format = trtmc::StructureFormat::kMmcif;
    result.metadata_json = nlohmann::json{{"residue_type", residue_types},
                                          {"atom_mask", atom_masks},
                                          {"emit_mask", std::vector<bool>(count, true)},
                                          {"coordinate_units", "angstrom"},
                                          {"chain_id", "A"}}
                               .dump();
    return result;
}
} // namespace trtmc::rfd4_proteina
