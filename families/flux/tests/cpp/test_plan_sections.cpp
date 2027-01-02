/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "families/flux/runtime/plan_sections.h"
#include "trtmc/runtime/family_factory.h"

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using namespace trtmc;
using json = nlohmann::json;
using Sections = std::vector<std::pair<std::string, std::string>>;

void require(bool ok, const char* reason) {
    if (!ok)
        throw std::runtime_error(reason);
}

class TempDir {
  public:
    TempDir() {
        std::random_device random;
        for (int tries = 0; tries < 16; ++tries) {
            path = std::filesystem::temp_directory_path() /
                   ("flux-plan-parts-" + std::to_string(random()));
            if (std::filesystem::create_directory(path))
                return;
        }
        throw std::runtime_error("could not create private test directory");
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove(path / "model.bundle", ignored);
        std::filesystem::remove(path, ignored);
    }
    std::filesystem::path path;
};

void write_bundle(const std::filesystem::path& path, const Sections& body, const std::string& task,
                  const json& offsets = {}) {
    json table = json::object();
    std::uint64_t position = 0;
    for (const auto& [key, bytes] : body) {
        table[key] = {
            {"offset", offsets.contains(key) ? offsets.at(key).get<uint64_t>() : position},
            {"length", bytes.size()}};
        position += bytes.size();
    }
    const auto wire = json{
        {"family", "flux"},
        {"task", task},
        {"backend", "trt"},
        {"format", 1},
        {"sections",
         table}}.dump();
    std::ofstream file(path, std::ios::binary);
    file.write("BUNDLE\1\0", 8);
    for (unsigned shift = 0; shift < 64; shift += 8)
        file.put(static_cast<char>(uint64_t(wire.size()) >> shift));
    file << wire;
    for (const auto& s : body)
        file << s.second;
    file.close();
    require(bool(file), "fixture write failed");
}

struct Captured {};
class Backend final : public IBackend {
  public:
    std::unique_ptr<ITrtModule> create_module(const void* data, size_t n,
                                              const ModuleCreateOptions& options) override {
        ++calls;
        buffer.assign(static_cast<const char*>(data), n);
        communicator = options.distributed_communicator;
        owner = options.distributed_owner;
        throw Captured{};
    }
    std::unique_ptr<ITrtModule>
    create_module_prebound(const void*, size_t, const ModuleCreateOptions&,
                           const std::vector<ModuleExternalBinding>&) override {
        throw std::logic_error("unexpected prebound load");
    }
    BackendDualProfileModules create_dual_profile_modules(const void*, size_t,
                                                          const ModuleCreateOptions&) override {
        throw std::logic_error("unexpected dual load");
    }
    const char* name() const override { return "trt"; }
    int calls{};
    std::string buffer;
    void* communicator{};
    std::weak_ptr<void> owner;
};

std::string preprocess(bool flux2) {
    json table;
    const json scalar = {{"shape", {1}}, {"offset", 0}};
    for (const char* key :
         {"patch_embedding.weight", "condition_embedder.time_embedding.0.weight",
          "condition_embedder.time_embedding.2.weight", "context_embedder.weight"})
        table[key] = scalar;
    if (flux2) {
        table["vae_bn.running_mean"] = scalar;
        table["vae_bn.running_var"] = scalar;
    }
    const auto index = table.dump();
    uint32_t size = static_cast<uint32_t>(index.size());
    return std::string(reinterpret_cast<const char*>(&size), sizeof(size)) + index +
           std::string(sizeof(float), '\0');
}

void split(Sections& s, const std::string& role, const std::string& bytes, size_t part) {
    for (size_t pos = 0; pos < bytes.size(); pos += part)
        s.emplace_back(role + ".part." + std::to_string(pos / part), bytes.substr(pos, part));
}

void exercise() {
    const TempDir dir;
    const auto path = dir.path / "model.bundle";
    const std::string task = "text_to_image";
    std::string denoiser = "0123456789abcdefghijklmnopqrstuvwx";
    denoiser[3] = '\0';
    const std::string text = "a-text-encoder", vae = "small-vae";
    const json desc = {
        {"part_bytes", 3},
        {"lengths", {{"denoiser.plan", denoiser.size()}, {"text_encoder.0.plan", text.size()}}}};
    const json runtime = {{"parallel_mode", "single"},
                          {"parallel_size", 1},
                          {"num_text_encoders", 1},
                          {"flux2_global_modulation", 1},
                          {"plan_chunks_v1", desc}};
    Sections sections;
    split(sections, "text_encoder.0.plan", text, 3);
    const auto denoiser_begin = sections.size();
    split(sections, "denoiser.plan", denoiser, 3);
    sections.emplace_back("vae.plan", vae);
    sections.emplace_back("preprocessor.weights", preprocess(true));

    Backend backend;
    auto factory = [&](Sections input, const std::string& rt, const std::string& primary,
                       const json& offsets = json::object()) {
        input.emplace_back("runtime.json", rt);
        write_bundle(path, input, primary, offsets);
        BundleReader reader(path.string());
        std::unique_ptr<ITask> model(trtmc_create_family({reader, backend}));
    };
    auto reject = [&](const Sections& input, const json& rt, const std::string& primary,
                      const json& offsets = json::object()) {
        const auto count = backend.calls;
        try {
            factory(input, rt.dump(), primary, offsets);
        } catch (const std::exception&) {
            require(backend.calls == count, "invalid descriptor reached the backend");
            return;
        }
        throw std::runtime_error("invalid FLUX descriptor was accepted");
    };
    // The real factory must reach the backend with fully reconstructed binary data.
    try {
        factory(sections, runtime.dump(), task);
        throw std::runtime_error("backend not called");
    } catch (const Captured&) {
        require(backend.buffer == denoiser && !backend.communicator, "wrong factory denoiser");
    }
    auto observe = [&](const flux::PlanSections& plans, const std::string& role,
                       const std::string& expected, const ModuleCreateOptions& opts) {
        try {
            plans.load(&backend, role, opts);
            throw std::runtime_error("backend not called");
        } catch (const Captured&) {
            require(backend.buffer == expected &&
                        backend.communicator == opts.distributed_communicator &&
                        backend.owner.lock() == opts.distributed_owner,
                    "changed plan bytes or backend options");
        }
    };
    {
        BundleReader reader(path.string());
        flux::PlanSections plans(reader, runtime);
        require(plans.chunked(), "chunked layout not selected");
        observe(plans, "text_encoder.0.plan", text, {});
        observe(plans, "vae.plan", vae, {});
        observe(plans, "denoiser.plan", denoiser, {});
    }
    auto legacy = runtime;
    legacy.erase("plan_chunks_v1");
    const Sections old = {{"denoiser.plan", "scalar"},
                          {"denoiser.rank1.plan", "rank1"},
                          {"denoiser.cp.plan", "cp"},
                          {"vae.plan", vae},
                          {"text_encoder.1.plan", text}};
    write_bundle(path, old, "image_generation");
    {
        BundleReader reader(path.string());
        flux::PlanSections plans(reader, legacy);
        require(!plans.chunked(), "legacy plan layout changed");
        ModuleCreateOptions rank;
        auto owner = std::make_shared<int>(3);
        rank.distributed_communicator = owner.get();
        rank.distributed_owner = owner;
        observe(plans, "denoiser.plan", "scalar", {});
        observe(plans, "denoiser.rank1.plan", "rank1", rank);
        observe(plans, "denoiser.cp.plan", "cp", rank);
        observe(plans, "text_encoder.1.plan", text, {});
        observe(plans, "vae.plan", vae, {});
    }

    reject(sections, legacy, task);
    reject(sections, runtime, "image_generation");
    reject(sections, runtime, "batch_text_to_image");
    for (const char* key : {"tensor_parallel", "context_parallel"}) {
        auto rt = runtime;
        rt["parallel_mode"] = key;
        rt["parallel_size"] = 2;
        reject(sections, rt, task);
    }
    for (const char* key : {"flux2_global_modulation", "num_text_encoders"}) {
        auto rt = runtime;
        rt[key] = 2;
        reject(sections, rt, task);
    }
    auto previous = sections;
    previous.back().second = preprocess(false);
    reject(previous, runtime, task);
    for (const char* extra : {"denoiser.plan", "denoiser.cp.plan", "denoiser.rank0.plan.part.0",
                              "vae.plan.part.0", "clip_tokenizer.json", "unknown.part.0"}) {
        auto bad = sections;
        bad.emplace_back(extra, "forbidden");
        reject(bad, runtime, task);
    }
    auto minus = sections;
    minus.erase(minus.begin() + denoiser_begin);
    reject(minus, runtime, task);
    auto late = sections;
    late.erase(late.end() - 2);
    reject(late, runtime, task);
    for (const char* suffix : {"01", "-1", "18446744073709551616", "", "01x"}) {
        auto bad = sections;
        bad[denoiser_begin].first = "denoiser.plan.part." + std::string(suffix);
        reject(bad, runtime, task);
    }
    auto reordered = sections;
    std::swap(reordered[denoiser_begin], reordered[denoiser_begin + 1]);
    reject(reordered, runtime, task);
    for (const std::string bad_part : {"", "x", "abcd"}) {
        auto bad = sections;
        bad[denoiser_begin].second = bad_part;
        reject(bad, runtime, task);
    }
    auto trailing = sections;
    trailing[trailing.size() - 3].second += "extra";
    reject(trailing, runtime, task);
    auto gap = sections;
    gap.insert(gap.begin() + denoiser_begin + 1, {"unexpected.bin", "gap"});
    reject(gap, runtime, task);
    reject(sections, runtime, task, {{"denoiser.plan.part.0", 0}});
    for (const json& bad :
         {json(true), json(0), json(-3), json(1.5), json("3"), json(UINT64_MAX)}) {
        for (const char* where : {"part_bytes", "denoiser.plan"}) {
            auto rt = runtime;
            auto& descriptor = rt["plan_chunks_v1"];
            if (std::string_view(where) == "part_bytes")
                descriptor[where] = bad;
            else
                descriptor["lengths"][where] = bad;
            reject(sections, rt, task);
        }
    }
    for (const json& bad : {json(nullptr), json::array(), json::object(), json{{"part_bytes", 3}},
                            json{{"part_bytes", 3}, {"lengths", nullptr}},
                            json{{"part_bytes", 3}, {"lengths", json::object()}}}) {
        auto rt = runtime;
        rt["plan_chunks_v1"] = bad;
        reject(sections, rt, task);
    }
    for (const char* key : {"denoiser.rank0.plan", "text_encoder.1.plan", "../../elsewhere"}) {
        auto rt = runtime;
        rt["plan_chunks_v1"]["lengths"][key] = 3;
        reject(sections, rt, task);
    }
    auto over = runtime;
    over["plan_chunks_v1"]["part_bytes"] = 64 * 1024 * 1024 + 1;
    reject(sections, over, task);
    auto bad_length = runtime;
    bad_length["plan_chunks_v1"]["lengths"]["denoiser.plan"] = denoiser.size() + 1;
    reject(sections, bad_length, task);
    auto extra = runtime;
    extra["plan_chunks_v1"]["unknown"] = 1;
    reject(sections, extra, task);
    auto duplicate = runtime.dump();
    const auto part = duplicate.find("\"part_bytes\":");
    duplicate.insert(part, "\"part_bytes\":1,");
    const auto before = backend.calls;
    try {
        factory(sections, duplicate, task);
        throw Captured{};
    } catch (const std::runtime_error&) {
    }
    require(backend.calls == before, "duplicate descriptor reached backend");
    auto many = Sections{{"vae.plan", vae},
                         {"text_encoder.0.plan", text},
                         {"preprocessor.weights", preprocess(true)}};
    split(many, "denoiser.plan", std::string(4096, 'x'), 1);
    auto rt = runtime;
    rt["plan_chunks_v1"] = {{"part_bytes", 1}, {"lengths", {{"denoiser.plan", 4096}}}};
    try {
        factory(many, rt.dump(), task);
        throw std::runtime_error("boundary layout did not reach backend");
    } catch (const Captured&) {
        require(backend.buffer == std::string(4096, 'x'), "valid boundary plan changed");
    }
    many.emplace_back("denoiser.plan.part.4096", "x");
    rt["plan_chunks_v1"]["lengths"]["denoiser.plan"] = 4097;
    reject(many, rt, task);
    auto table = sections;
    for (int i = 0; i < 12321; ++i)
        table.emplace_back("extra." + std::to_string(i), "");
    reject(table, runtime, task);
    try {
        factory(sections, runtime.dump(), task);
        throw std::runtime_error("valid retry failed");
    } catch (const Captured&) {
        require(backend.buffer == denoiser, "valid retry changed bytes");
    }
}
} // namespace

int main() {
    try {
        exercise();
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    } catch (const Captured&) {
        std::cerr << "unexpected backend call\n";
        return 1;
    }
}
