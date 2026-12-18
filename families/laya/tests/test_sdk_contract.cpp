/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */
#include "trtmc/internal/decision.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <cmath>
#include <cstdio>
#include <nlohmann/json.hpp>

namespace {
using namespace trtmc;
using namespace trtmc::internal;
void check(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
class RecordingModule final : public ITrtModule {
  public:
    enum class Output { valid, transposed, integer, no_data } output = Output::valid;
    int calls = 0;
    TensorMap forward(const TensorMap& inputs) override {
        ++calls;
        const auto shape = inputs.at("marker_pos").shape;
        check(shape == std::vector<std::int64_t>({2, 3}) && inputs.at("qtype").numel() == 2,
              "family did not preserve both question rows and their maximum option width");
        Tensor logits{values_, shape, DType::kFloat32};
        Tensor actions{actions_, {2, 2}, DType::kFloat32};
        if (output == Output::transposed)
            logits.shape = {3, 2};
        if (output == Output::integer)
            actions.dtype = DType::kInt32;
        if (output == Output::no_data)
            logits.data = nullptr;
        return {{"logits", logits}, {"act_logits", actions}};
    }
    DeviceTensorMap forward_device(const DeviceTensorMap&) override { return {}; }
    void forward_device_async(const DeviceTensorMap&) override {}
    void forward_async(const TensorMap&) override {}
    void sync() override {}
    cudaStream_t stream() const override { return nullptr; }
    void enable_cuda_graph() override {}
    bool cuda_graph_active() const override { return false; }
    bool cuda_graph_captured() const override { return false; }
    int32_t profile_idx() const override { return 0; }
    std::vector<TensorInfo> input_info() const override { return {}; }
    std::vector<TensorInfo> output_info() const override { return {}; }
    bool has_input(const std::string&) const override { return false; }
    bool has_output(const std::string&) const override { return false; }
    DType tensor_dtype(const std::string&) const override { return DType::kFloat32; }
    std::vector<int64_t> tensor_shape(const std::string&) const override { return {}; }
    std::vector<int64_t> input_profile_shape(const std::string&, int32_t,
                                             ProfileShapeSelector) const override {
        return {};
    }
    int32_t optimization_profile_count() const override { return 1; }
    void* device_ptr(const std::string&) const override { return nullptr; }
    void bind_external(const std::string&, void*) override {}
    void bind_external(const std::string&, void*, const std::vector<int64_t>&) override {}
    int32_t input_rank(const std::string&) const override { return 0; }
    bool input_is_dynamic(const std::string&) const override { return false; }
    void reset_execution_context() override {}
    void set_timing_label(std::string) override {}
    bool ok() const override { return true; }
    void keep_alive(std::shared_ptr<void>) override {}

  private:
    float values_[6] = {2, 0, 1, 0, 2, -100};
    float actions_[4] = {1, 0, 0, 1};
};
class RecordingBackend final : public IBackend {
  public:
    RecordingModule* engine{};
    std::unique_ptr<ITrtModule> create_module(const void*, std::size_t,
                                              const ModuleCreateOptions&) override {
        auto module = std::make_unique<RecordingModule>();
        engine = module.get();
        return module;
    }
    std::unique_ptr<ITrtModule>
    create_module_prebound(const void*, std::size_t, const ModuleCreateOptions&,
                           const std::vector<ModuleExternalBinding>&) override {
        return nullptr;
    }
    BackendDualProfileModules create_dual_profile_modules(const void*, std::size_t,
                                                          const ModuleCreateOptions&) override {
        return {};
    }
    const char* name() const override { return "test"; }
};
} // namespace

int main(int argc, char** argv) {
    try {
        if (argc != 7)
            return 2;
        for (int i = 3; i < argc; ++i) {
            BundleReader bad_reader(argv[i]);
            RecordingBackend unused;
            try {
                std::unique_ptr<ITask> bad(trtmc_create_family({bad_reader, unused}));
                throw std::runtime_error("invalid bundle capacity passed");
            } catch (const std::invalid_argument& error) {
                check(std::string(error.what()).find("invalid Laya bundle capacity: ") == 0 &&
                          !unused.engine,
                      "invalid capacity reached engine construction");
            }
        }
        {
            BundleReader boundary_reader(argv[2]);
            RecordingBackend limit;
            std::unique_ptr<ITask> maximum(trtmc_create_family({boundary_reader, limit}));
            check(maximum && limit.engine,
                  "maximum signed capacity did not reach engine construction");
        }
        RecordingBackend backend;
        BundleReader reader(argv[1]);
        std::unique_ptr<ITask> family(trtmc_create_family({reader, backend}));
        auto bindings = dynamic_cast<IModel&>(*family).task_bindings();
        check(bindings.size() == 1 &&
                  bindings.front().key.id == IDecisionRecordToScoredAnswers::kTask &&
                  bindings.front().fields.empty(),
              "unexpected family bindings");
        auto& task = *static_cast<IDecisionRecordToScoredAnswers*>(bindings.front().implementation);
        const DecisionRecordRequest request{
            R"({"state":"s","questions":{"second":{"type":"choice","instructions":"pick","criteria":["z","a","b"]},"first":{"type":"noul","instructions":"pick"}}})"};
        check(task.run({R"({"state":"s","questions":{}})"}, {}).scores.empty() &&
                  backend.engine->calls == 0,
              "empty questions invoked the engine");
        try {
            (void)task.run({"{}"}, {});
            throw std::runtime_error("invalid record passed");
        } catch (const std::invalid_argument&) {
        }
        const auto nested = R"({"state":)" + std::string(64, '[') + "0" + std::string(64, ']') +
                            R"(,"questions":{}})";
        const auto oversized = std::string(request.document) + std::string(4 * 1024 * 1024, ' ');
        const auto trailing = std::string(request.document) + std::string("\0{}", 3);
        for (const auto* invalid : {&nested, &oversized, &trailing}) {
            try {
                (void)task.run({*invalid}, {});
                throw std::runtime_error("record beyond the input limits passed");
            } catch (const std::invalid_argument&) {
            }
        }
        for (const auto* id : {"42", "null"}) {
            const std::string invalid =
                std::string(
                    R"({"state":"s","questions":{"q":{"type":"choice","instructions":"pick","criteria":[)") +
                id + "]}}}";
            try {
                (void)task.run({invalid}, {});
                throw std::runtime_error("invalid choice ID passed");
            } catch (const std::invalid_argument&) {
            }
        }
        const ConfigEntry extra{"max_state_tokens", std::int64_t{3}};
        try {
            (void)task.run(request, {&extra, 1});
            throw std::runtime_error("unsupported control passed");
        } catch (const ConfigError&) {
        }
        check(backend.engine->calls == 0, "invalid input reached the engine");
        for (auto invalid : {RecordingModule::Output::transposed, RecordingModule::Output::integer,
                             RecordingModule::Output::no_data}) {
            backend.engine->output = invalid;
            bool rejected = false;
            try {
                (void)task.run(request, {});
            } catch (const std::runtime_error&) {
                rejected = true;
            }
            check(rejected, "invalid engine output was read");
        }
        backend.engine->output = RecordingModule::Output::valid;
        const auto result = task.run(request, {});
        const auto& rows = result.scores;
        check(rows.size() == 2 && rows[0].question_id == "second" && rows[1].question_id == "first",
              "question order differs");
        check(rows[0].option_ids == std::vector<std::string>({"z", "a", "b"}) &&
                  rows[1].option_ids == std::vector<std::string>({"false", "true"}),
              "options or ragged output width differ");
        check(rows[0].logits == std::vector<float>({2, 0, 1}) &&
                  rows[1].logits == std::vector<float>({0, 2}) &&
                  std::abs(rows[1].probabilities[1] - 1.F / (1.F + std::exp(-2.F))) < 1e-6F,
              "calibrated scores differ");
        const auto response = nlohmann::json::parse(result.document);
        check(result.input_tokens > 0 &&
                  response.at("usage").at("input_tokens") == result.input_tokens &&
                  response.at("answers").at("second").at("choice") == "z",
              "decision response or token count differs");
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
