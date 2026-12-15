/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/internal/action.h"
#include "trtmc/internal/model.h"
#include "trtmc/internal/stream.h"
#include "trtmc/runtime/family_factory.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <limits>
#include <mutex>

namespace {
using namespace trtmc;
using namespace trtmc::internal;

// Only the family fixture implements queue mechanics. No physical controller or
// TensorRT workload is executed by these protocol tests.
std::atomic<bool> block_next{false}, entered{false};
std::mutex block_mutex;
std::condition_variable block_condition;
bool unblock = false;
std::atomic<void (*)(void*)> reenter_next{nullptr};
std::atomic<void*> reentry_context{nullptr};
void maybe_reenter() {
    if (const auto callback = reenter_next.exchange(nullptr))
        callback(reentry_context.load());
}
void maybe_block() {
    if (!block_next.exchange(false))
        return;
    std::unique_lock<std::mutex> lock(block_mutex);
    entered = true;
    if (!block_condition.wait_for(lock, std::chrono::seconds(5), [] { return unblock; }))
        throw std::runtime_error("action fixture blocking test timed out");
}
std::string tag(ConfigView config) {
    std::string value = "default";
    bool seen = false;
    for (const auto& entry : config) {
        if (entry.name != "tag" || seen || !std::holds_alternative<std::string_view>(entry.value))
            throw ConfigError("unknown, duplicate or mistyped action tag");
        value = std::get<std::string_view>(entry.value);
        seen = true;
    }
    return value;
}
void shape_and_state(const ImageStateObservation& input) {
    if (input.image.height != 1 || input.image.width != 1 || input.image.channels != 3 ||
        input.state.size() != 2)
        throw std::invalid_argument("fixture requires one RGB pixel and two state values");
    for (const auto value : input.state)
        if (!std::isfinite(value))
            throw std::invalid_argument("fixture state must be finite on every action call");
}
float image_value(const ImageView& image) {
    return image.format == ImageFormat::Float32
               ? static_cast<const float*>(image.data)[0]
               : static_cast<const uint8_t*>(image.data)[0] / 255.0F;
}
ActionSequenceResult predict(const ImageStateObservation& input, const std::string& name) {
    shape_and_state(input);
    const auto pixel = image_value(input.image);
    if (!std::isfinite(pixel) || pixel < 0 || pixel > 1)
        throw std::invalid_argument("fixture image is outside input range");
    return {{{input.state[0] + pixel, -3, input.state[1], 8}, 2, 2},
            {"fixture." + name, {"left", "right"}, {}, "", "unnormalized"},
            {},
            {}};
}
bool within(Span<const float> values) {
    for (const auto value : values)
        if (!std::isfinite(value) || std::abs(value) > 5)
            return false;
    return true;
}
class Session final : public IImageStateActionSession {
  public:
    Session(std::string name, std::string mode) : name_(std::move(name)), mode_(std::move(mode)) {}
    ActionStepResult act(const ImageStateObservation& input, ConfigView config) override {
        if (!config.empty())
            throw ConfigError("fixture act accepts no config; tag belongs to creation");
        shape_and_state(input);
        maybe_block();
        maybe_reenter();
        bool started = false;
        double milliseconds = 0;
        if (cursor_ >= queue_.values.rows) {
            queue_ = predict(input, name_);
            cursor_ = 0;
            started = true;
            milliseconds = static_cast<double>(++refills_);
        }
        const auto begin = queue_.values.values.begin() + static_cast<std::ptrdiff_t>(cursor_ * 2);
        ActionSequenceResult step{{{begin, begin + 2}, 1, 2}, queue_.schema, {}, {}};
        ++cursor_;
        const bool bounds = within({step.values.values.data(), step.values.values.size()});
        if (mode_ == "bad_step") {
            step.values.rows = 2;
            step.values.values.insert(step.values.values.end(), {0, 0});
        }
        return {std::move(step), bounds, started, milliseconds};
    }
    void reset() override {
        maybe_block();
        maybe_reenter();
        queue_ = {};
        cursor_ = 0; // Family-owned queue and execution-state reset.
    }

  private:
    std::string name_, mode_;
    ActionSequenceResult queue_;
    uint64_t cursor_{0}, refills_{0};
};
class OtherSession final : public ITextStream {
  public:
    std::optional<TextStreamEvent> next(std::int64_t) override {
        return TextStreamEvent{StreamEventKind::Cancelled, {}, {}, std::nullopt};
    }
    void cancel() noexcept override {}
};
class ActionFixture final : public IModel,
                            public IImageStateToActionChunk,
                            public IImagesStateTextToActionChunk,
                            public IImageStateActionQueue,
                            public IStreamingTextContinuation {
  public:
    explicit ActionFixture(std::string mode) : mode_(std::move(mode)) {}
    const char* task() const noexcept override { return mode_.c_str(); }
    std::vector<TaskInstance> task_bindings() override {
        if (mode_ == "none" || mode_ == "example_recorded_unsupported")
            return {};
        if (mode_ == "multi_image" || mode_ == "multi_image_bad_chunk")
            return {bind<IImagesStateTextToActionChunk>(*this)};
        std::vector<TaskInstance> tasks{
            bind<IImageStateToActionChunk>(*this, fields_for(IImageStateToActionChunk::kTask)),
            bind<IImageStateActionQueue>(*this, fields_for(IImageStateActionQueue::kTask))};
        if (mode_ == "with_stream")
            tasks.push_back(bind<IStreamingTextContinuation>(*this));
        return tasks;
    }
    trtmc::Span<const ConfigField> fields_for(std::string_view) const {
        if (mode_.find("example_recorded") == 0)
            return {};
        static const ConfigField declared[] = {
            {"tag", ConfigKind::String, ConfigValue{std::string_view{"default"}},
             "Synthetic schema tag for chunk run or queue creation; act accepts no config."}};
        return declared;
    }
    // Cameras are routed by name, never by position. Row 0 mixes each camera's
    // first pixel with one state value; row 1 echoes what the Core delivered
    // (text bytes, image count, state count) so tests can see exact pass-through.
    ImagesStateTextActionChunkResult run(const ImagesStateTextToActionChunkRequest& input,
                                         ConfigView config) override {
        if (!config.empty())
            throw ConfigError("multi-image fixture declares no config");
        const auto& observation = input.observation;
        if (observation.images.size() != 2 || observation.state.size() != 2 ||
            observation.text.empty())
            throw std::invalid_argument("fixture requires two cameras, two state values and text");
        const ImageView* camera_a = nullptr;
        const ImageView* camera_b = nullptr;
        for (const auto& named : observation.images) {
            if (named.image.height != 1 || named.image.width != 1 || named.image.channels != 3)
                throw std::invalid_argument("fixture cameras must be one RGB pixel");
            if (named.name == "cam_a")
                camera_a = &named.image;
            else if (named.name == "cam_b")
                camera_b = &named.image;
            else
                throw std::invalid_argument("fixture received an unknown camera name");
        }
        if (camera_a == nullptr || camera_b == nullptr)
            throw std::invalid_argument("fixture is missing a required camera");
        ActionSequenceResult actions{
            {{observation.state[0] + image_value(*camera_a),
              observation.state[1] + image_value(*camera_b),
              static_cast<float>(observation.text.size()),
              static_cast<float>(observation.images.size() + 10 * observation.state.size())},
             2,
             2},
            {"fixture.multi_image", {"first", "second"}, {}, "", "unnormalized"},
            {},
            {}};
        if (mode_ == "multi_image_bad_chunk")
            actions.values.values.pop_back();
        const bool bounds = within({actions.values.values.data(), actions.values.values.size()});
        return {std::move(actions), bounds, static_cast<double>(200 + (++stateless_calls_))};
    }
    ImageStateActionChunkResult run(const ImageStateToActionChunkRequest& input,
                                    ConfigView config) override {
        if (mode_.find("example_recorded") == 0) {
            if (mode_ == "example_recorded_fail")
                throw std::runtime_error("recorded fixture provider failed");
            const auto& observation = input.observation;
            if (!config.empty() || observation.image.height != 480 ||
                observation.image.width != 640 || observation.image.channels != 3 ||
                observation.image.format != ImageFormat::Float32 || observation.state.size() != 14)
                throw std::invalid_argument(
                    "recorded fixture requires the exact example input contract");
            for (size_t index = 0; index < observation.state.size(); ++index)
                if (observation.state[index] != static_cast<float>(index))
                    throw std::invalid_argument("recorded fixture state was changed or reordered");
            if (image_value(observation.image) != 1.0F)
                throw std::invalid_argument("recorded image normalization was changed");
            if (++stateless_calls_ != 1)
                throw std::logic_error("recorded replay predicted more than one chunk");
            ActionSequenceResult result;
            result.values.rows = mode_ == "example_recorded_bad_shape" ? 99 : 100;
            result.values.columns = 14;
            result.schema = {"fixture.recorded", {}, {}, "", "unnormalized"};
            for (uint64_t step = 0; step < result.values.rows; ++step)
                for (int32_t joint = 0; joint < 14; ++joint)
                    result.values.values.push_back(static_cast<float>(100 * step + joint) - 700);
            return {std::move(result), false, 101.0};
        }
        maybe_block();
        maybe_reenter();
        auto result = predict(input.observation, tag(config));
        const bool bounds = within({result.values.values.data(), result.values.values.size()});
        if (mode_ == "bad_chunk")
            result.values.values.pop_back();
        return {std::move(result), bounds, static_cast<double>(100 + (++stateless_calls_))};
    }
    std::unique_ptr<IImageStateActionSession> create_action_session(ConfigView config) override {
        const auto name = tag(config);
        if (mode_ == "null_queue")
            return nullptr;
        if (mode_ == "throw_queue")
            throw std::runtime_error("fixture queue creation failed");
        return std::make_unique<Session>(name, mode_);
    }
    std::unique_ptr<ITextStream> start(const TextContinuationRequest&, ConfigView) override {
        return std::make_unique<OtherSession>();
    }

  private:
    std::string mode_;
    uint64_t stateless_calls_{0};
};
class TrajectoryFixture final : public IModel,
                                public ITrajectoryToControlPredictions,
                                public IImageStateActionQueue {
  public:
    explicit TrajectoryFixture(std::string mode) : mode_(std::move(mode)) {}
    const char* task() const noexcept override { return mode_.c_str(); }
    std::vector<TaskInstance> task_bindings() override {
        if (mode_ == "trajectory_with_queue")
            return {bind<ITrajectoryToControlPredictions>(*this),
                    bind<IImageStateActionQueue>(*this)};
        return {bind<ITrajectoryToControlPredictions>(*this)};
    }
    std::unique_ptr<IImageStateActionSession> create_action_session(ConfigView) override {
        return std::make_unique<Session>("trajectory", "");
    }
    TrajectoryControlPredictionsResult run(const TrajectoryToControlPredictionsRequest& input,
                                           ConfigView) override {
        maybe_block();
        maybe_reenter();
        auto copy = [](const FloatMatrixView& matrix) {
            return FloatMatrix{
                {matrix.values.begin(), matrix.values.end()}, matrix.rows, matrix.columns};
        };
        TrajectoryControlPredictionsResult result{copy(input.states), copy(input.actions),
                                                  copy(input.returns_to_go)};
        for (size_t row = 0; row < input.timesteps.size(); ++row) {
            result.states.values[row * input.states.columns] +=
                static_cast<float>(input.timesteps[row]);
            result.returns_to_go.values[row] =
                input.attention_mask.empty() ? 1 : input.attention_mask[row];
        }
        result.actions.values[0] = static_cast<float>(++calls_);
        if (mode_ == "trajectory_bad_shape")
            result.states.rows += 1;
        if (mode_ == "trajectory_bad_width") {
            result.actions.columns += 1;
            result.actions.values.resize(result.actions.rows * result.actions.columns);
        }
        if (mode_ == "trajectory_nonfinite")
            result.returns_to_go.values[0] = std::numeric_limits<float>::quiet_NaN();
        return result;
    }

  private:
    std::string mode_;
    unsigned calls_{0};
};
class DeclaredOnly final : public IModel {
  public:
    const char* task() const noexcept override { return "missing"; }
    std::vector<TaskInstance> task_bindings() override { return {}; }
};
// Independent old-path fixture, not an adapter over a new SDK implementation.
class ExistingRecorded final : public trtmc::IRobotControl {
  public:
    RobotActionChunk predict_action_chunk(const RobotObservation& input) override {
        if (++calls_ != 1 || input.image_height != 480 || input.image_width != 640 ||
            input.image_channels != 3 || input.state.size() != 14 || input.image_pixels.empty() ||
            input.image_pixels[0] != 1.0F)
            throw std::invalid_argument("old recorded fixture received the wrong observation");
        for (size_t index = 0; index < input.state.size(); ++index)
            if (input.state[index] != static_cast<float>(index))
                throw std::invalid_argument("old recorded state was changed");
        RobotActionChunk result{{}, 100, 14, false, 101};
        for (int32_t step = 0; step < 100; ++step)
            for (int32_t joint = 0; joint < 14; ++joint)
                result.actions.push_back(static_cast<float>(100 * step + joint - 700));
        return result;
    }
    RobotAction act(const RobotObservation&) override {
        throw std::logic_error("recorded example must not consume a queue");
    }
    void reset() override { throw std::logic_error("stateless example must not reset a queue"); }

  private:
    int calls_{0};
};
} // namespace
extern "C" trtmc::ITask* trtmc_create_family(const trtmc::FamilyContext& context) {
    if (context.reader.info().family != "action_fixture")
        throw std::runtime_error("wrong fixture family");
    if (context.reader.info().task == "missing")
        return new DeclaredOnly;
    if (context.reader.info().task == trtmc::IRobotControl::kTask)
        return new ExistingRecorded;
    if (context.reader.info().task.find("trajectory") == 0)
        return new TrajectoryFixture(context.reader.info().task);
    return new ActionFixture(context.reader.info().task);
}
// Deterministic synchronization belongs only to this protocol fixture.
extern "C" void trtmc_action_fixture_block_next() {
    std::lock_guard<std::mutex> lock(block_mutex);
    unblock = false;
    entered = false;
    block_next = true;
}
extern "C" int trtmc_action_fixture_entered() {
    return entered.load() ? 1 : 0;
}
extern "C" void trtmc_action_fixture_unblock() {
    {
        std::lock_guard<std::mutex> lock(block_mutex);
        unblock = true;
    }
    block_condition.notify_all();
}
extern "C" void trtmc_action_fixture_reenter_next(void (*callback)(void*), void* context) {
    reentry_context = context;
    reenter_next = callback;
}
