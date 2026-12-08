/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/mpt/runtime/decoder.h"

#include <cstdlib>
#include <iostream>
#include <string_view>

namespace {
struct State {
    bool fail_forward = false;
    bool fail_sync = false;
    int forwards = 0;
    int drains = 0;
    bool destroyed = false;
    bool input_alive_at_teardown = false;
};

class FakeEngine {
  public:
    explicit FakeEngine(State& state) : state_(state) {}
    ~FakeEngine() {
        state_.destroyed = true;
        state_.input_alive_at_teardown = input_ && *input_ == 7;
    }
    trtmc::TensorMap forward(const trtmc::TensorMap& inputs) {
        ++state_.forwards;
        if (state_.fail_forward) {
            input_ = static_cast<const std::int32_t*>(inputs.at("token_ids").data);
            throw std::runtime_error("enqueue failed");
        }
        return {};
    }
    void sync() {
        ++state_.drains;
        if (state_.fail_sync)
            throw std::runtime_error("drain failed");
    }

  private:
    State& state_;
    const std::int32_t* input_ = nullptr;
};

void expect(bool condition, std::string_view message) {
    if (!condition) {
        std::cerr << message << '\n';
        std::exit(1);
    }
}

void failure_retires_engine(bool sync_fails) {
    std::vector<std::int32_t> prefix{7};
    State state{true, sync_fails};
    trtmc::mpt::Decoder<FakeEngine> decoder(std::make_unique<FakeEngine>(state));
    try {
        decoder.forward(prefix);
        expect(false, "enqueue failure must propagate");
    } catch (const std::runtime_error& error) {
        expect(error.what() == std::string_view("enqueue failed"), "preserve the original failure");
    }
    expect(state.drains == 1, "drain pending uploads before retiring an engine");
    expect(state.destroyed && state.input_alive_at_teardown,
           "retire while prompt storage is valid");

    try {
        decoder.forward(prefix);
        expect(false, "a retired decoder must reject later calls");
    } catch (const std::runtime_error&) {
        expect(state.forwards == 1, "no enqueue may happen after retirement");
    }
}
} // namespace

int main() {
    std::vector<std::int32_t> prefix{7};
    State state;
    trtmc::mpt::Decoder<FakeEngine> decoder(std::make_unique<FakeEngine>(state));
    decoder.forward(prefix);
    decoder.forward(prefix);
    expect(state.forwards == 2 && state.drains == 0,
           "successful forwards do not retire the engine");
    failure_retires_engine(false);
    failure_retires_engine(true);
}
