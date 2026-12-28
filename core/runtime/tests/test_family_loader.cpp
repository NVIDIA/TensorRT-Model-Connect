/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "runtime/bundle/bundle_format.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_loader.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, const char* name) {
    if (!condition) {
        std::cerr << "FAIL: " << name << '\n';
        ++failures;
    }
}

void write_bundle(const std::filesystem::path& path, const std::string& family,
                  const std::string& task = "time_series_forecast",
                  const std::string& backend = "fake") {
    const std::string header = "{\"format\":1,\"family\":\"" + family + "\",\"task\":\"" + task +
                               "\",\"backend\":\"" + backend +
                               "\","
                               "\"sections\":{\"runtime.json\":{\"offset\":0,\"length\":2},"
                               "\"engine.plan\":{\"offset\":2,\"length\":4}}}";
    std::ofstream output(path, std::ios::binary);
    output.write(reinterpret_cast<const char*>(trtmc::kBundleMagic), 8);
    const std::uint64_t length = header.size();
    for (int shift = 0; shift < 64; shift += 8)
        output.put(static_cast<char>((length >> shift) & 0xffU));
    output.write(header.data(), static_cast<std::streamsize>(header.size()));
    output.write("{}PLAN", 6);
}

bool load_throws(const std::filesystem::path& bundle, const std::string& runtime_root) {
    try {
        (void)trtmc::load_task(bundle.string(), runtime_root);
        return false;
    } catch (const std::exception&) {
        return true;
    }
}

bool rtx_options_throw(const std::filesystem::path& bundle, const std::string& runtime_root) {
    try {
        (void)trtmc::load_task(bundle.string(), runtime_root, 0, "runtime.cache", true);
        return false;
    } catch (const std::invalid_argument&) {
        return true;
    }
}

void check_rtx_options(const std::filesystem::path& runtime_root,
                       const std::string& expected_cache_path, bool expected_cuda_graphs) {
    const auto library_path = runtime_root / "libtrtmc_backend_trt_rtx.so";
    void* handle = dlopen(library_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    check(handle != nullptr, "fake RTX backend remains loaded");
    if (handle == nullptr)
        return;

    using CachePathFn = const char* (*)();
    using CudaGraphsFn = bool (*)();
    const auto cache_path =
        reinterpret_cast<CachePathFn>(dlsym(handle, "trtmc_test_backend_last_runtime_cache_path"));
    const auto cuda_graphs =
        reinterpret_cast<CudaGraphsFn>(dlsym(handle, "trtmc_test_backend_last_cuda_graphs"));
    check(cache_path != nullptr, "fake RTX cache-path probe is exported");
    check(cuda_graphs != nullptr, "fake RTX CUDA-graphs probe is exported");
    if (cache_path != nullptr)
        check(expected_cache_path == cache_path(), "runtime cache path remains owned by value");
    if (cuda_graphs != nullptr)
        check(cuda_graphs() == expected_cuda_graphs,
              "CUDA-graphs option reaches delayed module creation");
    dlclose(handle);
}

template <class ExpectedException>
void check_declaration_failure(const std::filesystem::path& runtime_root,
                               const std::string& family_id, const std::string& expected_substring,
                               const char* label) {
    const auto bundle = runtime_root / (family_id + ".bundle");
    const auto sentinel_log = runtime_root / (family_id + ".factory_called.log");
    std::filesystem::remove(sentinel_log);
    ::setenv("TRTMC_TEST_FACTORY_CALL_LOG", sentinel_log.c_str(), 1);
    write_bundle(bundle, family_id);
    bool matched = false;
    try {
        (void)trtmc::load_task(bundle.string(), runtime_root.string());
    } catch (const ExpectedException& error) {
        matched = std::string(error.what()).find(expected_substring) != std::string::npos;
    } catch (...) {
        matched = false;
    }
    ::unsetenv("TRTMC_TEST_FACTORY_CALL_LOG");
    std::filesystem::remove(bundle);
    check(matched, label);
    check(!std::filesystem::exists(sentinel_log),
          "rejected plugin never invokes trtmc_create_family (persistent file sentinel)");
    std::filesystem::remove(sentinel_log);
}

void check_missing_dso_error(const std::filesystem::path& bundle_path,
                             const std::string& runtime_root, const std::string& backend_so,
                             const std::string& family_so, const char* label) {
    std::string message;
    try {
        (void)trtmc::load_task(bundle_path.string(), runtime_root);
    } catch (const std::runtime_error& error) {
        message = error.what();
    }
    check(message.find(backend_so) != std::string::npos &&
              message.find(family_so) != std::string::npos &&
              message.find("No fallback directory is searched.") != std::string::npos,
          label);
}

void test_external_family_declarations_and_concurrency(const std::filesystem::path& runtime_root) {
    // Positive control proving TRTMC_TEST_FACTORY_CALL_LOG actually records a valid factory call
    // (so the negative !exists(sentinel_log) checks below cannot pass vacuously).
    {
        const auto probe_bundle = runtime_root / "sentinel_probe.bundle";
        const auto probe_log = runtime_root / "sentinel_probe.factory_called.log";
        std::filesystem::remove(probe_log);
        ::setenv("TRTMC_TEST_FACTORY_CALL_LOG", probe_log.c_str(), 1);
        write_bundle(probe_bundle, "fake");
        auto probe_task = trtmc::load_task(probe_bundle.string(), runtime_root.string());
        ::unsetenv("TRTMC_TEST_FACTORY_CALL_LOG");
        check(dynamic_cast<trtmc::ITimeSeriesForecast*>(probe_task.get()) != nullptr,
              "sentinel positive control loads valid fake family");
        check(std::filesystem::exists(probe_log) && std::filesystem::file_size(probe_log) > 0,
              "valid factory invocation writes persistent sentinel log");
        std::filesystem::remove(probe_bundle);
        std::filesystem::remove(probe_log);
    }

    // Version mismatch, family-ID mismatch, and incomplete declaration all fail pre-factory.
    check_declaration_failure<trtmc::internal::VersionMismatch>(
        runtime_root, "bad_version", "runtime version mismatch",
        "wrong version with matching id throws VersionMismatch");
    check_declaration_failure<std::invalid_argument>(runtime_root, "bad_id", "identity mismatch",
                                                     "wrong family id throws invalid_argument");
    check_declaration_failure<std::invalid_argument>(
        runtime_root, "only_version", "must declare both",
        "incomplete declaration throws invalid_argument");

    // Failed load is not cached: swapping in a matching plugin succeeds on reload.
    const auto reload_dir = runtime_root / "reload-dir";
    std::filesystem::remove_all(reload_dir);
    std::filesystem::create_directories(reload_dir);
    const auto reload_bundle = reload_dir / "declared_ok.bundle";
    const auto reload_so = reload_dir / "libtrtmc_model_declared_ok.so";
    std::filesystem::copy_file(runtime_root / "libtrtmc_backend_fake.so",
                               reload_dir / "libtrtmc_backend_fake.so",
                               std::filesystem::copy_options::overwrite_existing);
    write_bundle(reload_bundle, "declared_ok");
    std::filesystem::copy_file(runtime_root / "libtrtmc_model_bad_version.so", reload_so,
                               std::filesystem::copy_options::overwrite_existing);
    bool failed_first = false;
    try {
        (void)trtmc::load_task(reload_bundle.string(), reload_dir.string());
    } catch (const trtmc::internal::VersionMismatch&) {
        failed_first = true;
    }
    check(failed_first, "initial bad version plugin fails load");
    std::filesystem::copy_file(runtime_root / "libtrtmc_model_declared_ok.so", reload_so,
                               std::filesystem::copy_options::overwrite_existing);
    auto reloaded = trtmc::load_task(reload_bundle.string(), reload_dir.string());
    check(dynamic_cast<trtmc::ITimeSeriesForecast*>(reloaded.get()) != nullptr,
          "failed family load is not cached and succeeds after replacement");
    std::filesystem::remove_all(reload_dir);

    // Concurrent first-time load of hidden-visibility macro-declared external family.
    const auto concurrent_bundle = runtime_root / "declared_ok.bundle";
    write_bundle(concurrent_bundle, "declared_ok");
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::atomic<int> successes{0};
    constexpr int kThreads = 8;
    std::vector<std::thread> workers;
    workers.reserve(kThreads);
    for (int i = 0; i < kThreads; ++i) {
        workers.emplace_back([&] {
            ready.fetch_add(1);
            while (!go.load())
                std::this_thread::yield();
            try {
                auto loaded = trtmc::load_task(concurrent_bundle.string(), runtime_root.string());
                if (dynamic_cast<trtmc::ITimeSeriesForecast*>(loaded.get()) != nullptr)
                    successes.fetch_add(1);
            } catch (...) {
            }
        });
    }
    while (ready.load() < kThreads)
        std::this_thread::yield();
    go.store(true);
    for (auto& worker : workers)
        worker.join();
    std::filesystem::remove(concurrent_bundle);
    check(successes.load() == kThreads, "concurrent first-time load succeeds with hidden "
                                        "visibility and TRTMC_DECLARE_EXTERNAL_FAMILY");
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        std::cerr << "usage: test_family_loader RUNTIME_ROOT\n";
        return 2;
    }
    const std::filesystem::path runtime_root(argv[1]);
    const auto bundle_path = runtime_root / "fake.bundle";
    write_bundle(bundle_path, "fake");

    auto task = trtmc::load_task(bundle_path.string(), runtime_root.string());
    auto* forecast = dynamic_cast<trtmc::ITimeSeriesForecast*>(task.get());
    check(forecast != nullptr, "load returns forecast interface");
    const float values[] = {1.0F, 2.0F, 3.0F};
    const float mask[] = {1.0F, 1.0F, 1.0F};
    const auto result = forecast->forecast({values, mask});
    check(result.values == std::vector<float>({1.0F, 2.0F, 3.0F}), "forecast dispatched");
    check(result.shape == std::vector<std::int64_t>({1, 3}), "forecast shape returned");

    auto second_task = trtmc::load_task(bundle_path.string(), runtime_root.string());
    check(dynamic_cast<trtmc::ITimeSeriesForecast*>(second_task.get()) != nullptr,
          "backend and family DSO cache supports a second load");

    auto sized_task = trtmc::load_task(bundle_path.string(), runtime_root.string(), 4096);
    auto* sized_forecast = dynamic_cast<trtmc::ITimeSeriesForecast*>(sized_task.get());
    const auto sized_result = sized_forecast->forecast({values, mask});
    check(sized_result.shape == std::vector<std::int64_t>({4096, 3}),
          "runtime KV bytes reach the selected family directly");
    check(rtx_options_throw(bundle_path, runtime_root.string()),
          "TensorRT-RTX options reject a non-RTX bundle");

    const auto rtx_bundle = runtime_root / "fake-rtx.bundle";
    write_bundle(rtx_bundle, "fake", "time_series_forecast", "trt_rtx");
    const std::string expected_cache_path = (runtime_root / std::string(256, 'r')).string();
    std::unique_ptr<trtmc::ITask> rtx_task;
    {
        std::string caller_owned_cache_path = expected_cache_path;
        rtx_task = trtmc::load_task(rtx_bundle.string(), runtime_root.string(), 0,
                                    caller_owned_cache_path, true);
    }
    auto* rtx_forecast = dynamic_cast<trtmc::ITimeSeriesForecast*>(rtx_task.get());
    check(rtx_forecast != nullptr, "RTX load returns forecast interface");
    if (rtx_forecast != nullptr)
        (void)rtx_forecast->forecast({values, mask});
    check_rtx_options(runtime_root, expected_cache_path, true);

    const std::string second_cache_path = (runtime_root / std::string(256, 's')).string();
    auto second_rtx_task =
        trtmc::load_task(rtx_bundle.string(), runtime_root.string(), 0, second_cache_path, false);
    auto* second_rtx_forecast = dynamic_cast<trtmc::ITimeSeriesForecast*>(second_rtx_task.get());
    check(second_rtx_forecast != nullptr, "second RTX load returns forecast interface");
    if (second_rtx_forecast != nullptr)
        (void)second_rtx_forecast->forecast({values, mask});
    check_rtx_options(runtime_root, second_cache_path, false);
    if (rtx_forecast != nullptr)
        (void)rtx_forecast->forecast({values, mask});
    check_rtx_options(runtime_root, expected_cache_path, true);

    auto automatic_task = trtmc::load_task(bundle_path.string());
    check(dynamic_cast<trtmc::ITimeSeriesForecast*>(automatic_task.get()) != nullptr,
          "empty runtime root loads DSOs beside libtrtmc_runtime");
    check_missing_dso_error(bundle_path, (runtime_root / "missing").string(),
                            "libtrtmc_backend_fake.so", "libtrtmc_model_fake.so",
                            "missing backend reports both required DSOs without fallback");
    const auto missing_family_bundle = runtime_root / "missing_family.bundle";
    write_bundle(missing_family_bundle, "missing_family");
    check_missing_dso_error(missing_family_bundle, runtime_root.string(),
                            "libtrtmc_backend_fake.so", "libtrtmc_model_missing_family.so",
                            "missing family plugin reports both required DSOs without fallback");
    std::filesystem::remove(missing_family_bundle);

    const auto unsafe_bundle = runtime_root / "unsafe.bundle";
    write_bundle(unsafe_bundle, "../fake");
    check(load_throws(unsafe_bundle, runtime_root.string()), "unsafe family id rejected");

    const auto mismatch_bundle = runtime_root / "mismatch.bundle";
    write_bundle(mismatch_bundle, "fake", "text_generation");
    check(load_throws(mismatch_bundle, runtime_root.string()),
          "factory task must exactly match bundle task");

    test_external_family_declarations_and_concurrency(runtime_root);

    std::filesystem::remove(bundle_path);
    std::filesystem::remove(unsafe_bundle);
    std::filesystem::remove(mismatch_bundle);
    std::filesystem::remove(rtx_bundle);
    std::cerr << (failures == 0 ? "ALL PASSED\n" : "SOME FAILED\n");
    return failures;
}
