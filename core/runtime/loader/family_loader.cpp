/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "trtmc/runtime/family_loader.h"

#include "runtime/bundle/bundle_format.h"
#include "trtmc/internal/model.h"
#include "trtmc/runtime/family_factory.h"
#include "trtmc/runtime/trt_backend.h"

#include <dlfcn.h>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

#ifndef TRTMC_RUNTIME_VERSION_STRING
#error "TRTMC_RUNTIME_VERSION_STRING must be defined when building trtmc_runtime"
#endif

namespace trtmc {

namespace {

namespace fs = std::filesystem;

using CreateBackendFn = IBackend* (*)();
using DestroyBackendFn = void (*)(IBackend*);

bool is_safe_id(const std::string& value) {
    if (value.empty() || value.front() < 'a' || value.front() > 'z')
        return false;
    for (const unsigned char character : value) {
        if ((character >= 'a' && character <= 'z') || (character >= '0' && character <= '9') ||
            character == '_') {
            continue;
        }
        return false;
    }
    return true;
}

void require_safe_id(const std::string& field, const std::string& value) {
    if (!is_safe_id(value)) {
        throw std::runtime_error("Bundle " + field + " must match [a-z][a-z0-9_]*: '" + value +
                                 "'");
    }
}

fs::path absolute_path(const fs::path& path, const char* description) {
    std::error_code error;
    fs::path result = fs::absolute(path, error);
    if (error)
        throw std::runtime_error("Unable to resolve " + std::string(description) + " '" +
                                 path.string() + "': " + error.message());
    return result.lexically_normal();
}

fs::path resolve_runtime_root(const std::string& runtime_root) {
    if (!runtime_root.empty())
        return absolute_path(runtime_root, "runtime_root");

    static const char runtime_library_anchor = 0;
    Dl_info info{};
    if (dladdr(&runtime_library_anchor, &info) == 0 || info.dli_fname == nullptr ||
        info.dli_fname[0] == '\0') {
        throw std::runtime_error("Unable to locate the loaded libtrtmc_runtime shared library; "
                                 "specify runtime_root explicitly");
    }
    const fs::path library = absolute_path(info.dli_fname, "loaded runtime library");
    if (library.parent_path().empty())
        throw std::runtime_error("Loaded runtime library has no parent directory: '" +
                                 library.string() + "'");
    return library.parent_path();
}

class SharedLibrary {
  public:
    explicit SharedLibrary(const fs::path& path, const std::string& failure_hint = {})
        : path_(path.string()) {
        dlerror();
        handle_ = dlopen(path_.c_str(), RTLD_NOW | RTLD_LOCAL);
        if (handle_ == nullptr) {
            const char* error = dlerror();
            std::string message = "Unable to load '" + path_ +
                                  "': " + (error != nullptr ? error : "unknown dlopen error");
            if (!failure_hint.empty())
                message += ". " + failure_hint;
            throw std::runtime_error(std::move(message));
        }
    }

    SharedLibrary(const SharedLibrary&) = delete;
    SharedLibrary& operator=(const SharedLibrary&) = delete;

    ~SharedLibrary() {
        if (handle_ != nullptr)
            dlclose(handle_);
    }

    const std::string& path() const noexcept { return path_; }

    void* optional_symbol(const char* name) const {
        dlerror();
        void* symbol = dlsym(handle_, name);
        if (dlerror() != nullptr)
            return nullptr;
        return symbol;
    }

    void* require_symbol(const char* name) const {
        void* symbol = optional_symbol(name);
        if (symbol == nullptr) {
            throw std::runtime_error("Library '" + path_ + "' is missing required symbol '" + name +
                                     "'");
        }
        return symbol;
    }

  private:
    std::string path_;
    void* handle_{nullptr};
};

std::string missing_runtime_root_hint(const std::string& backend_id, const std::string& family_id) {
    return "The runtime root must contain both libtrtmc_backend_" + backend_id +
           ".so and libtrtmc_model_" + family_id + ".so. No fallback directory is searched.";
}

class BackendLibrary {
  public:
    BackendLibrary(const fs::path& runtime_root, const std::string& backend_id,
                   const std::string& family_id)
        : library_(runtime_root / ("libtrtmc_backend_" + backend_id + ".so"),
                   missing_runtime_root_hint(backend_id, family_id)) {
        const auto create =
            reinterpret_cast<CreateBackendFn>(library_.require_symbol("trtmc_create_backend"));
        destroy_ =
            reinterpret_cast<DestroyBackendFn>(library_.require_symbol("trtmc_destroy_backend"));
        backend_ = create();
        if (backend_ == nullptr)
            throw std::runtime_error("trtmc_create_backend returned nullptr");

        const char* actual_name = backend_->name();
        if (actual_name == nullptr || backend_id != actual_name) {
            const std::string actual = actual_name != nullptr ? actual_name : "<null>";
            destroy_(backend_);
            backend_ = nullptr;
            throw std::runtime_error("Backend identity mismatch: bundle requested '" + backend_id +
                                     "' but DSO created '" + actual + "'");
        }
    }

    BackendLibrary(const BackendLibrary&) = delete;
    BackendLibrary& operator=(const BackendLibrary&) = delete;

    ~BackendLibrary() {
        if (backend_ != nullptr)
            destroy_(backend_);
    }

    IBackend& get() const { return *backend_; }

  private:
    SharedLibrary library_;
    IBackend* backend_{nullptr};
    DestroyBackendFn destroy_{nullptr};
};

std::string format_reported_value(const char* value) {
    return (value != nullptr && value[0] != '\0') ? std::string(value) : std::string("<empty>");
}

void verify_family_version(const std::string& path, FamilyStringFn version_fn) {
    const char* actual = version_fn();
    const std::string_view expected(TRTMC_RUNTIME_VERSION_STRING);
    if (actual == nullptr || actual[0] == '\0' || expected != actual) {
        throw internal::VersionMismatch(
            "Family plugin '" + path + "' runtime version mismatch: expected '" +
            std::string(expected) + "', got '" + format_reported_value(actual) + "'");
    }
}

void verify_family_id(const std::string& path, const std::string& expected_id,
                      FamilyStringFn id_fn) {
    const char* actual = id_fn();
    if (actual == nullptr || actual[0] == '\0' || expected_id != actual) {
        throw std::invalid_argument("Family plugin '" + path +
                                    "' identity mismatch: bundle requested '" + expected_id +
                                    "', plugin declared '" + format_reported_value(actual) + "'");
    }
}

void verify_family_declarations(const SharedLibrary& library, const std::string& family_id) {
    const auto version_fn =
        reinterpret_cast<FamilyStringFn>(library.optional_symbol(kFamilyRuntimeVersionSymbol));
    const auto id_fn = reinterpret_cast<FamilyStringFn>(library.optional_symbol(kFamilyIdSymbol));
    if (version_fn == nullptr && id_fn == nullptr)
        return;
    if (version_fn == nullptr || id_fn == nullptr) {
        throw std::invalid_argument("Family plugin '" + library.path() + "' must declare both " +
                                    kFamilyRuntimeVersionSymbol + " and " + kFamilyIdSymbol);
    }
    verify_family_version(library.path(), version_fn);
    verify_family_id(library.path(), family_id, id_fn);
}

class FamilyLibrary {
  public:
    FamilyLibrary(const fs::path& runtime_root, const std::string& backend_id,
                  const std::string& family_id)
        : library_(runtime_root / ("libtrtmc_model_" + family_id + ".so"),
                   missing_runtime_root_hint(backend_id, family_id)),
          create_(reinterpret_cast<CreateFamilyFn>(library_.require_symbol(kCreateFamilySymbol))) {
        verify_family_declarations(library_, family_id);
    }

    FamilyLibrary(const FamilyLibrary&) = delete;
    FamilyLibrary& operator=(const FamilyLibrary&) = delete;

    ITask* create(const FamilyContext& context) const { return create_(context); }

  private:
    SharedLibrary library_;
    CreateFamilyFn create_{nullptr};
};

class RuntimeOptionsBackend final : public IBackend {
  public:
    RuntimeOptionsBackend(IBackend& backend, std::string runtime_cache_path, bool cuda_graphs)
        : backend_(backend), runtime_cache_path_(std::move(runtime_cache_path)),
          cuda_graphs_(cuda_graphs) {}

    std::unique_ptr<ITrtModule> create_module(const void* plan_data, size_t plan_size,
                                              const ModuleCreateOptions& options) override {
        return backend_.create_module(plan_data, plan_size, with_runtime_options(options));
    }

    std::unique_ptr<ITrtModule>
    create_module_prebound(const void* plan_data, size_t plan_size,
                           const ModuleCreateOptions& options,
                           const std::vector<ModuleExternalBinding>& bindings) override {
        return backend_.create_module_prebound(plan_data, plan_size, with_runtime_options(options),
                                               bindings);
    }

    BackendDualProfileModules
    create_dual_profile_modules(const void* plan_data, size_t plan_size,
                                const ModuleCreateOptions& options) override {
        return backend_.create_dual_profile_modules(plan_data, plan_size,
                                                    with_runtime_options(options));
    }

    const char* name() const override { return backend_.name(); }

  private:
    ModuleCreateOptions with_runtime_options(ModuleCreateOptions options) const {
        options.runtime_cache_path = runtime_cache_path_.c_str();
        options.cuda_graphs = cuda_graphs_;
        return options;
    }

    IBackend& backend_;
    std::string runtime_cache_path_;
    bool cuda_graphs_;
};

struct ConfiguredBackendKey {
    IBackend* backend{nullptr};
    std::string runtime_cache_path;
    bool cuda_graphs{false};

    bool operator==(const ConfiguredBackendKey& other) const noexcept {
        return backend == other.backend && runtime_cache_path == other.runtime_cache_path &&
               cuda_graphs == other.cuda_graphs;
    }
};

struct ConfiguredBackendKeyHash {
    std::size_t operator()(const ConfiguredBackendKey& key) const noexcept {
        std::size_t value = std::hash<IBackend*>{}(key.backend);
        value ^= std::hash<std::string>{}(key.runtime_cache_path) + 0x9e3779b9U + (value << 6U) +
                 (value >> 2U);
        value ^= std::hash<bool>{}(key.cuda_graphs) + 0x9e3779b9U + (value << 6U) + (value >> 2U);
        return value;
    }
};

struct RuntimeLibraryCache {
    std::mutex mutex;
    std::unordered_map<std::string, std::unique_ptr<BackendLibrary>> backends;
    std::unordered_map<std::string, std::unique_ptr<FamilyLibrary>> families;
    std::unordered_map<std::string, std::unique_ptr<SharedLibrary>> byok_extensions;
    std::unordered_map<ConfiguredBackendKey, std::unique_ptr<RuntimeOptionsBackend>,
                       ConfiguredBackendKeyHash>
        configured_backends;
};

RuntimeLibraryCache& runtime_library_cache() {
    // The cache deliberately lives until process exit. Family tasks may defer
    // module creation, so their code, backend, and immutable runtime-options
    // adapter must never be unloaded underneath them.
    static RuntimeLibraryCache* cache = new RuntimeLibraryCache();
    return *cache;
}

IBackend& cached_backend(const fs::path& runtime_root, const std::string& backend_id,
                         const std::string& family_id) {
    const std::string path = (runtime_root / ("libtrtmc_backend_" + backend_id + ".so")).string();
    auto& cache = runtime_library_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    const auto found = cache.backends.find(path);
    if (found != cache.backends.end())
        return found->second->get();

    auto library = std::make_unique<BackendLibrary>(runtime_root, backend_id, family_id);
    IBackend& backend = library->get();
    cache.backends.emplace(path, std::move(library));
    return backend;
}

IBackend& cached_configured_backend(IBackend& backend, const std::string& runtime_cache_path,
                                    bool cuda_graphs) {
    ConfiguredBackendKey key{&backend, runtime_cache_path, cuda_graphs};
    auto& cache = runtime_library_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    const auto found = cache.configured_backends.find(key);
    if (found != cache.configured_backends.end())
        return *found->second;

    auto configured =
        std::make_unique<RuntimeOptionsBackend>(backend, runtime_cache_path, cuda_graphs);
    IBackend& result = *configured;
    cache.configured_backends.emplace(std::move(key), std::move(configured));
    return result;
}

FamilyLibrary& cached_family(const fs::path& runtime_root, const std::string& backend_id,
                             const std::string& family_id) {
    const std::string path = (runtime_root / ("libtrtmc_model_" + family_id + ".so")).string();
    auto& cache = runtime_library_cache();
    std::lock_guard<std::mutex> lock(cache.mutex);
    const auto found = cache.families.find(path);
    if (found != cache.families.end())
        return *found->second;

    auto library = std::make_unique<FamilyLibrary>(runtime_root, backend_id, family_id);
    FamilyLibrary& family = *library;
    cache.families.emplace(path, std::move(library));
    return family;
}

void require_matching_task(const BundleInfo& info, const ITask& task) {
    const char* actual = task.task();
    if (actual == nullptr || info.task != actual) {
        throw std::runtime_error("Family factory task mismatch: bundle declares '" + info.task +
                                 "' but factory returned '" +
                                 (actual != nullptr ? std::string(actual) : std::string("<null>")) +
                                 "'");
    }
}

} // namespace

void preload_byok_kernel(const std::string& runtime_root, const std::string& library,
                         const std::string& function, const std::string& kernel_name) {
    if (library.empty() || function.empty() || kernel_name.empty())
        throw std::invalid_argument("BYOK library, function, and kernel name must be non-empty");
    using LoadKernel = const char* (*)(const char*, const char*, const char*) noexcept;
    const auto path = resolve_runtime_root(runtime_root) / "libtrtmc_byok_tvm_ffi.so";
    LoadKernel load;
    {
        auto& cache = runtime_library_cache();
        const std::lock_guard<std::mutex> lock(cache.mutex);
        auto found = cache.byok_extensions.find(path.string());
        if (found == cache.byok_extensions.end()) {
            auto extension = std::make_unique<SharedLibrary>(path);
            load =
                reinterpret_cast<LoadKernel>(extension->require_symbol("trtmc_load_byok_kernel"));
            cache.byok_extensions.emplace(path.string(), std::move(extension));
        } else {
            load = reinterpret_cast<LoadKernel>(
                found->second->require_symbol("trtmc_load_byok_kernel"));
        }
    }
    // The extension owns registration locking. Never hold the library cache
    // mutex while invoking extension code, which may itself load libraries.
    if (const char* error = load(library.c_str(), function.c_str(), kernel_name.c_str()))
        throw std::runtime_error(error);
}

std::unique_ptr<ITask> load_task(const std::string& bundle_path, const std::string& runtime_root,
                                 std::uint64_t kv_cache_size_bytes,
                                 const std::string& runtime_cache_path, bool cuda_graphs) {
    const BundleReader reader(bundle_path);
    return load_task(reader, runtime_root, kv_cache_size_bytes, runtime_cache_path, cuda_graphs);
}

std::unique_ptr<ITask> load_task(const BundleReader& reader, const std::string& runtime_root,
                                 std::uint64_t kv_cache_size_bytes,
                                 const std::string& runtime_cache_path, bool cuda_graphs) {
    const BundleInfo& info = reader.info();
    require_safe_id("family", info.family);
    require_safe_id("task", info.task);
    require_safe_id("backend", info.backend);
    if ((!runtime_cache_path.empty() || cuda_graphs) && info.backend != "trt_rtx") {
        throw std::invalid_argument(
            "runtime cache and whole-graph capture require a TensorRT-RTX bundle");
    }

    const fs::path root = resolve_runtime_root(runtime_root);
    IBackend& backend = cached_backend(root, info.backend, info.family);
    FamilyLibrary& family = cached_family(root, info.backend, info.family);
    IBackend& configured_backend =
        cached_configured_backend(backend, runtime_cache_path, cuda_graphs);
    FamilyContext context{reader, configured_backend, kv_cache_size_bytes};
    std::unique_ptr<ITask> task(family.create(context));
    if (task == nullptr)
        throw std::runtime_error("trtmc_create_family returned nullptr");
    require_matching_task(info, *task);
    return task;
}

} // namespace trtmc
