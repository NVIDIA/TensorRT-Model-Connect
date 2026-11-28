/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once

// Tiny dlopen/LoadLibrary portability layer used by the runtime loaders. Header-only so that
// each DSO/executable carries its own copy and no extra symbol needs exporting.

#include <filesystem>
#include <string>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#include <unistd.h>
#endif

namespace trtmc::dynlib {

// "trtmc_model_x" -> "libtrtmc_model_x.so" (POSIX) / "trtmc_model_x.dll" (Windows).
inline std::string file_name(const std::string& stem) {
#ifdef _WIN32
    return stem + ".dll";
#else
    return "lib" + stem + ".so";
#endif
}

// Opens `path`; returns nullptr and fills `error` on failure. On Windows the library's own
// directory is searched first for its dependencies (then the usual order, including PATH).
inline void* open(const std::string& path, std::string& error) {
#ifdef _WIN32
    void* handle = reinterpret_cast<void*>(LoadLibraryExA(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH));
    if (handle == nullptr)
        error = "Win32 error " + std::to_string(GetLastError());
    return handle;
#else
    dlerror();
    void* handle = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (handle == nullptr) {
        const char* reason = dlerror();
        error = reason != nullptr ? reason : "unknown dlopen error";
    }
    return handle;
#endif
}

inline void* symbol(void* handle, const char* name) {
#ifdef _WIN32
    return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(handle), name));
#else
    return dlsym(handle, name);
#endif
}

inline void close(void* handle) {
#ifdef _WIN32
    FreeLibrary(static_cast<HMODULE>(handle));
#else
    dlclose(handle);
#endif
}

// Path of the loaded module containing `address` (empty if unknown).
inline std::string module_path_of(const void* address) {
#ifdef _WIN32
    HMODULE module = nullptr;
    if (!GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                            static_cast<LPCSTR>(address), &module))
        return {};
    std::string buffer(32768, '\0');
    const DWORD length = GetModuleFileNameA(module, buffer.data(), static_cast<DWORD>(buffer.size()));
    buffer.resize(length);
    return buffer;
#else
    Dl_info info{};
    if (dladdr(address, &info) == 0 || info.dli_fname == nullptr)
        return {};
    return info.dli_fname;
#endif
}

// Path of the running executable.
inline std::filesystem::path executable_path() {
#ifdef _WIN32
    std::string buffer(32768, '\0');
    const DWORD length = GetModuleFileNameA(nullptr, buffer.data(), static_cast<DWORD>(buffer.size()));
    buffer.resize(length);
    return buffer;
#else
    return std::filesystem::read_symlink("/proc/self/exe");
#endif
}

} // namespace trtmc::dynlib
