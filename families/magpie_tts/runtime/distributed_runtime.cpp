/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "families/magpie_tts/runtime/distributed_runtime.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime_api.h>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace trtmc::magpie_tts {

namespace {

struct NcclUniqueId {
    char internal[128];
};

using NcclComm = void*;
using NcclResult = int;
using NcclGetUniqueIdFn = NcclResult (*)(NcclUniqueId*);
using NcclCommInitRankFn = NcclResult (*)(NcclComm*, int, NcclUniqueId, int);
using NcclCommDestroyFn = NcclResult (*)(NcclComm);
using NcclGetErrorStringFn = const char* (*)(NcclResult);

int require_env_int(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0')
        throw std::runtime_error(std::string("magpie_tts tensor parallel requires ") + name);
    char* end = nullptr;
    long value = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0')
        throw std::runtime_error(std::string("magpie_tts invalid integer in ") + name);
    return static_cast<int>(value);
}

std::string require_env_string(const char* name) {
    const char* raw = std::getenv(name);
    if (raw == nullptr || *raw == '\0')
        throw std::runtime_error(std::string("magpie_tts tensor parallel requires ") + name);
    return raw;
}

int detect_world_size() {
    return require_env_int("OMPI_COMM_WORLD_SIZE");
}

int detect_rank() {
    return require_env_int("OMPI_COMM_WORLD_RANK");
}

std::filesystem::path rendezvous_path() {
    return require_env_string("TRTMC_NCCL_RENDEZVOUS");
}

class NcclRuntime {
  public:
    NcclRuntime() {
        handle_ = dlopen("libnccl.so.2", RTLD_NOW | RTLD_LOCAL);
        if (handle_ == nullptr) {
            throw std::runtime_error(
                std::string("Failed to load NCCL for tensor parallel runtime: ") + dlerror());
        }
        get_unique_id_ = load<NcclGetUniqueIdFn>("ncclGetUniqueId");
        comm_init_rank_ = load<NcclCommInitRankFn>("ncclCommInitRank");
        comm_destroy_ = load<NcclCommDestroyFn>("ncclCommDestroy");
        get_error_string_ = load<NcclGetErrorStringFn>("ncclGetErrorString");
    }

    ~NcclRuntime() {
        if (comm_ != nullptr) {
            comm_destroy_(comm_);
            comm_ = nullptr;
        }
        if (handle_ != nullptr)
            dlclose(handle_);
    }

    void init(int tp_size, int rank, const NcclUniqueId& id) {
        check(comm_init_rank_(&comm_, tp_size, id, rank), "ncclCommInitRank");
    }

    NcclUniqueId unique_id() {
        NcclUniqueId id{};
        check(get_unique_id_(&id), "ncclGetUniqueId");
        return id;
    }

    void* communicator() const { return comm_; }

  private:
    template <typename T>
    T load(const char* symbol) {
        dlerror();
        void* raw = dlsym(handle_, symbol);
        const char* err = dlerror();
        if (err != nullptr || raw == nullptr)
            throw std::runtime_error(std::string("Failed to resolve NCCL symbol ") + symbol);
        return reinterpret_cast<T>(raw);
    }

    void check(NcclResult result, const char* op) const {
        if (result == 0)
            return;
        const char* msg = get_error_string_(result);
        throw std::runtime_error(std::string(op) + " failed: " + msg);
    }

    void* handle_{nullptr};
    NcclComm comm_{nullptr};
    NcclGetUniqueIdFn get_unique_id_{nullptr};
    NcclCommInitRankFn comm_init_rank_{nullptr};
    NcclCommDestroyFn comm_destroy_{nullptr};
    NcclGetErrorStringFn get_error_string_{nullptr};
};

struct Bootstrap {
    NcclUniqueId communicator;
    std::uint32_t sampling_seed;
};

void write_bootstrap(const std::filesystem::path& path, const Bootstrap& bootstrap) {
    if (!path.parent_path().empty())
        std::filesystem::create_directories(path.parent_path());
    auto pattern = path.string() + ".XXXXXX";
    int fd = ::mkstemp(pattern.data());
    if (fd < 0)
        throw std::runtime_error("could not create a private Magpie rendezvous file");
    auto* file = ::fdopen(fd, "wb");
    if (!file) {
        ::close(fd);
        ::unlink(pattern.c_str());
        throw std::runtime_error("could not open the Magpie rendezvous file");
    }
    const bool wrote = std::fwrite(&bootstrap, sizeof(bootstrap), 1, file) == 1;
    const bool closed = std::fclose(file) == 0;
    if (!wrote || !closed || std::rename(pattern.c_str(), path.c_str()) != 0) {
        ::unlink(pattern.c_str());
        throw std::runtime_error("could not publish the Magpie rendezvous record");
    }
}

Bootstrap read_bootstrap(const std::filesystem::path& path) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(60);
    while (!std::filesystem::exists(path)) {
        if (std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error("timed out waiting for the Magpie rendezvous file");
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    Bootstrap result{};
    std::ifstream in(path, std::ios::binary);
    if (!in.read(reinterpret_cast<char*>(&result), sizeof(result)) || in.peek() != EOF)
        throw std::runtime_error("invalid Magpie rendezvous record");
    return result;
}

void bind_cuda_device_for_local_rank() {
    const int local_rank = require_env_int("OMPI_COMM_WORLD_LOCAL_RANK");
    int count = 0;
    const auto count_status = cudaGetDeviceCount(&count);
    if (count_status != cudaSuccess) {
        throw std::runtime_error(std::string("cudaGetDeviceCount failed for tensor parallel: ") +
                                 cudaGetErrorString(count_status));
    }
    if (local_rank < 0 || local_rank >= count)
        throw std::runtime_error("Tensor-parallel local rank has no matching visible CUDA device");
    const auto status = cudaSetDevice(local_rank);
    if (status != cudaSuccess)
        throw std::runtime_error(
            std::string("cudaSetDevice failed for tensor parallel local rank: ") +
            cudaGetErrorString(status));
}

} // namespace

DistributedRuntimeGroup initialize_tensor_parallel_group(int tp_size) {
    DistributedRuntimeGroup group;
    group.tp_size = tp_size;
    if (tp_size <= 1)
        return group;
    group.world_size = detect_world_size();
    group.rank = detect_rank();
    if (group.world_size != tp_size) {
        throw std::runtime_error("Tensor-parallel runtime requires mpirun world size to equal "
                                 "tensor_parallel_size for this initial implementation");
    }
    if (group.rank < 0 || group.rank >= tp_size)
        throw std::runtime_error("Tensor-parallel rank is outside [0, tp_size)");

    bind_cuda_device_for_local_rank();
    auto runtime = std::make_shared<NcclRuntime>();
    const auto path = rendezvous_path();
    Bootstrap bootstrap{};
    if (group.rank == 0) {
        bootstrap.communicator = runtime->unique_id();
        bootstrap.sampling_seed = std::random_device{}();
        write_bootstrap(path, bootstrap);
    } else {
        bootstrap = read_bootstrap(path);
    }
    runtime->init(tp_size, group.rank, bootstrap.communicator);
    group.sampling_seed = bootstrap.sampling_seed;
    group.communicator = runtime->communicator();
    group.owner = std::move(runtime);
    return group;
}

} // namespace trtmc::magpie_tts
