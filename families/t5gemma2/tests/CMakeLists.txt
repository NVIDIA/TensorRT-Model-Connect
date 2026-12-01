# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(test_t5gemma2_tokenizer cpp/test_tokenizer.cpp ../runtime/bpe_tokenizer.cpp)
target_include_directories(test_t5gemma2_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
target_include_directories(test_t5gemma2_tokenizer PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(test_t5gemma2_tokenizer SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(test_t5gemma2_tokenizer PRIVATE trtmc_core nlohmann_json::nlohmann_json Threads::Threads)
add_test(NAME test_t5gemma2_tokenizer COMMAND test_t5gemma2_tokenizer)
