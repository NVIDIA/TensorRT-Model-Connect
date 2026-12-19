# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(test_marigold_sampling cpp/test_marigold_sampling.cpp)
target_include_directories(test_marigold_sampling PRIVATE ${PROJECT_SOURCE_DIR})
target_compile_options(test_marigold_sampling PRIVATE -Wall -Wextra -Wpedantic)
add_test(NAME test_marigold_sampling COMMAND test_marigold_sampling)

target_include_directories(test_marigold_sdk_cpp SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)
