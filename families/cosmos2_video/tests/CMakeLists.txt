# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(test_cosmos2_video_noise cpp/test_noise.cpp)
target_include_directories(test_cosmos2_video_noise PRIVATE ${PROJECT_SOURCE_DIR})
set_target_properties(test_cosmos2_video_noise PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_test(NAME test_cosmos2_video_noise COMMAND test_cosmos2_video_noise)
add_executable(test_cosmos2_video_sdk_cpp sdk_consumer.cpp)
target_link_libraries(test_cosmos2_video_sdk_cpp PRIVATE trtmc_c)
set_target_properties(test_cosmos2_video_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
