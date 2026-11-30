# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_executable(test_cosmos2_video_noise cpp/test_noise.cpp)
target_include_directories(test_cosmos2_video_noise PRIVATE ${PROJECT_SOURCE_DIR})
set_target_properties(test_cosmos2_video_noise PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_test(NAME test_cosmos2_video_noise COMMAND test_cosmos2_video_noise)
add_executable(test_cosmos2_video_tokenizer cpp/test_tokenizer.cpp)
target_include_directories(test_cosmos2_video_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_cosmos2_video_tokenizer PRIVATE nlohmann_json::nlohmann_json)
set_target_properties(test_cosmos2_video_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
add_test(NAME test_cosmos2_video_tokenizer COMMAND test_cosmos2_video_tokenizer)
