# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(deepseek_vl_inputs inputs.cpp)
target_include_directories(deepseek_vl_inputs PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/api/include ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(deepseek_vl_inputs PRIVATE trtmc_model_deepseek_vl nlohmann_json::nlohmann_json)
set_target_properties(deepseek_vl_inputs PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

add_executable(test_deepseek_vl_image test_image.cpp)
target_include_directories(test_deepseek_vl_image PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/api/include ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(test_deepseek_vl_image PRIVATE trtmc_model_deepseek_vl)
add_test(NAME deepseek_vl_image COMMAND test_deepseek_vl_image)
set_tests_properties(deepseek_vl_image PROPERTIES LABELS cpu)
add_dependencies(test_deepseek_vl_image deepseek_vl_inputs)

add_library(deepseek_vl_test_image_io STATIC image_io.cpp)
target_include_directories(deepseek_vl_test_image_io PRIVATE ${PROJECT_SOURCE_DIR})
target_include_directories(deepseek_vl_test_image_io SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)

add_executable(test_deepseek_vl_runtime_config test_runtime_config.cpp)
target_include_directories(test_deepseek_vl_runtime_config PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(test_deepseek_vl_runtime_config PRIVATE trtmc_model_deepseek_vl)
add_test(NAME deepseek_vl_runtime_config COMMAND test_deepseek_vl_runtime_config)
set_tests_properties(deepseek_vl_runtime_config PROPERTIES LABELS cpu)
