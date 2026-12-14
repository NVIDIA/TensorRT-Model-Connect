# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_executable(test_llava_kv_cache cpp/test_kv_cache.cpp
  ../runtime/kv_cache.cpp ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp)
target_include_directories(test_llava_kv_cache PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(test_llava_kv_cache SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_compile_options(test_llava_kv_cache PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(test_llava_kv_cache PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
foreach(mode zero exhaustion allocation)
  # Before the executable exists, CTest omits its command from JSON discovery.
  # CI therefore builds each discovered test name before running the cases.
  add_custom_target(test_llava_kv_cache_${mode} DEPENDS test_llava_kv_cache)
  add_test(NAME test_llava_kv_cache_${mode} COMMAND test_llava_kv_cache ${mode})
endforeach()

add_executable(test_llava_sdk cpp/sdk_consumer.c cpp/sdk_consumer.cpp)
target_link_libraries(test_llava_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
set_target_properties(test_llava_sdk PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

add_executable(test_llava_task_contract cpp/test_task_contract.cpp)
add_dependencies(test_llava_task_contract test_llava_sdk)
target_include_directories(test_llava_task_contract PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(test_llava_task_contract SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(test_llava_task_contract PRIVATE trtmc_model_llava trtmc_core)
add_test(NAME llava_task_contract COMMAND test_llava_task_contract)
set_tests_properties(llava_task_contract PROPERTIES LABELS cpu)
