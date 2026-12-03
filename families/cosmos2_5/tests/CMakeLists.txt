# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

foreach(case IN ITEMS blocklist edge_video face_guard pipeline prompt_guard sampling unipc)
  add_executable(test_cosmos2_5_${case} test_${case}.cpp)
  target_include_directories(test_cosmos2_5_${case} PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../runtime
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_cosmos2_5_${case} SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_cosmos2_5_${case} PRIVATE trtmc_model_cosmos2_5)
  target_compile_options(test_cosmos2_5_${case} PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=fast)
  add_test(NAME cosmos2_5_${case} COMMAND test_cosmos2_5_${case})
endforeach()

target_include_directories(test_cosmos2_5_sdk_cpp SYSTEM PRIVATE
  ${PROJECT_SOURCE_DIR}/third_party/stb
)
target_link_libraries(test_cosmos2_5_sdk_cpp PRIVATE trtmc_c)
set_target_properties(test_cosmos2_5_sdk_cpp PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
add_dependencies(test_cosmos2_5_pipeline test_cosmos2_5_sdk_cpp)
