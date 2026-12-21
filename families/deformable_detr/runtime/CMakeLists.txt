# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_deformable_detr SHARED
  box_decode.cpp
  image_preprocess_seam.cpp
  pipeline.cpp
  plugin.cpp
)

target_include_directories(trtmc_model_deformable_detr
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_deformable_detr SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_deformable_detr PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_deformable_detr PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_deformable_detr PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_deformable_detr_sdk_c ../tests/sdk_consumer.c ../tests/cpp/sdk_recovery.cpp)
  target_link_libraries(test_deformable_detr_sdk_c PRIVATE trtmc_c)
  set_target_properties(test_deformable_detr_sdk_c PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(test_deformable_detr_task_binding ../tests/cpp/test_task_binding.cpp)
  target_include_directories(test_deformable_detr_task_binding PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_deformable_detr_task_binding PRIVATE trtmc_model_deformable_detr trtmc_core)
  add_test(NAME deformable_detr_task_binding COMMAND test_deformable_detr_task_binding)
  set_tests_properties(deformable_detr_task_binding PROPERTIES LABELS cpu)

  add_executable(test_deformable_detr_preprocess_and_decode
    ${CMAKE_CURRENT_SOURCE_DIR}/../tests/cpp/test_preprocess_and_decode.cpp
    box_decode.cpp
    image_preprocess_seam.cpp
  )
  target_include_directories(test_deformable_detr_preprocess_and_decode PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  add_test(NAME deformable_detr_preprocess_and_decode
    COMMAND test_deformable_detr_preprocess_and_decode)
endif()
