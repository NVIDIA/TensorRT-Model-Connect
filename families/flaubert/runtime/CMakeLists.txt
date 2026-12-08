# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_flaubert SHARED plugin.cpp)
target_include_directories(trtmc_model_flaubert PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_flaubert SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_flaubert PRIVATE trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(trtmc_model_flaubert PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_flaubert PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_flaubert LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_flaubert_runtime_config
    ../tests/cpp/test_runtime_config.cpp
  )
  target_include_directories(test_flaubert_runtime_config PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_flaubert_runtime_config PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_flaubert_runtime_config PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME flaubert_runtime_config COMMAND test_flaubert_runtime_config)

  add_executable(test_flaubert_forward_failure ../tests/cpp/test_forward_failure.cpp)
  target_include_directories(test_flaubert_forward_failure PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_flaubert_forward_failure SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_flaubert_forward_failure PRIVATE trtmc_core nlohmann_json::nlohmann_json)
  target_compile_options(test_flaubert_forward_failure PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME flaubert_forward_failure COMMAND test_flaubert_forward_failure)
endif()
