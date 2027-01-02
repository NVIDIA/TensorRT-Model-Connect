# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_elf_flow SHARED
  unigram_tokenizer.cpp
  pipeline.cpp
  task_sdk.cpp
  plugin.cpp
  plugin_helpers.cpp
  sampling_kernels.cu
)

set_source_files_properties(
  sampling_kernels.cu
  PROPERTIES LANGUAGE CUDA
)

target_include_directories(trtmc_model_elf_flow
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_elf_flow SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_elf_flow PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_elf_flow PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_elf_flow PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_elf_flow
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_elf_flow_numeric ../tests/cpp/numeric_consumer.cpp)
  target_link_libraries(test_elf_flow_numeric PRIVATE trtmc_runtime trtmc_c)
  target_compile_options(test_elf_flow_numeric PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_elf_flow_numeric PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(test_elf_flow_sdk
    ../tests/cpp/sdk_consumer.c
    ../tests/cpp/sdk_consumer.cpp
  )
  target_link_libraries(test_elf_flow_sdk PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_elf_flow_sdk PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_elf_flow_sdk PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(test_elf_flow_runtime_config
    ${PROJECT_SOURCE_DIR}/families/elf_flow/tests/cpp/test_elf_flow_runtime_config.cpp
  )
  target_include_directories(test_elf_flow_runtime_config PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_elf_flow_runtime_config PRIVATE trtmc_model_elf_flow)
  target_compile_options(test_elf_flow_runtime_config PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME elf_flow_runtime_config COMMAND test_elf_flow_runtime_config)

  add_executable(test_elf_flow_pipeline
    ${PROJECT_SOURCE_DIR}/families/elf_flow/tests/cpp/test_elf_flow_pipeline.cpp
  )
  target_include_directories(test_elf_flow_pipeline PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_elf_flow_pipeline SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_elf_flow_pipeline PRIVATE trtmc_model_elf_flow)
  target_compile_options(test_elf_flow_pipeline PRIVATE -Wall -Wextra -Wpedantic)
  add_dependencies(test_elf_flow_pipeline test_elf_flow_sdk test_elf_flow_numeric)
  add_test(NAME test_elf_flow_pipeline COMMAND test_elf_flow_pipeline)
  set_tests_properties(elf_flow_runtime_config test_elf_flow_pipeline PROPERTIES LABELS "cpu")
endif()
