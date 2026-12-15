# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_vibevoice_acoustic_tokenizer SHARED pipeline.cpp plugin.cpp)
target_include_directories(trtmc_model_vibevoice_acoustic_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
target_include_directories(trtmc_model_vibevoice_acoustic_tokenizer SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_vibevoice_acoustic_tokenizer PRIVATE trtmc_core)
target_compile_options(trtmc_model_vibevoice_acoustic_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_vibevoice_acoustic_tokenizer PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_vibevoice_acoustic_tokenizer LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_vibevoice_acoustic_tokenizer_runtime ../tests/cpp/test_runtime.cpp)
  target_include_directories(test_vibevoice_acoustic_tokenizer_runtime PRIVATE ${PROJECT_SOURCE_DIR})
  target_include_directories(test_vibevoice_acoustic_tokenizer_runtime SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_vibevoice_acoustic_tokenizer_runtime PRIVATE
    trtmc_core trtmc_model_vibevoice_acoustic_tokenizer
  )
  target_compile_options(test_vibevoice_acoustic_tokenizer_runtime PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME vibevoice_acoustic_tokenizer_runtime COMMAND test_vibevoice_acoustic_tokenizer_runtime)

  add_executable(test_vibevoice_acoustic_tokenizer_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_vibevoice_acoustic_tokenizer_sdk_cpp PRIVATE trtmc_c)
  set_target_properties(test_vibevoice_acoustic_tokenizer_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
