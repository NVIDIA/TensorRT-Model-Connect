# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_pegasus_x SHARED plugin.cpp unigram_tokenizer.cpp)
target_include_directories(trtmc_model_pegasus_x PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_pegasus_x SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_pegasus_x PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_pegasus_x PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pegasus_x PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_pegasus_x LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(pegasus_x_device_pipeline ../tests/cpp/test_device_pipeline.cpp unigram_tokenizer.cpp)
  target_include_directories(pegasus_x_device_pipeline PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(pegasus_x_device_pipeline SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(pegasus_x_device_pipeline PRIVATE
    trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
  target_compile_options(pegasus_x_device_pipeline PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(pegasus_x_device_pipeline PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(pegasus_x_tokenizer ../tests/cpp/tokenizer_consumer.cpp unigram_tokenizer.cpp)
  target_include_directories(pegasus_x_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(pegasus_x_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  target_compile_options(pegasus_x_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(pegasus_x_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
