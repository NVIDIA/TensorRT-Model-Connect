# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_instructblip SHARED pipeline.cpp plugin.cpp image_preprocess.cpp
  wordpiece_tokenizer.cpp unigram_tokenizer.cpp)
target_include_directories(trtmc_model_instructblip PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_instructblip SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_instructblip PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_instructblip PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_instructblip PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_instructblip LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(instructblip_e2e ${PROJECT_SOURCE_DIR}/families/instructblip/tests/cpp/e2e_consumer.cpp
    image_preprocess.cpp wordpiece_tokenizer.cpp unigram_tokenizer.cpp)
  target_include_directories(instructblip_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(instructblip_e2e PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(instructblip_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_instructblip_sdk_public ../tests/cpp/sdk_consumer.c ../tests/cpp/sdk_consumer.cpp)
  target_link_libraries(test_instructblip_sdk_public PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  set_target_properties(test_instructblip_sdk_public PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_dependencies(instructblip_e2e test_instructblip_sdk_public)
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_instructblip_task_binding ../tests/cpp/test_task_binding.cpp)
  target_include_directories(test_instructblip_task_binding PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_instructblip_task_binding SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_instructblip_task_binding PRIVATE trtmc_model_instructblip trtmc_core)
  add_dependencies(test_instructblip_task_binding instructblip_e2e)
  add_test(NAME instructblip_task_binding COMMAND test_instructblip_task_binding)
  set_tests_properties(instructblip_task_binding PROPERTIES LABELS cpu)
endif()
