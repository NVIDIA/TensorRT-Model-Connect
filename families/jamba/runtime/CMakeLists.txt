# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_jamba SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_jamba PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_jamba SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_jamba PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_jamba PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_jamba PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_jamba LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_jamba_sdk_cpp
    ${PROJECT_SOURCE_DIR}/families/jamba/tests/sdk_consumer.cpp
    ${PROJECT_SOURCE_DIR}/families/jamba/tests/cpp/continuation_c.c bpe_tokenizer.cpp)
  target_include_directories(test_jamba_sdk_cpp PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_jamba_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json ICU::uc)
  set_target_properties(test_jamba_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_dependencies(trtmc_model_jamba test_jamba_sdk_cpp)
  add_executable(test_jamba_task_binding ../tests/cpp/test_task_binding.cpp)
  target_include_directories(test_jamba_task_binding PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_jamba_task_binding PRIVATE trtmc_model_jamba trtmc_core)
  add_test(NAME jamba_task_binding COMMAND test_jamba_task_binding)
  set_tests_properties(jamba_task_binding PROPERTIES LABELS cpu)

  add_library(jamba_test_backend SHARED ../tests/cpp/test_backend.cpp)
  target_link_libraries(jamba_test_backend PRIVATE trtmc_core)
  add_custom_target(test_jamba_sdk_admission DEPENDS
    trtmc_model_jamba test_jamba_sdk_cpp jamba_test_backend)
  set(_jamba_admission_driver ${PROJECT_SOURCE_DIR}/families/jamba/tests/cpp/test_jamba_sdk_admission)
  add_test(NAME jamba_sdk_admission
    COMMAND ${_jamba_admission_driver} sdk
      $<TARGET_FILE:trtmc_model_jamba> $<TARGET_FILE:jamba_test_backend> $<TARGET_FILE:test_jamba_sdk_cpp>)
  set_tests_properties(jamba_sdk_admission PROPERTIES
    LABELS cpu ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/core/builder")
  if(TRTMC_BUILD_SERVER)
    add_dependencies(test_jamba_sdk_admission trtmc-server)
    add_test(NAME jamba_worker_defaults
      COMMAND ${_jamba_admission_driver} worker
        $<TARGET_FILE:trtmc_model_jamba> $<TARGET_FILE:jamba_test_backend> $<TARGET_FILE:trtmc-server>)
    set_tests_properties(jamba_worker_defaults PROPERTIES
      LABELS cpu ENVIRONMENT "PYTHONPATH=${PROJECT_SOURCE_DIR}/core/builder")
  endif()
endif()
