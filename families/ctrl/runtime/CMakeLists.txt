# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_ctrl SHARED
  engine_contract.cpp
  kv_cache.cpp
  model.cpp
  plugin.cpp
  runtime_config.cpp
  sampler.cpp
  text_config.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_ctrl PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_ctrl SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_ctrl PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_ctrl PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_ctrl PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_ctrl LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/ctrl)

if(TRTMC_BUILD_TESTS)
  # Host-only coverage of CTRL tokenization, sampling and bundle configuration.
  add_executable(test_ctrl_text_runtime
    ${PROJECT_SOURCE_DIR}/families/ctrl/tests/cpp/test_ctrl_text_runtime.cpp
    runtime_config.cpp
    sampler.cpp
    tokenizer.cpp
  )
  target_include_directories(test_ctrl_text_runtime PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_ctrl_text_runtime PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_ctrl_text_runtime PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_ctrl_text_runtime PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_ctrl_text_runtime COMMAND test_ctrl_text_runtime)
  set_tests_properties(test_ctrl_text_runtime PROPERTIES LABELS "cpu")

  add_executable(test_ctrl_execution ${PROJECT_SOURCE_DIR}/families/ctrl/tests/cpp/test_ctrl_execution.cpp)
  target_include_directories(test_ctrl_execution PRIVATE ${PROJECT_SOURCE_DIR})
  target_include_directories(test_ctrl_execution SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_ctrl_execution PRIVATE trtmc_model_ctrl trtmc_core)
  target_compile_options(test_ctrl_execution PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_ctrl_execution PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_ctrl_execution COMMAND test_ctrl_execution)
  set_tests_properties(test_ctrl_execution PROPERTIES LABELS "gpu")

  # Direct public C and C++ SDK callers, run by the family E2E.
  foreach(_language IN ITEMS c cpp)
    add_executable(test_ctrl_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/ctrl/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_ctrl_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_ctrl_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_ctrl_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
  add_dependencies(test_ctrl_text_runtime test_ctrl_sdk_c test_ctrl_sdk_cpp)
endif()
