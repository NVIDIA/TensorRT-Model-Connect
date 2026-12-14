# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_reformer SHARED
  byte_codec.cpp
  engine_contract.cpp
  kv_cache.cpp
  model.cpp
  plugin.cpp
  sampler.cpp
  text_config.cpp
)
target_include_directories(trtmc_model_reformer PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_reformer SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_reformer PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_reformer PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_reformer PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_reformer LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_reformer_runtime
    ${PROJECT_SOURCE_DIR}/families/reformer/tests/cpp/test_reformer_runtime.cpp
    byte_codec.cpp
    engine_contract.cpp
    sampler.cpp
    text_config.cpp
  )
  target_include_directories(test_reformer_runtime PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_reformer_runtime SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_reformer_runtime PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_reformer_runtime PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_reformer_runtime PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_reformer_runtime COMMAND test_reformer_runtime)
  set_tests_properties(test_reformer_runtime PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_reformer_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/reformer/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_reformer_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_reformer_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_reformer_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
  add_dependencies(test_reformer_runtime test_reformer_sdk_c test_reformer_sdk_cpp)
endif()
