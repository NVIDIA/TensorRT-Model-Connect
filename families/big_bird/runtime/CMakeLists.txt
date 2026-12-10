# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_big_bird SHARED attention.cpp plugin.cpp)
target_include_directories(trtmc_model_big_bird PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_big_bird SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_big_bird PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_big_bird PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_big_bird PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_big_bird LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_big_bird_attention
    ../tests/cpp/test_attention.cpp attention.cpp)
  target_include_directories(test_big_bird_attention PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_compile_options(test_big_bird_attention PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME big_bird_attention COMMAND test_big_bird_attention)
  set_tests_properties(big_bird_attention PROPERTIES LABELS cpu)

  add_executable(test_big_bird_config ../tests/cpp/test_config.cpp)
  target_include_directories(test_big_bird_config PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_big_bird_config PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_big_bird_config PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME big_bird_config COMMAND test_big_bird_config)
  set_tests_properties(big_bird_config PROPERTIES LABELS cpu)

  add_executable(test_big_bird_runtime ../tests/cpp/run_model.cpp)
  target_link_libraries(test_big_bird_runtime PRIVATE trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_big_bird_runtime PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_big_bird_runtime PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
