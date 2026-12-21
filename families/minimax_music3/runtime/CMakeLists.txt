# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_minimax_music3 SHARED
  bpe_tokenizer.cpp
  pipeline.cpp
  plugin.cpp
  prompt_format.cpp
)

target_include_directories(trtmc_model_minimax_music3 PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_minimax_music3 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_minimax_music3 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_minimax_music3 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_minimax_music3 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_minimax_music3
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_minimax_music3_engine_geometry ../tests/cpp/test_engine_geometry.cpp)
  target_include_directories(test_minimax_music3_engine_geometry PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_minimax_music3_engine_geometry SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_minimax_music3_engine_geometry PRIVATE trtmc_model_minimax_music3 trtmc_core)
  set_target_properties(test_minimax_music3_engine_geometry PROPERTIES ENABLE_EXPORTS ON)
  add_test(NAME test_minimax_music3_engine_geometry COMMAND test_minimax_music3_engine_geometry)
  set_tests_properties(test_minimax_music3_engine_geometry PROPERTIES LABELS cpu)
  add_executable(test_minimax_music3_sdk_c ../tests/sdk_consumer.c)
  add_executable(test_minimax_music3_sdk_cpp ../tests/sdk_consumer.cpp)
  set_target_properties(test_minimax_music3_sdk_c PROPERTIES C_STANDARD 11 C_STANDARD_REQUIRED ON C_EXTENSIONS OFF)
  set_target_properties(test_minimax_music3_sdk_cpp PROPERTIES CXX_STANDARD 17 CXX_STANDARD_REQUIRED ON CXX_EXTENSIONS OFF)
  foreach(consumer IN ITEMS test_minimax_music3_sdk_c test_minimax_music3_sdk_cpp)
    target_link_libraries(${consumer} PRIVATE trtmc_c)
    target_compile_options(${consumer} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(${consumer} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()

  add_executable(test_minimax_music3_prompt_format
    ${PROJECT_SOURCE_DIR}/families/minimax_music3/tests/cpp/test_minimax_music3_prompt_format.cpp
  )
  target_include_directories(test_minimax_music3_prompt_format PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_minimax_music3_prompt_format PRIVATE
    trtmc_model_minimax_music3
  )
  target_compile_options(test_minimax_music3_prompt_format PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME minimax_music3_prompt_format COMMAND test_minimax_music3_prompt_format)
endif()
