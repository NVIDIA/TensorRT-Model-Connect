# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_blenderbot_small SHARED plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_blenderbot_small PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_blenderbot_small SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_blenderbot_small PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_blenderbot_small PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_blenderbot_small PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_blenderbot_small LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  set(blenderbot_small_tests "${CMAKE_CURRENT_SOURCE_DIR}/../tests")

  add_executable(test_blenderbot_small_decode "${blenderbot_small_tests}/cpp/test_decode.cpp")
  target_include_directories(test_blenderbot_small_decode PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  add_test(NAME blenderbot_small_decode COMMAND test_blenderbot_small_decode)
  set_tests_properties(blenderbot_small_decode PROPERTIES LABELS cpu)

  add_executable(test_blenderbot_small_tokenizer "${blenderbot_small_tests}/cpp/tokenizer_consumer.cpp" tokenizer.cpp)
  target_include_directories(test_blenderbot_small_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_blenderbot_small_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc)

  add_executable(test_blenderbot_small_sdk_c "${blenderbot_small_tests}/sdk_consumer.c")
  target_link_libraries(test_blenderbot_small_sdk_c PRIVATE trtmc_c)
  add_executable(test_blenderbot_small_sdk_cpp "${blenderbot_small_tests}/sdk_consumer.cpp")
  target_link_libraries(test_blenderbot_small_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)

  set_target_properties(
    test_blenderbot_small_tokenizer test_blenderbot_small_sdk_c test_blenderbot_small_sdk_cpp
    PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_dependencies(test_blenderbot_small_decode
    test_blenderbot_small_tokenizer test_blenderbot_small_sdk_c test_blenderbot_small_sdk_cpp
  )
endif()
