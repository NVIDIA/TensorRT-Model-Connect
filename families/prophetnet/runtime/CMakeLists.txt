# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)
add_library(trtmc_model_prophetnet SHARED plugin.cpp search.cpp tokenizer.cpp)
target_include_directories(trtmc_model_prophetnet PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_prophetnet SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_prophetnet PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc)
target_compile_options(trtmc_model_prophetnet PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_prophetnet PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_prophetnet LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_prophetnet_search ../tests/test_search.cpp search.cpp)
  target_include_directories(test_prophetnet_search PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_compile_options(test_prophetnet_search PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME prophetnet_search COMMAND test_prophetnet_search)
  set_tests_properties(prophetnet_search PROPERTIES LABELS cpu)
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_prophetnet_tokenizer ../tests/cpp/tokenizer_consumer.cpp tokenizer.cpp)
  target_include_directories(test_prophetnet_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_prophetnet_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(test_prophetnet_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  add_dependencies(test_prophetnet_search test_prophetnet_tokenizer)

  add_executable(test_prophetnet_sdk_c ../tests/sdk_consumer.c)
  target_link_libraries(test_prophetnet_sdk_c PRIVATE trtmc_c)

  add_executable(test_prophetnet_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_prophetnet_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)

  set_target_properties(test_prophetnet_tokenizer test_prophetnet_sdk_c test_prophetnet_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
