# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_plbart SHARED plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_plbart PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_plbart SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_plbart PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_plbart PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_plbart PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_plbart LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  set(plbart_tests "${CMAKE_CURRENT_SOURCE_DIR}/../tests")

  add_executable(test_plbart_runtime "${plbart_tests}/cpp/test_plbart_runtime.cpp" tokenizer.cpp)
  target_include_directories(test_plbart_runtime PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_plbart_runtime PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_plbart_runtime PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME plbart_runtime COMMAND test_plbart_runtime)
  set_tests_properties(plbart_runtime PROPERTIES LABELS cpu)

  add_executable(test_plbart_tokenizer "${plbart_tests}/cpp/tokenizer_consumer.cpp" tokenizer.cpp)
  target_include_directories(test_plbart_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_plbart_tokenizer PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_plbart_tokenizer PRIVATE -Wall -Wextra -Wpedantic)

  add_executable(test_plbart_sdk_c "${plbart_tests}/sdk_consumer.c")
  target_link_libraries(test_plbart_sdk_c PRIVATE trtmc_c)

  add_executable(test_plbart_sdk_cpp "${plbart_tests}/sdk_consumer.cpp")
  target_link_libraries(test_plbart_sdk_cpp PRIVATE trtmc_c nlohmann_json::nlohmann_json)

  set_target_properties(test_plbart_tokenizer test_plbart_sdk_c test_plbart_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_dependencies(test_plbart_runtime test_plbart_tokenizer test_plbart_sdk_c test_plbart_sdk_cpp)
endif()
