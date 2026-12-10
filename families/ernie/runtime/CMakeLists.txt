# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_ernie SHARED
  tokenizer.cpp
  pipeline.cpp
  plugin.cpp
)
target_include_directories(trtmc_model_ernie PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_ernie SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_ernie PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_ernie PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_ernie PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_ernie LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_ernie_tokenizer
    ${PROJECT_SOURCE_DIR}/families/ernie/tests/cpp/test_tokenizer.cpp
    tokenizer.cpp
  )
  target_include_directories(test_ernie_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_ernie_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(test_ernie_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_ernie_tokenizer PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME test_ernie_tokenizer COMMAND test_ernie_tokenizer)
  set_tests_properties(test_ernie_tokenizer PROPERTIES LABELS "cpu")

  add_executable(test_ernie_pipeline
    ${PROJECT_SOURCE_DIR}/families/ernie/tests/cpp/test_pipeline.cpp
    tokenizer.cpp
    pipeline.cpp
  )
  target_include_directories(test_ernie_pipeline PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_ernie_pipeline SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_ernie_pipeline PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
    ICU::uc
  )
  target_compile_options(test_ernie_pipeline PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_ernie_pipeline PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME test_ernie_pipeline COMMAND test_ernie_pipeline)
  set_tests_properties(test_ernie_pipeline PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_ernie_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/ernie/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_ernie_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_ernie_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_ernie_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(trtmc_model_ernie test_ernie_sdk_c test_ernie_sdk_cpp)
endif()
