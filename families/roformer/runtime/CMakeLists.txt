# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_roformer SHARED
  pipeline.cpp
  plugin.cpp
  tokenizer.cpp
)

target_include_directories(trtmc_model_roformer
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_roformer SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_roformer PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
)
target_compile_options(trtmc_model_roformer PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_roformer PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_roformer
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${PROJECT_SOURCE_DIR}/families/roformer/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/roformer
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_roformer_tokenizer
    ${PROJECT_SOURCE_DIR}/families/roformer/tests/cpp/test_tokenizer.cpp
  )
  target_include_directories(test_roformer_tokenizer PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_roformer_tokenizer PRIVATE
    trtmc_model_roformer
    nlohmann_json::nlohmann_json
  )
  target_compile_options(test_roformer_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME roformer_tokenizer COMMAND test_roformer_tokenizer)
  set_tests_properties(roformer_tokenizer PROPERTIES LABELS "cpu")

  add_executable(test_roformer_runtime
    ${PROJECT_SOURCE_DIR}/families/roformer/tests/cpp/test_runtime.cpp
  )
  target_include_directories(test_roformer_runtime PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_roformer_runtime SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_roformer_runtime PRIVATE
    trtmc_model_roformer
    trtmc_core
    nlohmann_json::nlohmann_json
  )
  target_compile_options(test_roformer_runtime PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME roformer_runtime COMMAND test_roformer_runtime)
  set_tests_properties(roformer_runtime PROPERTIES LABELS "cpu")

  add_executable(test_roformer_sdk_c
    ${PROJECT_SOURCE_DIR}/families/roformer/tests/sdk_consumer.c
  )
  target_link_libraries(test_roformer_sdk_c PRIVATE trtmc_c m)
  target_compile_options(test_roformer_sdk_c PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_roformer_sdk_c PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "\$ORIGIN"
  )

  add_executable(test_roformer_sdk_cpp
    ${PROJECT_SOURCE_DIR}/families/roformer/tests/sdk_consumer.cpp
  )
  target_link_libraries(test_roformer_sdk_cpp PRIVATE trtmc_c)
  target_compile_options(test_roformer_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_roformer_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "\$ORIGIN"
  )
endif()
