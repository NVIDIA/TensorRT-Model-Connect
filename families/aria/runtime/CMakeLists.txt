# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Match Pillow's scalar rounding order across x86 and aarch64.
set_source_files_properties(image_preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

add_library(trtmc_model_aria SHARED
  image_preprocess.cpp
  plugin.cpp
  prompt.cpp
  sampler.cpp
  state.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_aria PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_aria SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_aria PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_aria PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
set_target_properties(trtmc_model_aria PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_aria LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${PROJECT_SOURCE_DIR}/families/aria/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/aria)

if(TRTMC_BUILD_TESTS)
  set(_aria_tests "${PROJECT_SOURCE_DIR}/families/aria/tests")

  add_executable(test_aria_runtime
    ${_aria_tests}/cpp/test_aria_runtime.cpp
    image_preprocess.cpp
    prompt.cpp
    sampler.cpp
    tokenizer.cpp
  )
  target_include_directories(test_aria_runtime PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_aria_runtime PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_aria_runtime PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME aria_runtime COMMAND test_aria_runtime)
  set_tests_properties(aria_runtime PROPERTIES LABELS "cpu")

  add_executable(aria_preprocess_probe
    ${_aria_tests}/cpp/preprocess_probe.cpp
    image_preprocess.cpp
    prompt.cpp
    sampler.cpp
    tokenizer.cpp
  )
  target_include_directories(aria_preprocess_probe PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(aria_preprocess_probe PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(aria_preprocess_probe PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(aria_preprocess_probe PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_executable(test_aria_sdk_c ${_aria_tests}/sdk_consumer.c)
  target_include_directories(test_aria_sdk_c PRIVATE ${PROJECT_SOURCE_DIR}/core/api/include)
  target_link_libraries(test_aria_sdk_c PRIVATE trtmc_c)
  target_compile_options(test_aria_sdk_c PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_aria_sdk_c PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_executable(test_aria_sdk_cpp ${_aria_tests}/sdk_consumer.cpp)
  target_include_directories(test_aria_sdk_cpp PRIVATE ${PROJECT_SOURCE_DIR}/core/api/include)
  target_link_libraries(test_aria_sdk_cpp PRIVATE trtmc_c)
  target_compile_options(test_aria_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_aria_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_dependencies(trtmc_model_aria aria_preprocess_probe test_aria_sdk_c test_aria_sdk_cpp)
  add_dependencies(test_aria_runtime aria_preprocess_probe test_aria_sdk_c test_aria_sdk_cpp)
endif()
