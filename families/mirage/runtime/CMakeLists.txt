# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_mirage SHARED
  image_preprocess.cpp
  pipeline.cpp
  plugin.cpp
  proposals.cpp
  tokenizer.cpp
)

target_include_directories(trtmc_model_mirage
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_mirage SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_mirage PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_mirage PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_mirage PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_mirage
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_mirage_runtime_contract
    ${PROJECT_SOURCE_DIR}/families/mirage/tests/cpp/test_runtime_contract.cpp
  )
  target_include_directories(test_mirage_runtime_contract PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_mirage_runtime_contract SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_mirage_runtime_contract PRIVATE
    trtmc_model_mirage
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_mirage_runtime_contract PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  add_test(NAME mirage_runtime_contract COMMAND test_mirage_runtime_contract)
  set_tests_properties(mirage_runtime_contract PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_mirage_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/mirage/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_mirage_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_mirage_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_mirage_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_mirage_runtime_contract
    test_mirage_sdk_c
    test_mirage_sdk_cpp
  )
endif()
