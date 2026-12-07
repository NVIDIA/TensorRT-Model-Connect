# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_ibert SHARED
  config.cpp
  tokenizer.cpp
  pipeline.cpp
  plugin.cpp
)

target_include_directories(trtmc_model_ibert
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_ibert SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_ibert PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ICU::i18n
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_ibert PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_ibert PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_ibert
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${PROJECT_SOURCE_DIR}/families/ibert/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/ibert
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_ibert_runtime
    ${PROJECT_SOURCE_DIR}/families/ibert/tests/cpp/test_ibert_runtime.cpp
    config.cpp
    tokenizer.cpp
    pipeline.cpp
  )
  target_include_directories(test_ibert_runtime PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_ibert_runtime SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_ibert_runtime PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
    ICU::uc
    ICU::i18n
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_ibert_runtime PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  add_test(NAME ibert_runtime COMMAND test_ibert_runtime)
  set_tests_properties(ibert_runtime PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_ibert_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/ibert/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_ibert_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_ibert_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_ibert_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_ibert_runtime
    test_ibert_sdk_c test_ibert_sdk_cpp
  )
endif()
