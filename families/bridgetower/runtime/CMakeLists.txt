# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_bridgetower SHARED
  image_preprocess.cpp
  tokenizer.cpp
  pipeline.cpp
  plugin.cpp
)
target_include_directories(trtmc_model_bridgetower PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_bridgetower SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_bridgetower PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ICU::i18n
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_bridgetower PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_bridgetower PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_bridgetower LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${PROJECT_SOURCE_DIR}/families/bridgetower/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/bridgetower
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_bridgetower_runtime
    ${PROJECT_SOURCE_DIR}/families/bridgetower/tests/cpp/test_runtime.cpp
    image_preprocess.cpp
    tokenizer.cpp
  )
  target_include_directories(test_bridgetower_runtime PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_bridgetower_runtime PRIVATE
    nlohmann_json::nlohmann_json
    ICU::uc
    ICU::i18n
  )
  target_compile_options(test_bridgetower_runtime PRIVATE
    -Wall -Wextra -Wpedantic -Werror
    "$<$<STREQUAL:${CMAKE_SYSTEM_PROCESSOR},x86_64>:-mfma;-ffp-contract=fast>"
  )
  set_target_properties(test_bridgetower_runtime PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME test_bridgetower_runtime COMMAND test_bridgetower_runtime
    ${PROJECT_SOURCE_DIR}/families/bridgetower/tests/data/pillow_bicubic_golden.json
  )
  set_tests_properties(test_bridgetower_runtime PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_bridgetower_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/bridgetower/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_bridgetower_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_bridgetower_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_bridgetower_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_bridgetower_runtime test_bridgetower_sdk_c test_bridgetower_sdk_cpp)

  add_executable(bridgetower_tokenizer_check
    ${PROJECT_SOURCE_DIR}/families/bridgetower/tests/cpp/tokenizer_check.cpp
    tokenizer.cpp
  )
  target_include_directories(bridgetower_tokenizer_check PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(bridgetower_tokenizer_check PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
    ICU::uc
    ICU::i18n
  )
  target_compile_options(bridgetower_tokenizer_check PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(bridgetower_tokenizer_check PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
