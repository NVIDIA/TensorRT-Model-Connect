# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_mra SHARED bpe_tokenizer.cpp plugin.cpp)
target_include_directories(trtmc_model_mra PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_mra SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_mra PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ICU::i18n
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_mra PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_mra PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_mra LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_mra_tokenizer_schema ../tests/tokenizer_schema.cpp bpe_tokenizer.cpp)
  target_include_directories(test_mra_tokenizer_schema PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_mra_tokenizer_schema PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  target_compile_options(test_mra_tokenizer_schema PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_mra_tokenizer_schema PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_dependencies(trtmc_model_mra test_mra_tokenizer_schema)
  foreach(language IN ITEMS c cpp)
    add_executable(test_mra_sdk_${language} ../tests/sdk_consumer.${language})
    # A test-enabled build of this family supplies the SDK consumers for offline E2E.
    add_dependencies(trtmc_model_mra test_mra_sdk_${language})
    target_link_libraries(test_mra_sdk_${language} PRIVATE trtmc_c)
    target_compile_options(test_mra_sdk_${language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_mra_sdk_${language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_mra_sdk_cpp test_mra_tokenizer_schema)
endif()
