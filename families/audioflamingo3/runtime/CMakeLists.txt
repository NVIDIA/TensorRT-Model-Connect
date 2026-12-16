# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# The tokenizer applies the checkpoint's NFC normalizer and Split pattern with ICU.
find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_audioflamingo3 SHARED
  audio_frontend.cpp
  bpe_tokenizer.cpp
  decoder.cpp
  model.cpp
  plugin.cpp
  prompt.cpp
)
target_include_directories(trtmc_model_audioflamingo3
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_audioflamingo3 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_audioflamingo3 PRIVATE
  trtmc_core
  ICU::uc
  ICU::i18n
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_audioflamingo3 PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_audioflamingo3 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_audioflamingo3
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

# Native CLI command declared in ../cli.json; it calls the public C++ Task SDK.
add_library(trtmc_cli_audioflamingo3 SHARED cli.cpp wav.cpp)
target_include_directories(trtmc_cli_audioflamingo3 PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_link_libraries(trtmc_cli_audioflamingo3 PRIVATE trtmc_c nlohmann_json::nlohmann_json)
target_compile_options(trtmc_cli_audioflamingo3 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_cli_audioflamingo3 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_cli_audioflamingo3 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/trtmc/families/audioflamingo3"
)

if(TRTMC_BUILD_TESTS)
  # Host-only checks of the audio front end, the prompt and the WAV reader; no GPU or bundle.
  add_executable(test_audioflamingo3_host
    ${PROJECT_SOURCE_DIR}/families/audioflamingo3/tests/cpp/test_audioflamingo3_host.cpp
    audio_frontend.cpp
    prompt.cpp
    wav.cpp
  )
  target_include_directories(test_audioflamingo3_host PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_audioflamingo3_host PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME audioflamingo3_host COMMAND test_audioflamingo3_host)
  set_tests_properties(audioflamingo3_host PROPERTIES LABELS "cpu")

  # Host-only checks of the tokenizer's NFC normalizer and Split pattern.
  add_executable(test_audioflamingo3_tokenizer
    ${PROJECT_SOURCE_DIR}/families/audioflamingo3/tests/cpp/test_audioflamingo3_tokenizer.cpp
    bpe_tokenizer.cpp
  )
  target_include_directories(test_audioflamingo3_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_audioflamingo3_tokenizer PRIVATE
    nlohmann_json::nlohmann_json
    ICU::uc
    ICU::i18n
  )
  target_compile_options(test_audioflamingo3_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME audioflamingo3_tokenizer COMMAND test_audioflamingo3_tokenizer)
  set_tests_properties(audioflamingo3_tokenizer PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_audioflamingo3_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/audioflamingo3/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_audioflamingo3_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_audioflamingo3_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_audioflamingo3_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_audioflamingo3_host test_audioflamingo3_sdk_c test_audioflamingo3_sdk_cpp)
  add_dependencies(test_audioflamingo3_tokenizer test_audioflamingo3_sdk_c test_audioflamingo3_sdk_cpp)
endif()
