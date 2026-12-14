# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_kyutai_speech_to_text SHARED plugin.cpp transcript.cpp)
target_include_directories(trtmc_model_kyutai_speech_to_text PRIVATE
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_kyutai_speech_to_text SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_kyutai_speech_to_text PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_kyutai_speech_to_text PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_kyutai_speech_to_text PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_kyutai_speech_to_text LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_kyutai_speech_to_text_transcript
    transcript.cpp ${PROJECT_SOURCE_DIR}/families/kyutai_speech_to_text/tests/cpp/test_transcript.cpp)
  target_include_directories(test_kyutai_speech_to_text_transcript PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  add_test(NAME kyutai_speech_to_text_transcript COMMAND test_kyutai_speech_to_text_transcript)

  foreach(language IN ITEMS c cpp)
    set(target test_kyutai_speech_to_text_sdk_${language})
    add_executable(test_kyutai_speech_to_text_sdk_${language}
      ${PROJECT_SOURCE_DIR}/families/kyutai_speech_to_text/tests/sdk_consumer.${language})
    target_link_libraries(${target} PRIVATE trtmc_c)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
endif()
