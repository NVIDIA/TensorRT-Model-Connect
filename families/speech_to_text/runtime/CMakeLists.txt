# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_speech_to_text SHARED plugin.cpp features.cpp decoding.cpp)
target_include_directories(trtmc_model_speech_to_text PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_speech_to_text SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_speech_to_text PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_speech_to_text PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_speech_to_text PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_speech_to_text LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  foreach(component features decoding)
    set(target test_speech_to_text_${component})
    add_executable(${target}
      ${component}.cpp
      ${PROJECT_SOURCE_DIR}/families/speech_to_text/tests/cpp/test_${component}.cpp)
    target_include_directories(${target} PRIVATE
      ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
    add_test(NAME speech_to_text_${component} COMMAND ${target})
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
      target_compile_options(${target} PRIVATE -ffp-contract=fast)
      if(CMAKE_SYSTEM_PROCESSOR MATCHES "^x86_64$")
        target_compile_options(${target} PRIVATE -mfma)
      endif()
    endif()
  endforeach()

  foreach(language IN ITEMS c cpp)
    set(target test_speech_to_text_sdk_${language})
    add_executable(test_speech_to_text_sdk_${language}
      ${PROJECT_SOURCE_DIR}/families/speech_to_text/tests/sdk_consumer.${language})
    target_link_libraries(${target} PRIVATE trtmc_c)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
endif()
