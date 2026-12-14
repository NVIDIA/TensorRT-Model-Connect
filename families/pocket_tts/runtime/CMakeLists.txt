# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)
find_path(POCKET_TTS_SENTENCEPIECE_INCLUDE_DIR sentencepiece_processor.h REQUIRED)
find_library(POCKET_TTS_SENTENCEPIECE_LIBRARY NAMES sentencepiece REQUIRED)

add_library(trtmc_model_pocket_tts SHARED pipeline.cpp plugin.cpp prompt.cpp)
target_include_directories(trtmc_model_pocket_tts PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_pocket_tts SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR} ${POCKET_TTS_SENTENCEPIECE_INCLUDE_DIR})
target_link_libraries(trtmc_model_pocket_tts PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ${TRTMC_CUDART_LIBRARY}
  ${POCKET_TTS_SENTENCEPIECE_LIBRARY})
target_compile_options(trtmc_model_pocket_tts PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_pocket_tts PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_pocket_tts LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_pocket_tts_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_pocket_tts_sdk_cpp PRIVATE trtmc_c)
  add_dependencies(trtmc_model_pocket_tts test_pocket_tts_sdk_cpp)
  target_compile_options(test_pocket_tts_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_pocket_tts_sdk_cpp PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_pocket_tts_runtime_geometry ../tests/cpp/runtime_geometry.cpp)
  target_include_directories(test_pocket_tts_runtime_geometry PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_pocket_tts_runtime_geometry PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME test_pocket_tts_runtime_geometry COMMAND test_pocket_tts_runtime_geometry)

  add_executable(test_pocket_tts_prompt ../tests/cpp/prompt.cpp prompt.cpp)
  target_include_directories(test_pocket_tts_prompt PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_pocket_tts_prompt PRIVATE ICU::uc)
  add_test(NAME test_pocket_tts_prompt COMMAND test_pocket_tts_prompt)
endif()
