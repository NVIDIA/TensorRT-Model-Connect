# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_voice_isolator SHARED pipeline.cpp plugin.cpp dsp.cpp)
target_include_directories(trtmc_model_voice_isolator PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_voice_isolator SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_voice_isolator PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_voice_isolator PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_voice_isolator PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_voice_isolator LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_voice_isolator_dsp
    ${PROJECT_SOURCE_DIR}/families/voice_isolator/tests/cpp/test_dsp.cpp dsp.cpp)
  target_include_directories(test_voice_isolator_dsp PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_voice_isolator_dsp PRIVATE -UNDEBUG)
  add_test(NAME voice_isolator_dsp COMMAND test_voice_isolator_dsp)
  add_executable(voice_isolator_e2e
    ${PROJECT_SOURCE_DIR}/families/voice_isolator/tests/cpp/e2e_consumer.cpp)
  target_link_libraries(voice_isolator_e2e PRIVATE
    trtmc_runtime trtmc_c nlohmann_json::nlohmann_json Threads::Threads)
  set_target_properties(voice_isolator_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
