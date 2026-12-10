# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(trtmc_model_fun_asr_nano SHARED pipeline.cpp plugin.cpp fbank.cpp)
target_include_directories(trtmc_model_fun_asr_nano PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_fun_asr_nano SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_fun_asr_nano PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_fun_asr_nano PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_fun_asr_nano PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_fun_asr_nano LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(fun_asr_nano_e2e ${PROJECT_SOURCE_DIR}/families/fun_asr_nano/tests/cpp/e2e_consumer.cpp)
  target_link_libraries(fun_asr_nano_e2e PRIVATE trtmc_runtime nlohmann_json::nlohmann_json)
  set_target_properties(fun_asr_nano_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(fun_asr_nano_frontend ${PROJECT_SOURCE_DIR}/families/fun_asr_nano/tests/cpp/frontend_consumer.cpp fbank.cpp)
  target_include_directories(fun_asr_nano_frontend PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(fun_asr_nano_frontend PRIVATE nlohmann_json::nlohmann_json)
  set_target_properties(fun_asr_nano_frontend PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
