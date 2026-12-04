# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_minimax_m3 SHARED bpe_tokenizer.cpp weights.cpp pipeline.cpp plugin.cpp precision.cu)
target_include_directories(trtmc_model_minimax_m3 PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_minimax_m3 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR} ${TRTMC_TRT_INCLUDE_DIR})
target_link_libraries(trtmc_model_minimax_m3 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json CUDA::cudart ${TRTMC_TRT_LIBRARY} ICU::uc ICU::i18n)
target_compile_options(trtmc_model_minimax_m3 PRIVATE "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
# TensorRT retains the creator pointer after the last family instance is released.
target_link_options(trtmc_model_minimax_m3 PRIVATE LINKER:-z,nodelete)
set_target_properties(trtmc_model_minimax_m3 PROPERTIES
  CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_minimax_m3 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_minimax_m3_tokenizer ${PROJECT_SOURCE_DIR}/families/minimax_m3/tests/tokenizer_consumer.cpp)
  target_include_directories(test_minimax_m3_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_minimax_m3_tokenizer PRIVATE trtmc_model_minimax_m3 nlohmann_json::nlohmann_json)
  set_target_properties(test_minimax_m3_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_executable(test_minimax_m3_logits ${PROJECT_SOURCE_DIR}/families/minimax_m3/tests/logits_consumer.cpp)
  target_include_directories(test_minimax_m3_logits PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_minimax_m3_logits SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_minimax_m3_logits PRIVATE trtmc_model_minimax_m3 trtmc_core nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})
  set_target_properties(test_minimax_m3_logits PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  foreach(_language IN ITEMS c cpp)
    add_executable(test_minimax_m3_sdk_${_language} ${PROJECT_SOURCE_DIR}/families/minimax_m3/tests/sdk_consumer.${_language})
    target_link_libraries(test_minimax_m3_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_minimax_m3_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_dependencies(test_minimax_m3_sdk_${_language} test_minimax_m3_logits)
    add_dependencies(test_minimax_m3_sdk_${_language} test_minimax_m3_tokenizer)
    set_target_properties(test_minimax_m3_sdk_${_language} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
endif()
