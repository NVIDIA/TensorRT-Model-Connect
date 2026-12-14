# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_minimax_m2 SHARED bpe_tokenizer.cpp weights.cpp pipeline.cpp plugin.cpp)
target_include_directories(trtmc_model_minimax_m2 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_minimax_m2 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_minimax_m2 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY} ICU::uc ICU::i18n)
target_compile_options(trtmc_model_minimax_m2 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_minimax_m2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_minimax_m2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_minimax_m2_tokenizer ../tests/tokenizer_consumer.cpp)
  target_include_directories(test_minimax_m2_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_minimax_m2_tokenizer PRIVATE trtmc_model_minimax_m2 nlohmann_json::nlohmann_json)
  add_executable(test_minimax_m2_logits ../tests/logits_consumer.cpp)
  target_include_directories(test_minimax_m2_logits PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_minimax_m2_logits SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_minimax_m2_logits PRIVATE
    trtmc_model_minimax_m2 trtmc_core nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})
  add_executable(test_minimax_m2_sdk_cpp ../tests/sdk_consumer.cpp)
  target_link_libraries(test_minimax_m2_sdk_cpp PRIVATE trtmc_c)
  add_executable(test_minimax_m2_weights ../tests/weights_consumer.cpp)
  target_include_directories(test_minimax_m2_weights PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_minimax_m2_weights PRIVATE
    trtmc_model_minimax_m2 trtmc_core nlohmann_json::nlohmann_json)
  foreach(target IN ITEMS test_minimax_m2_tokenizer test_minimax_m2_logits test_minimax_m2_sdk_cpp test_minimax_m2_weights)
    set_target_properties(${target} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
endif()
