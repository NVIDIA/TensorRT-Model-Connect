# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_path(RECURRENT_GEMMA_SENTENCEPIECE_INCLUDE_DIR sentencepiece_processor.h REQUIRED)
find_library(RECURRENT_GEMMA_SENTENCEPIECE_LIBRARY NAMES sentencepiece REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_recurrent_gemma SHARED plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_recurrent_gemma PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_recurrent_gemma SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR} ${RECURRENT_GEMMA_SENTENCEPIECE_INCLUDE_DIR})
target_link_libraries(trtmc_model_recurrent_gemma PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc
  ${TRTMC_CUDART_LIBRARY} ${RECURRENT_GEMMA_SENTENCEPIECE_LIBRARY})
target_compile_options(trtmc_model_recurrent_gemma PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_recurrent_gemma PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_recurrent_gemma LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
