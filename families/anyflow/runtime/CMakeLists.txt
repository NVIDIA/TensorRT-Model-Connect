# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
find_path(ANYFLOW_SENTENCEPIECE_INCLUDE_DIR sentencepiece_processor.h REQUIRED)
find_library(ANYFLOW_SENTENCEPIECE_LIBRARY NAMES sentencepiece REQUIRED)

add_library(trtmc_model_anyflow SHARED pipeline.cpp plugin.cpp prompt_cleaner.cpp torch_random.cpp)
target_include_directories(trtmc_model_anyflow PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_anyflow SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR} ${ANYFLOW_SENTENCEPIECE_INCLUDE_DIR})
target_link_libraries(trtmc_model_anyflow PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${ANYFLOW_SENTENCEPIECE_LIBRARY})
target_compile_features(trtmc_model_anyflow PRIVATE cxx_std_20)
target_compile_options(trtmc_model_anyflow PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
set_target_properties(trtmc_model_anyflow PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_anyflow LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/anyflow)

if(TRTMC_BUILD_TESTS)
  add_subdirectory("../tests" "${CMAKE_CURRENT_BINARY_DIR}/tests")
endif()
