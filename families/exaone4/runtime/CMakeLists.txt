# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
find_package(Threads REQUIRED)
find_path(ZSTD_INCLUDE_DIR zstd.h REQUIRED)
find_library(ZSTD_LIBRARY NAMES zstd libzstd.so.1 REQUIRED)

add_library(trtmc_model_exaone4 SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp plan_storage.cpp)
target_include_directories(trtmc_model_exaone4 PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include ${ZSTD_INCLUDE_DIR})
target_include_directories(trtmc_model_exaone4 SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_exaone4 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY}
  ${ZSTD_LIBRARY} Threads::Threads)
target_compile_options(trtmc_model_exaone4 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_exaone4 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_exaone4 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(exaone4_plan_storage
    ${PROJECT_SOURCE_DIR}/families/exaone4/tests/cpp/plan_storage_consumer.cpp plan_storage.cpp)
  target_include_directories(exaone4_plan_storage PRIVATE ${PROJECT_SOURCE_DIR} ${ZSTD_INCLUDE_DIR})
  target_link_libraries(exaone4_plan_storage PRIVATE ${ZSTD_LIBRARY})
  set_target_properties(exaone4_plan_storage PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(exaone4_tokenizer
    ${PROJECT_SOURCE_DIR}/families/exaone4/tests/cpp/tokenizer_consumer.cpp bpe_tokenizer.cpp)
  target_include_directories(exaone4_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(exaone4_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(exaone4_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")

  add_executable(exaone4_e2e
    ${PROJECT_SOURCE_DIR}/families/exaone4/tests/cpp/e2e_consumer.cpp bpe_tokenizer.cpp)
  target_include_directories(exaone4_e2e PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(exaone4_e2e PRIVATE trtmc_runtime trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(exaone4_e2e PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
