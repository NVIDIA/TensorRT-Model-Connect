# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_modernvbert SHARED plugin.cpp preprocess.cpp tokenizer.cpp)
target_include_directories(trtmc_model_modernvbert PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_modernvbert SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_modernvbert PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_modernvbert PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_modernvbert PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_modernvbert LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/modernvbert)

if(TRTMC_BUILD_TESTS)
  add_executable(test_modernvbert_host ../tests/cpp/host_check.cpp preprocess.cpp tokenizer.cpp)
  target_include_directories(test_modernvbert_host PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(test_modernvbert_host PRIVATE nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  set_target_properties(test_modernvbert_host PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
