# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_lilt SHARED document.cpp plugin.cpp tokenizer.cpp)
target_include_directories(trtmc_model_lilt PRIVATE ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_lilt SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_lilt PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
target_compile_options(trtmc_model_lilt PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_lilt PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_lilt LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_subdirectory(../tests ${CMAKE_CURRENT_BINARY_DIR}/tests)
endif()
