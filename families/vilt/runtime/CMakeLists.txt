# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_vilt SHARED wordpiece_tokenizer.cpp image_preprocess_seam.cpp plugin.cpp)
target_include_directories(trtmc_model_vilt PRIVATE ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_vilt SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_vilt PRIVATE ICU::uc ICU::i18n trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_vilt PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_vilt PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_vilt LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_vilt_contract ../tests/cpp/test_contract.cpp)
  target_include_directories(test_vilt_contract PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_vilt_contract PRIVATE trtmc_model_vilt nlohmann_json::nlohmann_json)
  set_target_properties(test_vilt_contract PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_vilt_contract COMMAND test_vilt_contract)
endif()
