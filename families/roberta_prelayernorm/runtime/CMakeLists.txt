# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_roberta_prelayernorm SHARED bpe_tokenizer.cpp pipeline.cpp plugin.cpp)
target_include_directories(trtmc_model_roberta_prelayernorm PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_roberta_prelayernorm SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_roberta_prelayernorm PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_roberta_prelayernorm PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_roberta_prelayernorm PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_roberta_prelayernorm LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_roberta_prelayernorm_runtime
    ${PROJECT_SOURCE_DIR}/families/roberta_prelayernorm/tests/cpp/test_runtime.cpp)
  target_include_directories(test_roberta_prelayernorm_runtime PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_roberta_prelayernorm_runtime SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_roberta_prelayernorm_runtime PRIVATE trtmc_model_roberta_prelayernorm trtmc_core)
  target_compile_options(test_roberta_prelayernorm_runtime PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME roberta_prelayernorm_runtime COMMAND test_roberta_prelayernorm_runtime)
  set_tests_properties(roberta_prelayernorm_runtime PROPERTIES LABELS "cpu")
endif()
