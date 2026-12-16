# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_sana SHARED pipeline.cpp plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_sana PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_sana SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_sana PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_sana PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_sana PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_sana LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
if(TRTMC_BUILD_TESTS)
  add_executable(test_sana_scheduler ${PROJECT_SOURCE_DIR}/families/sana/tests/cpp/test_scheduler.cpp)
  target_include_directories(test_sana_scheduler PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_sana_scheduler PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME sana_scheduler COMMAND test_sana_scheduler)
  set_tests_properties(sana_scheduler PROPERTIES LABELS "cpu")
endif()
