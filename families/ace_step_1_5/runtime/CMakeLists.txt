# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)
add_library(trtmc_model_ace_step_1_5 SHARED plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_ace_step_1_5 PRIVATE ${PROJECT_SOURCE_DIR})
target_link_libraries(trtmc_model_ace_step_1_5 PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc)
target_compile_options(trtmc_model_ace_step_1_5 PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_ace_step_1_5 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_ace_step_1_5 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/ace_step_1_5)

if(TRTMC_BUILD_TESTS)
  add_executable(test_ace_step_1_5_sampling ../tests/cpp/sampling.cpp)
  target_include_directories(test_ace_step_1_5_sampling PRIVATE
    "${PROJECT_SOURCE_DIR}" "${PROJECT_SOURCE_DIR}/core/runtime/include")
  target_compile_options(test_ace_step_1_5_sampling PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME ace_step_1_5_sampling COMMAND test_ace_step_1_5_sampling)
  set_tests_properties(ace_step_1_5_sampling PROPERTIES LABELS "cpu")

  add_executable(test_ace_step_1_5_tokenizer ../tests/cpp/tokenizer.cpp bpe_tokenizer.cpp)
  target_include_directories(test_ace_step_1_5_tokenizer PRIVATE "${PROJECT_SOURCE_DIR}")
  target_link_libraries(test_ace_step_1_5_tokenizer PRIVATE nlohmann_json::nlohmann_json ICU::uc)
  target_compile_options(test_ace_step_1_5_tokenizer PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_ace_step_1_5_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  # An isolated E2E runner can build only the CTest target against a prebuilt runtime.
  add_dependencies(test_ace_step_1_5_sampling test_ace_step_1_5_tokenizer)
  add_dependencies(trtmc_model_ace_step_1_5 test_ace_step_1_5_sampling)
endif()
