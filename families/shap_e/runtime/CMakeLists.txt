# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_shap_e SHARED plugin.cpp mesh.cpp tokenizer.cpp)
target_include_directories(trtmc_model_shap_e PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_model_shap_e PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
target_compile_options(trtmc_model_shap_e PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_shap_e PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_shap_e LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_shap_e_task ${CMAKE_CURRENT_SOURCE_DIR}/../tests/cpp/test_task.cpp)
  target_link_libraries(test_shap_e_task PRIVATE trtmc_c trtmc_model_shap_e nlohmann_json::nlohmann_json)
  target_compile_options(test_shap_e_task PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_shap_e_task trtmc_model_shap_e trtmc_backend_trt)
  add_test(NAME test_shap_e_task COMMAND test_shap_e_task)
  set_tests_properties(test_shap_e_task PROPERTIES LABELS cpu)
endif()
