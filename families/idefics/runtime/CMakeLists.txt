# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
find_package(ICU REQUIRED COMPONENTS uc)
add_library(trtmc_model_idefics SHARED plugin.cpp preprocess.cpp tokenizer.cpp)
target_include_directories(trtmc_model_idefics PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_link_libraries(trtmc_model_idefics PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc)
target_compile_options(trtmc_model_idefics PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_idefics PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "$ORIGIN" INSTALL_RPATH "$ORIGIN")
install(TARGETS trtmc_model_idefics LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/trtmc/families/idefics")
set_source_files_properties(preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")


if(TRTMC_BUILD_TESTS)
  add_executable(test_idefics_inputs
    ${PROJECT_SOURCE_DIR}/families/idefics/tests/cpp/check_inputs.cpp
    preprocess.cpp tokenizer.cpp)
  target_include_directories(test_idefics_inputs PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_idefics_inputs PRIVATE ICU::uc)
  set_target_properties(test_idefics_inputs PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
