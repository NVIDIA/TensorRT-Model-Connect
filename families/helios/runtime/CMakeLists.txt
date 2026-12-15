# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_path(HELIOS_SENTENCEPIECE_INCLUDE_DIR sentencepiece_processor.h REQUIRED)
find_library(HELIOS_SENTENCEPIECE_LIBRARY NAMES sentencepiece REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_helios SHARED plugin.cpp)
target_include_directories(trtmc_model_helios PRIVATE
  ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_helios SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR} ${HELIOS_SENTENCEPIECE_INCLUDE_DIR})
target_link_libraries(trtmc_model_helios PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ${HELIOS_SENTENCEPIECE_LIBRARY})
target_compile_options(trtmc_model_helios PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_helios PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_helios LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_helios_sampling ${CMAKE_CURRENT_SOURCE_DIR}/../tests/test_sampling.cpp)
  target_link_libraries(test_helios_sampling PRIVATE ICU::uc nlohmann_json::nlohmann_json)
  add_test(NAME test_helios_sampling COMMAND test_helios_sampling)
  add_executable(test_helios_sdk_cpp ${CMAKE_CURRENT_SOURCE_DIR}/../tests/sdk_consumer.cpp)
  target_link_libraries(test_helios_sdk_cpp PRIVATE trtmc_c)
  set_target_properties(test_helios_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
