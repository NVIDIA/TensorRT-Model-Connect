# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_granitemoehybrid SHARED pipeline.cpp plugin.cpp sampler.cpp tokenizer.cpp)
target_include_directories(trtmc_model_granitemoehybrid PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_granitemoehybrid SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_granitemoehybrid PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ICU::uc ICU::i18n ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_granitemoehybrid PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_granitemoehybrid PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_granitemoehybrid LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(granitemoehybrid_tokenizer_probe
    ${PROJECT_SOURCE_DIR}/families/granitemoehybrid/tests/cpp/tokenizer_probe.cpp tokenizer.cpp)
  target_include_directories(granitemoehybrid_tokenizer_probe PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(granitemoehybrid_tokenizer_probe PRIVATE
    nlohmann_json::nlohmann_json ICU::uc ICU::i18n)
  target_compile_options(granitemoehybrid_tokenizer_probe PRIVATE -Wall -Wextra -Wpedantic)
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_granitemoehybrid_sampler
    ${PROJECT_SOURCE_DIR}/families/granitemoehybrid/tests/cpp/test_sampler.cpp sampler.cpp)
  target_include_directories(test_granitemoehybrid_sampler PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME test_granitemoehybrid_sampler COMMAND test_granitemoehybrid_sampler)
endif()

if(TRTMC_BUILD_TESTS)
  foreach(_language IN ITEMS c cpp)
    add_executable(test_granitemoehybrid_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/granitemoehybrid/tests/sdk_consumer.${_language})
    target_link_libraries(test_granitemoehybrid_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_granitemoehybrid_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_granitemoehybrid_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
  add_dependencies(test_granitemoehybrid_sampler test_granitemoehybrid_sdk_c test_granitemoehybrid_sdk_cpp)
endif()
