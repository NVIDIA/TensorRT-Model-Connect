# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_bit SHARED
  bundle_config.cpp
  image_preprocess.cpp
  plugin.cpp
)

target_include_directories(trtmc_model_bit
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_bit SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_bit PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_bit PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_bit PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_bit
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(FILES ${PROJECT_SOURCE_DIR}/families/bit/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/bit
)

if(TRTMC_BUILD_TESTS)
  foreach(test_name IN ITEMS image_preprocess bundle_config)
    set(test_target test_bit_${test_name})
    add_executable(${test_target}
      ${PROJECT_SOURCE_DIR}/families/bit/tests/cpp/test_${test_name}.cpp
    )
    target_include_directories(${test_target} PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_link_libraries(${test_target} PRIVATE trtmc_model_bit)
    target_compile_options(${test_target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME bit_${test_name} COMMAND ${test_target})
    set_tests_properties(bit_${test_name} PROPERTIES LABELS "cpu")
  endforeach()
endif()
