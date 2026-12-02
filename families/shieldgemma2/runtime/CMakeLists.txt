# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_shieldgemma2 SHARED
  image_preprocess.cpp
  pipeline.cpp
  plugin.cpp
)

# Keep floating-point rounding consistent across x86_64 and aarch64 during resampling.
set_source_files_properties(image_preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

target_include_directories(trtmc_model_shieldgemma2
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_shieldgemma2 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_shieldgemma2 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_shieldgemma2 PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_shieldgemma2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_shieldgemma2
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(FILES ${PROJECT_SOURCE_DIR}/families/shieldgemma2/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/shieldgemma2
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_shieldgemma2_runtime
    ${PROJECT_SOURCE_DIR}/families/shieldgemma2/tests/cpp/test_runtime.cpp
  )
  target_include_directories(test_shieldgemma2_runtime PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_shieldgemma2_runtime PRIVATE
    trtmc_model_shieldgemma2
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_shieldgemma2_runtime PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  add_test(
    NAME shieldgemma2_runtime
    COMMAND test_shieldgemma2_runtime
  )
  set_tests_properties(shieldgemma2_runtime PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_shieldgemma2_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/shieldgemma2/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_shieldgemma2_sdk_${_language} PRIVATE trtmc_c)
    set_target_properties(test_shieldgemma2_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
      BUILD_RPATH "\$ORIGIN"
    )
  endforeach()
  if(NOT MSVC)
    target_link_libraries(test_shieldgemma2_sdk_c PRIVATE m)
  endif()
endif()
