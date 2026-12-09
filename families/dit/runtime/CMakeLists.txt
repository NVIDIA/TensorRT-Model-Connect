# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_dit SHARED
  config_loader.cpp
  pipeline.cpp
  plugin.cpp
  scheduler.cpp
)

target_include_directories(trtmc_model_dit
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_dit SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_dit PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
)
target_compile_options(trtmc_model_dit PRIVATE
  -Wall -Wextra -Wpedantic
)
set_target_properties(trtmc_model_dit PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_dit
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/dit
)

if(TRTMC_BUILD_TESTS)
  foreach(_variant IN ITEMS "" "_fma")
    set(_target "test_dit_host${_variant}")
    set(_test_name "dit_host${_variant}")
    add_executable(${_target}
      ${PROJECT_SOURCE_DIR}/families/dit/tests/cpp/test_dit_host.cpp
      config_loader.cpp
      pipeline.cpp
      scheduler.cpp
    )
    target_include_directories(${_target} PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_include_directories(${_target} SYSTEM PRIVATE
      ${TRTMC_CUDA_INCLUDE_DIR}
    )
    target_link_libraries(${_target} PRIVATE
      trtmc_core
      nlohmann_json::nlohmann_json
    )
    target_compile_options(${_target} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    add_test(NAME ${_test_name} COMMAND ${_target})
    set_tests_properties(${_test_name} PROPERTIES LABELS "cpu")
  endforeach()

  target_compile_options(test_dit_host_fma PRIVATE -O2 -ffp-contract=fast)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    target_compile_options(test_dit_host_fma PRIVATE -mfma)
  endif()

  foreach(_language IN ITEMS c cpp)
    add_executable(test_dit_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/dit/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_dit_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_dit_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_dit_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(trtmc_model_dit
    test_dit_sdk_c
    test_dit_sdk_cpp
  )
  add_dependencies(test_dit_host
    test_dit_sdk_c
    test_dit_sdk_cpp
  )
endif()
