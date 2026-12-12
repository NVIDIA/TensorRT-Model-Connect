# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_cogview4 SHARED
  pipeline.cpp
  plugin.cpp
  runtime_config.cpp
  scheduler.cpp
  tokenizer.cpp
)

target_include_directories(trtmc_model_cogview4
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_cogview4 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_cogview4 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_cogview4 PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_cogview4 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_cogview4
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  ${CMAKE_CURRENT_SOURCE_DIR}/../UNICODE_LICENSE.txt
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/cogview4
)

if(TRTMC_BUILD_TESTS)
  set(_cogview4_enable_fma_test TRUE)
  if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    if(CMAKE_CROSSCOMPILING)
      set(_cogview4_enable_fma_test FALSE)
    else()
      include(CheckCXXSourceRuns)
      set(_cogview4_saved_req_flags "${CMAKE_REQUIRED_FLAGS}")
      set(CMAKE_REQUIRED_FLAGS "${CMAKE_REQUIRED_FLAGS} -O2 -mfma -ffp-contract=fast")
      check_cxx_source_runs("
        int main() {
          volatile double a = 1.25, b = 2.5, c = 0.5;
          return (__builtin_fma(a, b, c) > 3.6) ? 0 : 1;
        }
      " _cogview4_host_supports_fma)
      set(CMAKE_REQUIRED_FLAGS "${_cogview4_saved_req_flags}")
      if(NOT _cogview4_host_supports_fma)
        set(_cogview4_enable_fma_test FALSE)
      endif()
    endif()
  endif()

  set(_cogview4_test_variants "base")
  if(_cogview4_enable_fma_test)
    list(APPEND _cogview4_test_variants "_fma")
  endif()

  foreach(_variant IN LISTS _cogview4_test_variants)
    set(_suffix "")
    if(_variant STREQUAL "_fma")
      set(_suffix "_fma")
    endif()
    set(_target "test_cogview4_host${_suffix}")
    set(_test_name "cogview4_host${_suffix}")
    add_executable(${_target}
      ${PROJECT_SOURCE_DIR}/families/cogview4/tests/cpp/test_cogview4_host.cpp
      runtime_config.cpp
      scheduler.cpp
      tokenizer.cpp
    )
    target_include_directories(${_target} PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_link_libraries(${_target} PRIVATE
      nlohmann_json::nlohmann_json
    )
    target_compile_options(${_target} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    if(_variant STREQUAL "_fma")
      target_compile_options(${_target} PRIVATE
        -O2 -ffp-contract=fast
        "$<$<IN_LIST:${CMAKE_SYSTEM_PROCESSOR},x86_64;AMD64>:-mfma>"
      )
    endif()
    add_test(NAME ${_test_name} COMMAND ${_target})
    set_tests_properties(${_test_name} PROPERTIES LABELS "cpu")
  endforeach()

  foreach(_language IN ITEMS c cpp)
    add_executable(test_cogview4_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/cogview4/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_cogview4_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_cogview4_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_cogview4_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_cogview4_host
    test_cogview4_sdk_c
    test_cogview4_sdk_cpp
  )
endif()
