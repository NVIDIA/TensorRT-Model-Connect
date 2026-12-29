# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

if(NOT TARGET trtmc_byok_tvm_ffi)
  if(DEFINED TRTMC_BUILD_FAMILIES AND NOT "*" IN_LIST TRTMC_BUILD_FAMILIES)
    message(FATAL_ERROR
      "Selected Dory2 runtime requires TVM-FFI BYOK support "
      "(configure with -DTRTMC_ENABLE_BYOK=ON and TVM-FFI available)")
  endif()
  message(STATUS "Skipping dory2: TVM-FFI BYOK support is unavailable")
  if(TRTMC_BUILD_TESTS)
    add_executable(test_dory2_text_runtime
      ../tests/cpp/test_text_runtime.cpp sampler.cpp tokenizer.cpp
    )
    target_include_directories(test_dory2_text_runtime PRIVATE ${PROJECT_SOURCE_DIR})
    target_link_libraries(test_dory2_text_runtime PRIVATE nlohmann_json::nlohmann_json)
    target_compile_options(test_dory2_text_runtime PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(test_dory2_text_runtime PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    add_test(NAME test_dory2_text_runtime COMMAND test_dory2_text_runtime)
    set_tests_properties(test_dory2_text_runtime PROPERTIES LABELS "cpu")

    add_executable(test_dory2_pipeline_recovery
      ../tests/cpp/test_pipeline_recovery.cpp
      plugin.cpp
      sampler.cpp
      tokenizer.cpp
      ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
    )
    target_include_directories(test_dory2_pipeline_recovery PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_include_directories(test_dory2_pipeline_recovery SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
    target_link_libraries(test_dory2_pipeline_recovery PRIVATE nlohmann_json::nlohmann_json)
    target_compile_definitions(test_dory2_pipeline_recovery PRIVATE
      TRTMC_RUNTIME_VERSION_STRING="${PROJECT_VERSION}"
    )
    target_compile_options(test_dory2_pipeline_recovery PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(test_dory2_pipeline_recovery PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    add_test(NAME test_dory2_pipeline_recovery COMMAND test_dory2_pipeline_recovery)
    set_tests_properties(test_dory2_pipeline_recovery PROPERTIES LABELS "cpu")

    foreach(_language IN ITEMS c cpp)
      add_executable(test_dory2_sdk_${_language}
        ${PROJECT_SOURCE_DIR}/families/dory2/tests/sdk_consumer.${_language}
      )
      target_link_libraries(test_dory2_sdk_${_language} PRIVATE trtmc_c)
      target_compile_options(test_dory2_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
      set_target_properties(test_dory2_sdk_${_language} PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
      )
    endforeach()
  endif()
  return()
endif()

add_library(trtmc_model_dory2 SHARED
  gdp_kernels.cu
  gdp_kernels_ffi.cpp
  gdp_kernels_init.cpp
  plugin.cpp
  sampler.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_dory2 PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_dory2 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
  ${TRTMC_TVM_FFI_INCLUDE_DIR}
)
add_dependencies(trtmc_model_dory2 trtmc_byok_tvm_ffi)
target_link_libraries(trtmc_model_dory2 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${TRTMC_TVM_FFI_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_definitions(trtmc_model_dory2 PRIVATE TRTMC_DORY2_HAS_GDP_KERNELS=1)
target_compile_options(trtmc_model_dory2 PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra;--fmad=true;--prec-div=true;--prec-sqrt=true;--ftz=false>"
)
set_target_properties(trtmc_model_dory2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN;${TRTMC_TVM_FFI_LIBRARY_DIR}"
  INSTALL_RPATH "\$ORIGIN;\$ORIGIN/../../tvm_ffi/lib;${TRTMC_TVM_FFI_LIBRARY_DIR}"
)
install(TARGETS trtmc_model_dory2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/../UNICODE_LICENSE.txt
  ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/dory2
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_dory2_text_runtime
    ../tests/cpp/test_text_runtime.cpp sampler.cpp tokenizer.cpp
  )
  target_include_directories(test_dory2_text_runtime PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_dory2_text_runtime PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_dory2_text_runtime PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_dory2_text_runtime PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME test_dory2_text_runtime COMMAND test_dory2_text_runtime)
  set_tests_properties(test_dory2_text_runtime PROPERTIES LABELS "cpu")

  add_executable(test_dory2_pipeline_recovery
    ../tests/cpp/test_pipeline_recovery.cpp
    plugin.cpp
    sampler.cpp
    tokenizer.cpp
    ${PROJECT_SOURCE_DIR}/core/runtime/primitives/device_tensor.cpp
  )
  target_include_directories(test_dory2_pipeline_recovery PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_dory2_pipeline_recovery SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_dory2_pipeline_recovery PRIVATE nlohmann_json::nlohmann_json)
  target_compile_definitions(test_dory2_pipeline_recovery PRIVATE
    TRTMC_RUNTIME_VERSION_STRING="${PROJECT_VERSION}"
  )
  target_compile_options(test_dory2_pipeline_recovery PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_dory2_pipeline_recovery PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME test_dory2_pipeline_recovery COMMAND test_dory2_pipeline_recovery)
  set_tests_properties(test_dory2_pipeline_recovery PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_dory2_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/dory2/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_dory2_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_dory2_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    set_target_properties(test_dory2_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(trtmc_model_dory2 test_dory2_sdk_c test_dory2_sdk_cpp)
endif()
