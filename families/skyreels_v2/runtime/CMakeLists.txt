# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

function(_skyreels_unavailable reason)
  if(DEFINED TRTMC_BUILD_FAMILIES AND NOT "*" IN_LIST TRTMC_BUILD_FAMILIES)
    message(FATAL_ERROR "Selected SkyReels V2 runtime unavailable: ${reason}")
  endif()
  message(STATUS "Skipping skyreels_v2: ${reason}")
  add_custom_target(trtmc_model_skyreels_v2
    COMMAND ${CMAKE_COMMAND} -E echo "SkyReels V2 runtime unavailable: ${reason}"
    COMMAND ${CMAKE_COMMAND} -E false
    VERBATIM)
endfunction()

if(NOT TARGET trtmc_byok_tvm_ffi)
  _skyreels_unavailable("its precision operations require TVM-FFI BYOK")
  return()
endif()
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_Interpreter_FOUND)
  execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c "import pathlib, site; print(next((str(p) for root in site.getsitepackages() if (p := pathlib.Path(root) / 'nvidia' / 'cudnn').is_dir()), ''))"
    OUTPUT_VARIABLE _skyreels_cudnn_root
    OUTPUT_STRIP_TRAILING_WHITESPACE
  )
endif()
if(_skyreels_cudnn_root)
  set(_skyreels_cudnn_include_hint "${_skyreels_cudnn_root}/include")
  set(_skyreels_cudnn_lib_hint "${_skyreels_cudnn_root}/lib")
endif()
find_path(SKYREELS_CUDNN_INCLUDE_DIR cudnn.h HINTS ${_skyreels_cudnn_include_hint})
find_library(SKYREELS_CUDNN_LIBRARY NAMES cudnn libcudnn.so.9 NAMES_PER_DIR HINTS ${_skyreels_cudnn_lib_hint})
if(NOT SKYREELS_CUDNN_INCLUDE_DIR OR NOT SKYREELS_CUDNN_LIBRARY)
  _skyreels_unavailable("the cuDNN development headers and library are required")
  return()
endif()
set(_skyreels_cudnn_version_header "${SKYREELS_CUDNN_INCLUDE_DIR}/cudnn_version.h")
if(NOT EXISTS "${_skyreels_cudnn_version_header}")
  set(_skyreels_cudnn_version_header "${SKYREELS_CUDNN_INCLUDE_DIR}/cudnn.h")
endif()
foreach(_skyreels_component IN ITEMS MAJOR MINOR)
  file(STRINGS "${_skyreels_cudnn_version_header}" _skyreels_version_line
    LIMIT_COUNT 1 REGEX "^#[ 	]*define[ 	]+CUDNN_${_skyreels_component}[ 	]+[0-9]+")
  string(REGEX MATCH "[0-9]+" _skyreels_cudnn_${_skyreels_component} "${_skyreels_version_line}")
endforeach()
if(_skyreels_cudnn_MAJOR STREQUAL "" OR _skyreels_cudnn_MINOR STREQUAL "" OR
   "${_skyreels_cudnn_MAJOR}.${_skyreels_cudnn_MINOR}" VERSION_LESS "9.13")
  _skyreels_unavailable("cuDNN 9.13 or newer is required")
  return()
endif()
get_filename_component(_skyreels_cudnn_lib_dir "${SKYREELS_CUDNN_LIBRARY}" DIRECTORY)

add_library(trtmc_model_skyreels_v2 SHARED
  plugin.cpp
  prompt_cleaner.cpp
  tokenizer.cpp
  precision_attention.cpp
  precision_kernels.cu
  precision_ops.cpp
)
target_include_directories(trtmc_model_skyreels_v2 PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_skyreels_v2 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
  ${TRTMC_TVM_FFI_INCLUDE_DIR}
  ${SKYREELS_CUDNN_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_skyreels_v2 PRIVATE
  trtmc_core nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY} ${SKYREELS_CUDNN_LIBRARY}
  trtmc_byok_tvm_ffi ${TRTMC_TVM_FFI_LIBRARY} ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_skyreels_v2 PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:--prec-div=true;--ftz=false>"
)
set_target_properties(trtmc_model_skyreels_v2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN;${_skyreels_cudnn_lib_dir};${TRTMC_TVM_FFI_LIBRARY_DIR}"
  INSTALL_RPATH "\$ORIGIN;\$ORIGIN/../../nvidia/cudnn/lib;\$ORIGIN/../../tvm_ffi/lib;${_skyreels_cudnn_lib_dir};${TRTMC_TVM_FFI_LIBRARY_DIR}"
)
install(TARGETS trtmc_model_skyreels_v2 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
  add_executable(test_skyreels_unipc ${PROJECT_SOURCE_DIR}/families/skyreels_v2/tests/cpp/test_skyreels_unipc.cpp)
  target_include_directories(test_skyreels_unipc PRIVATE ${PROJECT_SOURCE_DIR})
  target_compile_options(test_skyreels_unipc PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_skyreels_unipc COMMAND test_skyreels_unipc)
  add_executable(test_skyreels_tokenizer ${PROJECT_SOURCE_DIR}/families/skyreels_v2/tests/cpp/test_skyreels_tokenizer.cpp)
  target_include_directories(test_skyreels_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_skyreels_tokenizer PRIVATE trtmc_model_skyreels_v2 nlohmann_json::nlohmann_json)
  target_compile_options(test_skyreels_tokenizer PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(test_skyreels_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  add_test(NAME test_skyreels_tokenizer COMMAND test_skyreels_tokenizer --self-test)
endif()
