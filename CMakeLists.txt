# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.20)
project(tensorrt_model_connect VERSION 0.1.1 LANGUAGES C CXX CUDA)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH_USE_ORIGIN TRUE)

include(GNUInstallDirs)
find_package(CUDAToolkit REQUIRED)
# Prefer an installed nlohmann_json. Fetch it only when none is found, so that
# projects can build this SDK without installing the package first.
find_package(nlohmann_json 3.11 QUIET)
if(NOT nlohmann_json_FOUND)
  include(FetchContent)
  FetchContent_Declare(nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG v3.11.3
    GIT_SHALLOW TRUE
  )
  FetchContent_MakeAvailable(nlohmann_json)
endif()
option(TRTMC_BUILD_SERVER "Build the optional text-generation server application" ON)
find_package(Threads REQUIRED)

set(_trtmc_dependency_roots
  /usr
  /usr/local
  /usr/local/cuda
  /opt/tensorrt
)
if(DEFINED ENV{TRT_ROOT})
  list(PREPEND _trtmc_dependency_roots "$ENV{TRT_ROOT}")
endif()

find_path(TRTMC_TRT_INCLUDE_DIR
  NAMES NvInferRuntime.h
  HINTS ${_trtmc_dependency_roots}
  PATH_SUFFIXES include include/zapped_headers
  REQUIRED
)
find_library(TRTMC_TRT_LIBRARY
  NAMES nvinfer libnvinfer.so.11
  HINTS ${_trtmc_dependency_roots}
  PATH_SUFFIXES lib lib64 lib/aarch64-linux-gnu lib/x86_64-linux-gnu
  REQUIRED
)

include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/edge_llm/EdgeLLM.cmake")

option(TRTMC_ENABLE_BYOK "Enable the optional TVM-FFI BYOK bridge" ON)
set(TRTMC_HAS_TVM_FFI OFF)
if(TRTMC_ENABLE_BYOK)
  find_package(Python3 COMPONENTS Interpreter QUIET)
  if(Python3_Interpreter_FOUND)
    execute_process(
      COMMAND "${Python3_EXECUTABLE}" -c
        "import importlib.util; s=importlib.util.find_spec('tvm_ffi'); print(s.submodule_search_locations[0] if s else '')"
      OUTPUT_VARIABLE TRTMC_TVM_FFI_ROOT
      OUTPUT_STRIP_TRAILING_WHITESPACE
      ERROR_QUIET
    )
  endif()
  find_path(TRTMC_TVM_FFI_INCLUDE_DIR
    NAMES tvm/ffi/c_api.h
    HINTS "${TRTMC_TVM_FFI_ROOT}"
    PATH_SUFFIXES include
  )
  find_library(TRTMC_TVM_FFI_LIBRARY
    NAMES tvm_ffi
    HINTS "${TRTMC_TVM_FFI_ROOT}"
    PATH_SUFFIXES lib
  )
  if(TRTMC_TVM_FFI_INCLUDE_DIR AND TRTMC_TVM_FFI_LIBRARY)
    set(TRTMC_HAS_TVM_FFI ON)
    get_filename_component(
      TRTMC_TVM_FFI_LIBRARY_DIR "${TRTMC_TVM_FFI_LIBRARY}" DIRECTORY
    )
  else()
    message(FATAL_ERROR
      "TRTMC_ENABLE_BYOK=ON requires apache-tvm-ffi==0.1.12; "
      "install the project dependencies or configure -DTRTMC_ENABLE_BYOK=OFF"
    )
  endif()
endif()

# Family CMake files use these two variables to link the shared Engine API.
set(TRTMC_CUDA_INCLUDE_DIR ${CUDAToolkit_INCLUDE_DIRS})
set(TRTMC_CUDART_LIBRARY CUDA::cudart)

add_library(trtmc_core SHARED
  core/runtime/bundle/bundle_format.cpp
  core/runtime/primitives/cuda_common.cpp
  core/runtime/primitives/device_tensor.cpp
  core/runtime/primitives/engine_timing.cpp
  core/runtime/primitives/trt_common.cpp
)
target_include_directories(trtmc_core
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/core/runtime/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${PROJECT_SOURCE_DIR}/core
)
target_include_directories(trtmc_core SYSTEM PRIVATE ${CUDAToolkit_INCLUDE_DIRS})
target_link_libraries(trtmc_core
  PUBLIC
    CUDA::cudart
  PRIVATE
    nlohmann_json::nlohmann_json
)
target_compile_definitions(trtmc_core
  PUBLIC
    TRTMC_RUNTIME_VERSION_STRING="${PROJECT_VERSION}"
)
target_compile_options(trtmc_core PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_core PROPERTIES
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

add_library(trtmc_runtime SHARED
  core/runtime/loader/family_loader.cpp
)
target_include_directories(trtmc_runtime
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/core/runtime/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
  PRIVATE
    ${PROJECT_SOURCE_DIR}/core
)
target_link_libraries(trtmc_runtime
  PRIVATE
    trtmc_core
    ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_runtime PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_runtime PROPERTIES
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

add_library(trtmc_c SHARED
  core/api/runtime/api.cpp
  core/api/runtime/text_runtime.cpp
  core/api/runtime/text_tasks.cpp
  core/api/runtime/image_tasks.cpp
  core/api/runtime/control.cpp
  core/api/runtime/audio.cpp
  core/api/runtime/features.cpp
  core/api/runtime/mesh.cpp
  core/api/runtime/numeric.cpp
  core/api/runtime/scores.cpp
  core/api/runtime/stream.cpp
  core/api/runtime/video.cpp
  core/api/runtime/perception.cpp
  core/api/runtime/point_cloud.cpp
  core/api/runtime/language.cpp
  core/api/runtime/tracking.cpp
  core/api/runtime/speech.cpp
  core/api/runtime/action.cpp
  core/api/runtime/recurrent.cpp
  core/api/runtime/structure.cpp
  core/api/runtime/ranking.cpp
)
add_library(trtmc::c ALIAS trtmc_c)
target_include_directories(trtmc_c
  PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/core/api/include>
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/core/runtime/include>
    $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(trtmc_c PRIVATE trtmc_runtime trtmc_core Threads::Threads ${CMAKE_DL_LIBS})
target_compile_definitions(trtmc_c PRIVATE
  TRTMC_C_BUILD
  TRTMC_VERSION_STRING="${PROJECT_VERSION}"
)
target_compile_options(trtmc_c PRIVATE -Wall -Wextra -Wpedantic)
target_link_options(trtmc_c PRIVATE
  "-Wl,--version-script=${PROJECT_SOURCE_DIR}/core/api/runtime/exports.map"
)
set_target_properties(trtmc_c PROPERTIES
  EXPORT_NAME c
  VERSION 1
  SOVERSION 1
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN YES
  LINK_DEPENDS "${PROJECT_SOURCE_DIR}/core/api/runtime/exports.map"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

add_library(trtmc_backend_trt SHARED
  core/runtime/tensorrt/trt_backend.cpp
  core/runtime/tensorrt/trt_logger.cpp
  core/runtime/tensorrt/trt_module_impl.cpp
)
target_include_directories(trtmc_backend_trt
  PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
    ${PROJECT_SOURCE_DIR}/core
)
target_include_directories(trtmc_backend_trt SYSTEM PRIVATE
  ${TRTMC_TRT_INCLUDE_DIR}
  ${CUDAToolkit_INCLUDE_DIRS}
)
target_link_libraries(trtmc_backend_trt
  PRIVATE
    trtmc_core
    ${TRTMC_TRT_LIBRARY}
    CUDA::cudart
    ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_backend_trt PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_backend_trt PROPERTIES
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

option(TRTMC_BUILD_BACKEND_RTX "Build TensorRT-RTX backend DSO" OFF)
if(TRTMC_BUILD_BACKEND_RTX)
  if(NOT IS_DIRECTORY "${TRTMC_RTX_INCLUDE_DIR}" OR
     NOT EXISTS "${TRTMC_RTX_INCLUDE_DIR}/NvInfer.h")
    message(FATAL_ERROR
      "TRTMC_BUILD_BACKEND_RTX=ON requires TRTMC_RTX_INCLUDE_DIR with NvInfer.h"
    )
  endif()
  if(NOT IS_DIRECTORY "${TRTMC_RTX_LIBRARY_DIR}")
    message(FATAL_ERROR
      "TRTMC_BUILD_BACKEND_RTX=ON requires TRTMC_RTX_LIBRARY_DIR"
    )
  endif()
  find_library(TRTMC_RTX_LIBRARY
    NAMES tensorrt_rtx
    PATHS "${TRTMC_RTX_LIBRARY_DIR}"
    NO_DEFAULT_PATH
  )
  if(NOT TRTMC_RTX_LIBRARY)
    message(FATAL_ERROR
      "TRTMC_RTX_LIBRARY_DIR does not contain libtensorrt_rtx"
    )
  endif()

  add_library(trtmc_backend_rtx SHARED
    core/runtime/tensorrt/rtx_backend.cpp
    core/runtime/tensorrt/trt_logger.cpp
    core/runtime/tensorrt/trt_module_impl.cpp
  )
  target_include_directories(trtmc_backend_rtx
    PRIVATE
      ${PROJECT_SOURCE_DIR}/core/runtime/include
      ${PROJECT_SOURCE_DIR}/core
  )
  target_include_directories(trtmc_backend_rtx SYSTEM PRIVATE
    ${TRTMC_RTX_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
  )
  target_link_libraries(trtmc_backend_rtx
    PRIVATE
      trtmc_core
      ${TRTMC_RTX_LIBRARY}
      CUDA::cudart
  )
  target_compile_options(trtmc_backend_rtx PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(trtmc_backend_rtx PROPERTIES
    OUTPUT_NAME trtmc_backend_trt_rtx
    BUILD_RPATH "\$ORIGIN"
    INSTALL_RPATH "\$ORIGIN"
  )
endif()

if(TRTMC_HAS_TVM_FFI)
  add_library(trtmc_byok_tvm_ffi SHARED
    core/runtime/byok/byok.cpp
    core/runtime/byok/tvm_ffi_function.cpp
    core/runtime/byok/tvm_ffi_kernel_creator.cpp
    core/runtime/byok/tvm_ffi_kernel_plugin.cpp
  )
  target_include_directories(trtmc_byok_tvm_ffi
    PUBLIC
      $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/core/runtime/include>
      $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
      ${PROJECT_SOURCE_DIR}/core
  )
  target_include_directories(trtmc_byok_tvm_ffi SYSTEM PRIVATE
    ${TRTMC_TRT_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${TRTMC_TVM_FFI_INCLUDE_DIR}
  )
  target_link_libraries(trtmc_byok_tvm_ffi PRIVATE
    ${TRTMC_TRT_LIBRARY}
    CUDA::cudart
    ${TRTMC_TVM_FFI_LIBRARY}
    nlohmann_json::nlohmann_json
  )
  target_compile_definitions(trtmc_byok_tvm_ffi PRIVATE
    TRTMC_HAS_TRT=1
    TRTMC_HAS_TVM_FFI=1
  )
  target_compile_options(trtmc_byok_tvm_ffi PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(trtmc_byok_tvm_ffi PROPERTIES
    BUILD_RPATH "\$ORIGIN"
    INSTALL_RPATH "\$ORIGIN;${TRTMC_TVM_FFI_LIBRARY_DIR}"
  )
endif()

option(TRTMC_BUILD_TESTS "Build tests" ON)
option(TRTMC_BUILD_EXAMPLES "Build examples" ON)
if(TRTMC_BUILD_TESTS)
  enable_testing()
endif()

# A family owns its target, sources, dependencies, warnings, and installation.
# The root knows only the directory convention; adding a family never changes
# a central source or target list.
set(TRTMC_BUILD_FAMILIES "*" CACHE STRING
  "Model families to configure (semicolon-separated names; * for all; empty for core only)"
)
set(_trtmc_unknown_families ${TRTMC_BUILD_FAMILIES})
file(GLOB _trtmc_family_runtime_cmake CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/families/*/runtime/CMakeLists.txt"
)
foreach(_trtmc_runtime_cmake IN LISTS _trtmc_family_runtime_cmake)
  get_filename_component(_trtmc_runtime_dir "${_trtmc_runtime_cmake}" DIRECTORY)
  get_filename_component(_trtmc_family_dir "${_trtmc_runtime_dir}" DIRECTORY)
  get_filename_component(_trtmc_family "${_trtmc_family_dir}" NAME)
  if(NOT "*" IN_LIST TRTMC_BUILD_FAMILIES AND
     NOT _trtmc_family IN_LIST TRTMC_BUILD_FAMILIES)
    continue()
  endif()
  list(REMOVE_ITEM _trtmc_unknown_families "${_trtmc_family}")
  add_subdirectory(
    "${_trtmc_runtime_dir}"
    "${CMAKE_BINARY_DIR}/families/${_trtmc_family}"
  )
endforeach()
list(REMOVE_ITEM _trtmc_unknown_families "*")
if(_trtmc_unknown_families)
  message(FATAL_ERROR "Unknown model families in TRTMC_BUILD_FAMILIES: ${_trtmc_unknown_families}")
endif()

# Family command descriptions are data: help must not load a model or backend.
file(GLOB _trtmc_cli_descriptions CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/families/*/cli.json"
)
foreach(_trtmc_description IN LISTS _trtmc_cli_descriptions)
  get_filename_component(_trtmc_description_dir "${_trtmc_description}" DIRECTORY)
  get_filename_component(_trtmc_description_family "${_trtmc_description_dir}" NAME)
  configure_file("${_trtmc_description}"
    "${CMAKE_BINARY_DIR}/families/${_trtmc_description_family}/cli.json" COPYONLY)
  install(FILES "${_trtmc_description}"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/trtmc/families/${_trtmc_description_family}")
endforeach()

option(TRTMC_USE_STATIC_JPEG
  "Link static libjpeg so packaged binaries do not depend on a system libjpeg SONAME" ON)
option(TRTMC_REQUIRE_LIBJPEG
  "Fail configuration if system libjpeg is not found instead of falling back to stb_image" OFF)
# Keep auto-discovered JPEG paths in private _TRTMC_AUTO_JPEG_* cache entries so
# explicit -DJPEG_INCLUDE_DIR / -DJPEG_LIBRARY* user overrides are never confused
# with earlier search results or discarded when TRTMC_USE_STATIC_JPEG changes.
if(TRTMC_USE_STATIC_JPEG)
  set(_trtmc_jpeg_link_mode "STATIC")
else()
  set(_trtmc_jpeg_link_mode "AUTO")
endif()
if(DEFINED _TRTMC_CACHED_JPEG_LINK_MODE AND
   NOT _TRTMC_CACHED_JPEG_LINK_MODE STREQUAL _trtmc_jpeg_link_mode)
  unset(_TRTMC_AUTO_JPEG_INCLUDE_DIR CACHE)
  unset(_TRTMC_AUTO_JPEG_LIBRARY_RELEASE CACHE)
  unset(_TRTMC_AUTO_JPEG_LIBRARY_DEBUG CACHE)
  unset(FIND_PACKAGE_MESSAGE_DETAILS_JPEG CACHE)
endif()
set(_TRTMC_CACHED_JPEG_LINK_MODE "${_trtmc_jpeg_link_mode}" CACHE INTERNAL
  "Last JPEG linkage mode used for JPEG discovery")
unset(_trtmc_jpeg_link_mode)

set(_trtmc_jpeg_user_include OFF)
if(DEFINED CACHE{JPEG_INCLUDE_DIR} AND JPEG_INCLUDE_DIR)
  set(_trtmc_jpeg_user_include ON)
endif()
set(_trtmc_jpeg_user_library OFF)
foreach(_trtmc_jpeg_var IN ITEMS JPEG_LIBRARY JPEG_LIBRARY_RELEASE JPEG_LIBRARY_DEBUG)
  if(DEFINED CACHE{${_trtmc_jpeg_var}} AND ${_trtmc_jpeg_var})
    set(_trtmc_jpeg_user_library ON)
  endif()
endforeach()

set(JPEG_FOUND FALSE)
if(NOT CMAKE_DISABLE_FIND_PACKAGE_JPEG)
  set(_trtmc_jpeg_have_include "${_trtmc_jpeg_user_include}")
  if(NOT _trtmc_jpeg_user_include)
    find_path(_TRTMC_AUTO_JPEG_INCLUDE_DIR jpeglib.h)
    mark_as_advanced(_TRTMC_AUTO_JPEG_INCLUDE_DIR)
    if(_TRTMC_AUTO_JPEG_INCLUDE_DIR)
      set(JPEG_INCLUDE_DIR "${_TRTMC_AUTO_JPEG_INCLUDE_DIR}")
      set(_trtmc_jpeg_have_include ON)
    endif()
  endif()
  set(_trtmc_jpeg_have_library "${_trtmc_jpeg_user_library}")
  if(NOT _trtmc_jpeg_user_library)
    set(_trtmc_jpeg_names ${JPEG_NAMES} jpeg jpeg-static libjpeg libjpeg-static)
    set(_trtmc_jpeg_names_debug)
    foreach(_trtmc_jpeg_name IN LISTS _trtmc_jpeg_names)
      list(APPEND _trtmc_jpeg_names_debug "${_trtmc_jpeg_name}d")
    endforeach()
    if(TRTMC_USE_STATIC_JPEG)
      set(_trtmc_saved_find_library_suffixes "${CMAKE_FIND_LIBRARY_SUFFIXES}")
      set(CMAKE_FIND_LIBRARY_SUFFIXES "${CMAKE_STATIC_LIBRARY_SUFFIX}")
    endif()
    find_library(_TRTMC_AUTO_JPEG_LIBRARY_RELEASE NAMES ${_trtmc_jpeg_names} NAMES_PER_DIR)
    find_library(_TRTMC_AUTO_JPEG_LIBRARY_DEBUG NAMES ${_trtmc_jpeg_names_debug} NAMES_PER_DIR)
    mark_as_advanced(_TRTMC_AUTO_JPEG_LIBRARY_RELEASE _TRTMC_AUTO_JPEG_LIBRARY_DEBUG)
    if(TRTMC_USE_STATIC_JPEG)
      set(CMAKE_FIND_LIBRARY_SUFFIXES "${_trtmc_saved_find_library_suffixes}")
      unset(_trtmc_saved_find_library_suffixes)
    endif()
    if(_TRTMC_AUTO_JPEG_LIBRARY_RELEASE)
      set(JPEG_LIBRARY_RELEASE "${_TRTMC_AUTO_JPEG_LIBRARY_RELEASE}")
    endif()
    if(_TRTMC_AUTO_JPEG_LIBRARY_DEBUG)
      set(JPEG_LIBRARY_DEBUG "${_TRTMC_AUTO_JPEG_LIBRARY_DEBUG}")
    endif()
    if(_TRTMC_AUTO_JPEG_LIBRARY_RELEASE AND _TRTMC_AUTO_JPEG_LIBRARY_DEBUG AND
       NOT _TRTMC_AUTO_JPEG_LIBRARY_RELEASE STREQUAL _TRTMC_AUTO_JPEG_LIBRARY_DEBUG)
      set(JPEG_LIBRARY
        optimized "${_TRTMC_AUTO_JPEG_LIBRARY_RELEASE}"
        debug "${_TRTMC_AUTO_JPEG_LIBRARY_DEBUG}")
      set(_trtmc_jpeg_have_library ON)
    elseif(_TRTMC_AUTO_JPEG_LIBRARY_RELEASE)
      set(JPEG_LIBRARY "${_TRTMC_AUTO_JPEG_LIBRARY_RELEASE}")
      set(_trtmc_jpeg_have_library ON)
    elseif(_TRTMC_AUTO_JPEG_LIBRARY_DEBUG)
      set(JPEG_LIBRARY "${_TRTMC_AUTO_JPEG_LIBRARY_DEBUG}")
      set(_trtmc_jpeg_have_library ON)
    endif()
  endif()
  if(_trtmc_jpeg_have_include AND _trtmc_jpeg_have_library)
    if(TRTMC_USE_STATIC_JPEG)
      set(_trtmc_saved_find_library_suffixes "${CMAKE_FIND_LIBRARY_SUFFIXES}")
      set(CMAKE_FIND_LIBRARY_SUFFIXES "${CMAKE_STATIC_LIBRARY_SUFFIX}")
    endif()
    find_package(JPEG)
    if(TRTMC_USE_STATIC_JPEG)
      set(CMAKE_FIND_LIBRARY_SUFFIXES "${_trtmc_saved_find_library_suffixes}")
      unset(_trtmc_saved_find_library_suffixes)
    endif()
  endif()
endif()
set(_trtmc_jpeg_is_static OFF)
set(_trtmc_jpeg_resolved_libs)
if(JPEG_FOUND)
  if(TARGET JPEG::JPEG)
    get_target_property(_trtmc_jpeg_configs JPEG::JPEG IMPORTED_CONFIGURATIONS)
    set(_trtmc_jpeg_loc_props IMPORTED_LOCATION)
    if(_trtmc_jpeg_configs)
      foreach(_trtmc_jpeg_cfg IN LISTS _trtmc_jpeg_configs)
        list(APPEND _trtmc_jpeg_loc_props "IMPORTED_LOCATION_${_trtmc_jpeg_cfg}")
      endforeach()
    endif()
    list(APPEND _trtmc_jpeg_loc_props
      IMPORTED_LOCATION_RELEASE
      IMPORTED_LOCATION_DEBUG
      IMPORTED_LOCATION_RELWITHDEBINFO
      IMPORTED_LOCATION_MINSIZEREL)
    list(REMOVE_DUPLICATES _trtmc_jpeg_loc_props)
    foreach(_trtmc_jpeg_prop IN LISTS _trtmc_jpeg_loc_props)
      get_target_property(_trtmc_jpeg_loc JPEG::JPEG "${_trtmc_jpeg_prop}")
      if(_trtmc_jpeg_loc)
        list(APPEND _trtmc_jpeg_resolved_libs "${_trtmc_jpeg_loc}")
      endif()
    endforeach()
  endif()
  foreach(_trtmc_jpeg_lib IN LISTS JPEG_LIBRARIES)
    if(NOT _trtmc_jpeg_lib MATCHES "^(optimized|debug|general)$")
      list(APPEND _trtmc_jpeg_resolved_libs "${_trtmc_jpeg_lib}")
    endif()
  endforeach()
  list(REMOVE_DUPLICATES _trtmc_jpeg_resolved_libs)
  if(NOT _trtmc_jpeg_resolved_libs AND TRTMC_USE_STATIC_JPEG)
    message(FATAL_ERROR
      "TRTMC_USE_STATIC_JPEG=ON requires a static libjpeg archive, but no library path was resolved")
  endif()
  foreach(_trtmc_jpeg_lib IN LISTS _trtmc_jpeg_resolved_libs)
    set(_trtmc_jpeg_lib_is_archive OFF)
    if(EXISTS "${_trtmc_jpeg_lib}" AND NOT IS_DIRECTORY "${_trtmc_jpeg_lib}")
      file(READ "${_trtmc_jpeg_lib}" _trtmc_jpeg_magic LIMIT 8 HEX)
      if(_trtmc_jpeg_magic STREQUAL "213c617263683e0a" OR
         _trtmc_jpeg_magic STREQUAL "213c7468696e3e0a")
        set(_trtmc_jpeg_lib_is_archive ON)
      endif()
    endif()
    if(_trtmc_jpeg_lib_is_archive)
      set(_trtmc_jpeg_is_static ON)
    elseif(TRTMC_USE_STATIC_JPEG)
      message(FATAL_ERROR
        "TRTMC_USE_STATIC_JPEG=ON requires a static libjpeg archive, but resolved: ${_trtmc_jpeg_lib}")
    endif()
  endforeach()

  # Pair auto-discovered headers with the selected library's installation prefix
  # so a shared-only prefix ahead in search order cannot pair mismatched headers
  # with a static archive from another installation.
  set(_trtmc_jpeg_primary_lib "")
  if(TARGET JPEG::JPEG AND CMAKE_BUILD_TYPE)
    string(TOUPPER "${CMAKE_BUILD_TYPE}" _trtmc_jpeg_build_upper)
    get_target_property(_trtmc_jpeg_primary_lib JPEG::JPEG
      "IMPORTED_LOCATION_${_trtmc_jpeg_build_upper}")
  endif()
  if(NOT _trtmc_jpeg_primary_lib AND _trtmc_jpeg_resolved_libs)
    list(GET _trtmc_jpeg_resolved_libs 0 _trtmc_jpeg_primary_lib)
  endif()
  if(_trtmc_jpeg_primary_lib)
    get_filename_component(_trtmc_jpeg_lib_dir "${_trtmc_jpeg_primary_lib}" DIRECTORY)
    get_filename_component(_trtmc_jpeg_arch_dir "${_trtmc_jpeg_lib_dir}" NAME)
    get_filename_component(_trtmc_jpeg_prefix1 "${_trtmc_jpeg_lib_dir}" DIRECTORY)
    get_filename_component(_trtmc_jpeg_prefix2 "${_trtmc_jpeg_prefix1}" DIRECTORY)
    if(NOT _trtmc_jpeg_user_include)
      get_filename_component(_trtmc_jpeg_cur_inc_real "${JPEG_INCLUDE_DIR}" REALPATH)
      set(_trtmc_jpeg_paired_inc "")
      foreach(_trtmc_jpeg_cand_prefix IN ITEMS "${_trtmc_jpeg_prefix1}" "${_trtmc_jpeg_prefix2}")
        set(_trtmc_jpeg_cand_inc "${_trtmc_jpeg_cand_prefix}/include")
        if(EXISTS "${_trtmc_jpeg_cand_inc}/jpeglib.h")
          get_filename_component(_trtmc_jpeg_cand_inc_real "${_trtmc_jpeg_cand_inc}" REALPATH)
          if(NOT _trtmc_jpeg_cand_inc_real STREQUAL _trtmc_jpeg_cur_inc_real)
            set(_trtmc_jpeg_paired_inc "${_trtmc_jpeg_cand_inc}")
          endif()
          break()
        endif()
      endforeach()
      if(_trtmc_jpeg_paired_inc)
        set(_TRTMC_AUTO_JPEG_INCLUDE_DIR "${_trtmc_jpeg_paired_inc}" CACHE PATH
          "Auto-discovered JPEG include directory" FORCE)
        set(JPEG_INCLUDE_DIR "${_trtmc_jpeg_paired_inc}")
        set(JPEG_INCLUDE_DIRS "${JPEG_INCLUDE_DIR}")
      endif()
    endif()
    set(_trtmc_jpeg_iface_incs "${JPEG_INCLUDE_DIR}")
    if(NOT EXISTS "${JPEG_INCLUDE_DIR}/jconfig.h" AND
       NOT "${JPEG_INCLUDE_DIR}" STREQUAL "/usr/include")
      foreach(_trtmc_jpeg_inc_sub IN ITEMS
          "${CMAKE_LIBRARY_ARCHITECTURE}"
          "${_trtmc_jpeg_arch_dir}")
        if(_trtmc_jpeg_inc_sub AND
           EXISTS "${JPEG_INCLUDE_DIR}/${_trtmc_jpeg_inc_sub}/jconfig.h")
          list(APPEND _trtmc_jpeg_iface_incs "${JPEG_INCLUDE_DIR}/${_trtmc_jpeg_inc_sub}")
          break()
        endif()
      endforeach()
    endif()
    set(JPEG_INCLUDE_DIRS "${_trtmc_jpeg_iface_incs}")
    if(TARGET JPEG::JPEG)
      set_target_properties(JPEG::JPEG PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES "${_trtmc_jpeg_iface_incs}")
    endif()
  endif()

  # Verify that the selected JPEG headers match every distinct resolved library
  # path (JPEG_LIB_VERSION, sizeof(jpeg_decompress_struct), 8-bit sample
  # decoding, and byte-exact Pillow parity on a 4:4:0 color fixture that
  # distinguishes libjpeg-turbo from IJG libjpeg 8b). Re-run on every configure
  # so in-place library/symlink updates are never masked by stale cache entries.
  set(_trtmc_jpeg_abi_src "${CMAKE_BINARY_DIR}/CMakeFiles/trtmc_check_jpeg_abi.cpp")
  file(WRITE "${_trtmc_jpeg_abi_src}"
    "#include <cstdint>\n"
    "#include <cstdio>\n"
    "#include <cstdlib>\n"
    "#include <jpeglib.h>\n"
    "static_assert(BITS_IN_JSAMPLE == 8 && sizeof(JSAMPLE) == 1,\n"
    "              \"TRTMC requires an 8-bit libjpeg decoder\");\n"
    "static void trtmc_jpeg_abi_error_exit(j_common_ptr) { std::exit(1); }\n"
    "int main(int argc, char** argv) {\n"
    "  if (argc != 2) return 2;\n"
    "  std::FILE* file = std::fopen(argv[1], \"rb\");\n"
    "  if (!file) return 3;\n"
    "  jpeg_decompress_struct cinfo{};\n"
    "  jpeg_error_mgr jerr{};\n"
    "  cinfo.err = jpeg_std_error(&jerr);\n"
    "  jerr.error_exit = trtmc_jpeg_abi_error_exit;\n"
    "  jpeg_create_decompress(&cinfo);\n"
    "  jpeg_stdio_src(&cinfo, file);\n"
    "  if (jpeg_read_header(&cinfo, TRUE) != JPEG_HEADER_OK) std::exit(4);\n"
    "  cinfo.out_color_space = JCS_RGB;\n"
    "  cinfo.dct_method = JDCT_ISLOW;\n"
    "  cinfo.do_fancy_upsampling = TRUE;\n"
    "  jpeg_start_decompress(&cinfo);\n"
    "  if (cinfo.data_precision != 8 || cinfo.output_width != 37 ||\n"
    "      cinfo.output_height != 29 || cinfo.output_components != 3) std::exit(5);\n"
    "  const JDIMENSION stride = cinfo.output_width * cinfo.output_components;\n"
    "  JSAMPARRAY row = (*cinfo.mem->alloc_sarray)(\n"
    "      reinterpret_cast<j_common_ptr>(&cinfo), JPOOL_IMAGE, stride, 1);\n"
    "  std::uint64_t hash = 14695981039346656037ULL;\n"
    "  while (cinfo.output_scanline < cinfo.output_height) {\n"
    "    if (jpeg_read_scanlines(&cinfo, row, 1) != 1) std::exit(6);\n"
    "    for (JDIMENSION i = 0; i < stride; ++i) {\n"
    "      hash ^= static_cast<std::uint8_t>(row[0][i]);\n"
    "      hash *= 1099511628211ULL;\n"
    "    }\n"
    "  }\n"
    "  jpeg_finish_decompress(&cinfo);\n"
    "  jpeg_destroy_decompress(&cinfo);\n"
    "  std::fclose(file);\n"
    "  return hash == 0x7c53b1c5f2e24582ULL ? 0 : 7;\n"
    "}\n")
  set(_trtmc_jpeg_abi_ok ON)
  set(_trtmc_jpeg_abi_failed_lib "")
  if(NOT _trtmc_jpeg_resolved_libs)
    set(_trtmc_jpeg_abi_ok OFF)
    set(_trtmc_jpeg_abi_failed_lib "<empty>")
  endif()
  set(_trtmc_jpeg_probe_idx 0)
  foreach(_trtmc_jpeg_probe_lib IN LISTS _trtmc_jpeg_resolved_libs)
    math(EXPR _trtmc_jpeg_probe_idx "${_trtmc_jpeg_probe_idx} + 1")
    set(_trtmc_jpeg_probe_target "_trtmc_jpeg_abi_probe_${_trtmc_jpeg_probe_idx}")
    if(NOT TARGET "${_trtmc_jpeg_probe_target}")
      add_library("${_trtmc_jpeg_probe_target}" UNKNOWN IMPORTED)
    endif()
    set_target_properties("${_trtmc_jpeg_probe_target}" PROPERTIES
      IMPORTED_LOCATION "${_trtmc_jpeg_probe_lib}"
      INTERFACE_INCLUDE_DIRECTORIES "${JPEG_INCLUDE_DIRS}")
    unset(_trtmc_jpeg_abi_run CACHE)
    unset(_trtmc_jpeg_abi_compiled CACHE)
    unset(_trtmc_jpeg_abi_run)
    unset(_trtmc_jpeg_abi_compiled)
    if(CMAKE_CROSSCOMPILING)
      try_compile(_trtmc_jpeg_abi_compiled
        "${CMAKE_BINARY_DIR}/CMakeFiles/trtmc_jpeg_abi_${_trtmc_jpeg_probe_idx}"
        "${_trtmc_jpeg_abi_src}"
        LINK_LIBRARIES "${_trtmc_jpeg_probe_target}")
      if(NOT _trtmc_jpeg_abi_compiled)
        set(_trtmc_jpeg_abi_ok OFF)
        set(_trtmc_jpeg_abi_failed_lib "${_trtmc_jpeg_probe_lib}")
        break()
      endif()
    else()
      try_run(_trtmc_jpeg_abi_run _trtmc_jpeg_abi_compiled
        "${CMAKE_BINARY_DIR}/CMakeFiles/trtmc_jpeg_abi_${_trtmc_jpeg_probe_idx}"
        "${_trtmc_jpeg_abi_src}"
        LINK_LIBRARIES "${_trtmc_jpeg_probe_target}"
        ARGS "${PROJECT_SOURCE_DIR}/apps/cli/tests/data/jpeg/rgb-440.jpg")
      if(NOT _trtmc_jpeg_abi_compiled OR NOT _trtmc_jpeg_abi_run EQUAL 0)
        set(_trtmc_jpeg_abi_ok OFF)
        set(_trtmc_jpeg_abi_failed_lib "${_trtmc_jpeg_probe_lib}")
        break()
      endif()
    endif()
  endforeach()
  unset(_trtmc_jpeg_abi_run CACHE)
  unset(_trtmc_jpeg_abi_compiled CACHE)
  if(NOT _trtmc_jpeg_abi_ok)
    if(TRTMC_REQUIRE_LIBJPEG OR _trtmc_jpeg_user_include OR _trtmc_jpeg_user_library)
      message(FATAL_ERROR
        "Selected JPEG headers (${JPEG_INCLUDE_DIRS}) and library "
        "(${_trtmc_jpeg_abi_failed_lib}) failed 8-bit Pillow-parity ABI verification")
    else()
      message(WARNING
        "Selected JPEG headers (${JPEG_INCLUDE_DIRS}) and library "
        "(${_trtmc_jpeg_abi_failed_lib}) failed 8-bit Pillow-parity ABI verification; "
        "falling back to stb_image")
      set(JPEG_FOUND FALSE)
      set(_trtmc_jpeg_is_static OFF)
    endif()
  endif()
endif()
if(TRTMC_REQUIRE_LIBJPEG AND NOT JPEG_FOUND)
  message(FATAL_ERROR
    "TRTMC_REQUIRE_LIBJPEG=ON requires libjpeg (install libjpeg-turbo8-dev on Ubuntu or "
    "libjpeg62-turbo-dev on Debian; TRTMC_USE_STATIC_JPEG=ON requires libjpeg.a), "
    "but find_package(JPEG) did not find it")
endif()

add_library(trtmc_media_io STATIC apps/cli/io.cpp)
target_include_directories(trtmc_media_io PRIVATE
  ${PROJECT_SOURCE_DIR}/apps
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_media_io SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)
target_compile_options(trtmc_media_io PRIVATE -Wall -Wextra -Wpedantic)
if(JPEG_FOUND)
  target_link_libraries(trtmc_media_io PRIVATE JPEG::JPEG)
  target_compile_definitions(trtmc_media_io PRIVATE TRTMC_HAVE_LIBJPEG=1)
else()
  message(STATUS "libjpeg not found; CLI JPEG decoding will fall back to stb_image")
endif()

add_library(trtmc_cli STATIC
  apps/cli/cli.cpp
  apps/cli/family_cli.cpp
  apps/cli/sdk_features.cpp
  apps/cli/sdk_action.cpp
  apps/cli/sdk_replay.cpp
  apps/cli/sdk_audio.cpp
  apps/cli/sdk_image.cpp
  apps/cli/sdk_video.cpp
  apps/cli/sdk_numeric.cpp
  apps/cli/sdk_perception.cpp
  apps/cli/sdk_language.cpp
  apps/cli/sdk_structure.cpp
)
target_include_directories(trtmc_cli
  PUBLIC ${PROJECT_SOURCE_DIR}/apps
  PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
    ${PROJECT_SOURCE_DIR}/third_party/stb
)
target_link_libraries(trtmc_cli
  PUBLIC trtmc_runtime
  PRIVATE
    trtmc_media_io
    trtmc_c
    trtmc_core
    nlohmann_json::nlohmann_json
    ${CMAKE_DL_LIBS}
)
target_compile_definitions(trtmc_cli PRIVATE TRTMC_VERSION_STRING="${PROJECT_VERSION}")
target_compile_options(trtmc_cli PRIVATE -Wall -Wextra -Wpedantic)
set_source_files_properties(apps/cli/io.cpp PROPERTIES
  COMPILE_OPTIONS "-Wno-missing-field-initializers;-Wno-pedantic"
)

add_executable(trtmc apps/cli/main.cpp)
target_include_directories(trtmc PRIVATE ${PROJECT_SOURCE_DIR}/apps)
target_link_libraries(trtmc PRIVATE trtmc_cli)
target_compile_options(trtmc PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc PROPERTIES
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
)

# Dev-only tool: loads one bundle ONCE and generates for many prompts in a
# single process, to measure/compare decode behavior without re-paying the
# ~60s per-process engine-deserialization cost of `trtmc run` for each
# prompt. Not part of the installed/shipped CLI surface.
add_executable(mtp_batch_runner apps/cli/batch_runner.cpp)
target_include_directories(mtp_batch_runner PRIVATE ${PROJECT_SOURCE_DIR}/apps)
target_link_libraries(mtp_batch_runner PRIVATE trtmc_c trtmc_runtime trtmc_core nlohmann_json::nlohmann_json)
target_compile_options(mtp_batch_runner PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(mtp_batch_runner PROPERTIES
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)

if(TRTMC_BUILD_SERVER)
  add_library(trtmc_server STATIC
    apps/server/native_worker.cpp
  )
  target_include_directories(trtmc_server
    PUBLIC ${PROJECT_SOURCE_DIR}/apps
    PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(trtmc_server
    PRIVATE trtmc_core
    PUBLIC trtmc_runtime trtmc_c
    PRIVATE
      trtmc_media_io
      nlohmann_json::nlohmann_json
  )
  target_compile_options(trtmc_server PRIVATE -Wall -Wextra -Wpedantic)

  add_executable(trtmc-server apps/server/main.cpp)
  target_include_directories(trtmc-server PRIVATE ${PROJECT_SOURCE_DIR}/apps)
  target_link_libraries(trtmc-server PRIVATE trtmc_server)
  target_compile_options(trtmc-server PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(trtmc-server PROPERTIES
    BUILD_RPATH "\$ORIGIN"
    INSTALL_RPATH "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
  )

  add_custom_target(trtmc_server_python ALL
    COMMAND ${CMAKE_COMMAND} -E remove_directory
      "${PROJECT_BINARY_DIR}/server/python/trtmc_server"
    COMMAND ${CMAKE_COMMAND} -E copy_directory
      "${PROJECT_SOURCE_DIR}/apps/server/python/trtmc_server"
      "${PROJECT_BINARY_DIR}/server/python/trtmc_server"
    COMMENT "Copying the text server Python control plane"
  )
  add_dependencies(trtmc-server trtmc_server_python)
endif()

if(TRTMC_BUILD_EXAMPLES)
  add_executable(trtmc_benchmark_worker apps/benchmark/native/benchmark_worker.cpp)
  target_include_directories(trtmc_benchmark_worker PRIVATE
    ${PROJECT_SOURCE_DIR}/apps
    ${PROJECT_SOURCE_DIR}/core/runtime/include
    ${PROJECT_SOURCE_DIR}/third_party/stb
  )
  target_link_libraries(trtmc_benchmark_worker PRIVATE
    trtmc_media_io
    trtmc_c
    trtmc_runtime
    trtmc_core
    CUDA::cudart
    nlohmann_json::nlohmann_json
  )
  target_compile_options(trtmc_benchmark_worker PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(trtmc_benchmark_worker PROPERTIES
    BUILD_RPATH "\$ORIGIN"
    INSTALL_RPATH "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
  )
endif()

if(TRTMC_BUILD_EXAMPLES OR TRTMC_BUILD_TESTS)
  add_executable(trtmc_dataset_benchmark apps/benchmark/native/dataset_benchmark.cpp)
  if(NOT TRTMC_BUILD_EXAMPLES)
    set_target_properties(trtmc_dataset_benchmark PROPERTIES EXCLUDE_FROM_ALL TRUE)
  endif()
  target_include_directories(trtmc_dataset_benchmark PRIVATE
    ${PROJECT_SOURCE_DIR}/apps
    ${PROJECT_SOURCE_DIR}/core/runtime/include
    ${PROJECT_SOURCE_DIR}/apps/benchmark/native
  )
  target_link_libraries(trtmc_dataset_benchmark PRIVATE
    trtmc_c
    trtmc_runtime
    nlohmann_json::nlohmann_json
  )
  target_compile_options(trtmc_dataset_benchmark PRIVATE -Wall -Wextra -Wpedantic)
  set_target_properties(trtmc_dataset_benchmark PROPERTIES
    BUILD_RPATH "\$ORIGIN"
    INSTALL_RPATH "\$ORIGIN/../${CMAKE_INSTALL_LIBDIR}"
  )
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_bundle_format_v1 core/runtime/tests/test_bundle_format_v1.cpp)
  target_include_directories(test_bundle_format_v1 PRIVATE ${PROJECT_SOURCE_DIR}/core)
  target_link_libraries(test_bundle_format_v1 PRIVATE trtmc_core)
  target_compile_options(test_bundle_format_v1 PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME bundle_format_v1 COMMAND test_bundle_format_v1)

  add_executable(test_cuda_mem_pool core/runtime/tests/test_cuda_mem_pool.cpp)
  target_include_directories(test_cuda_mem_pool PRIVATE ${PROJECT_SOURCE_DIR}/core)
  target_link_libraries(test_cuda_mem_pool PRIVATE trtmc_core)
  target_compile_options(test_cuda_mem_pool PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME cuda_mem_pool COMMAND test_cuda_mem_pool)
  set_tests_properties(cuda_mem_pool PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)

  add_executable(test_engine_timing core/runtime/tests/test_engine_timing.cpp)
  target_link_libraries(test_engine_timing PRIVATE trtmc_core)
  target_compile_options(test_engine_timing PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME engine_timing COMMAND test_engine_timing)

  add_executable(test_task_api core/runtime/tests/test_task_api.cpp)
  target_include_directories(test_task_api PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_compile_options(test_task_api PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME task_api COMMAND test_task_api)

  add_executable(test_internal_config core/runtime/tests/test_internal_config.cpp)
  target_include_directories(test_internal_config PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_compile_options(test_internal_config PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME internal_config COMMAND test_internal_config)

  add_executable(test_cpp_config core/api/tests/test_cpp_config.cpp)
  target_link_libraries(test_cpp_config PRIVATE trtmc_c)
  target_compile_options(test_cpp_config PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME cpp_config COMMAND test_cpp_config)

  add_executable(test_header_helpers core/api/tests/test_header_helpers.cpp)
  target_include_directories(test_header_helpers PRIVATE
    ${PROJECT_SOURCE_DIR}/core/api/include
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_compile_features(test_header_helpers PRIVATE cxx_std_17)
  target_compile_options(test_header_helpers PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME header_helpers COMMAND test_header_helpers)
  set_tests_properties(header_helpers PROPERTIES LABELS cpu)

  add_executable(test_cli apps/cli/tests/test_cli.cpp)
  target_include_directories(test_cli PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
    ${PROJECT_SOURCE_DIR}/core
    ${PROJECT_SOURCE_DIR}/apps
  )
  target_link_libraries(test_cli PRIVATE trtmc_cli trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_cli PRIVATE -Wall -Wextra -Wpedantic)
  add_executable(test_retrieval_cli apps/cli/tests/test_retrieval_cli.cpp)
  target_link_libraries(test_retrieval_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_retrieval_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME retrieval_cli COMMAND test_retrieval_cli)
  add_test(NAME cli COMMAND test_cli)

  add_executable(test_audio_codec_cli apps/cli/tests/test_audio_codec_cli.cpp)
  target_include_directories(test_audio_codec_cli PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include ${PROJECT_SOURCE_DIR}/apps)
  target_link_libraries(test_audio_codec_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_audio_codec_cli PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME audio_codec_cli COMMAND test_audio_codec_cli ${CMAKE_BINARY_DIR}/audio-codec-cli-data)
  add_executable(test_video_classification_cli apps/cli/tests/test_video_classification_cli.cpp)
  target_include_directories(test_video_classification_cli PRIVATE ${PROJECT_SOURCE_DIR}/apps)
  target_link_libraries(test_video_classification_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_video_classification_cli PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME video_classification_cli COMMAND test_video_classification_cli
    ${CMAKE_BINARY_DIR}/video-classification-cli-test)

  add_executable(test_document_encoding_cli apps/cli/tests/test_document_encoding_cli.cpp)
  target_include_directories(test_document_encoding_cli PRIVATE ${PROJECT_SOURCE_DIR}/apps)
  target_link_libraries(test_document_encoding_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_document_encoding_cli PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME document_encoding_cli COMMAND test_document_encoding_cli
    ${CMAKE_BINARY_DIR}/document-encoding-cli-test)

  add_executable(test_audio_features_cli apps/cli/tests/test_audio_features_cli.cpp)
  target_include_directories(test_audio_features_cli PRIVATE ${PROJECT_SOURCE_DIR}/apps)
  target_link_libraries(test_audio_features_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_audio_features_cli PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME audio_features_cli COMMAND test_audio_features_cli ${CMAKE_BINARY_DIR}/audio-features-cli-test)

  add_executable(test_keypoint_cli apps/cli/tests/test_keypoint_cli.cpp)
  target_include_directories(test_keypoint_cli PRIVATE ${PROJECT_SOURCE_DIR}/apps)
  target_link_libraries(test_keypoint_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_keypoint_cli PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME keypoint_cli COMMAND test_keypoint_cli ${CMAKE_BINARY_DIR}/keypoint-cli-test)


  if(TRTMC_BUILD_SERVER)
    add_executable(test_server_worker apps/server/tests/test_native_worker.cpp)
    target_include_directories(test_server_worker PRIVATE
      ${PROJECT_SOURCE_DIR}/core/runtime/include
      ${PROJECT_SOURCE_DIR}/apps
    )
    target_link_libraries(test_server_worker PRIVATE trtmc_server nlohmann_json::nlohmann_json)
    target_compile_options(test_server_worker PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME server_worker COMMAND test_server_worker)

    add_executable(test_server_embedding_worker apps/server/tests/test_embedding_worker.cpp)
    target_include_directories(test_server_embedding_worker PRIVATE
      ${PROJECT_SOURCE_DIR}/apps ${PROJECT_SOURCE_DIR}/core/runtime/include)
    target_link_libraries(test_server_embedding_worker PRIVATE trtmc_server nlohmann_json::nlohmann_json)
    target_compile_options(test_server_embedding_worker PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME server_embedding_worker COMMAND test_server_embedding_worker)
    set_tests_properties(server_embedding_worker PROPERTIES LABELS cpu)
    add_executable(test_server_ranking_worker apps/server/tests/test_ranking_worker.cpp)
    target_include_directories(test_server_ranking_worker PRIVATE
      ${PROJECT_SOURCE_DIR}/apps ${PROJECT_SOURCE_DIR}/core/runtime/include)
    target_link_libraries(test_server_ranking_worker PRIVATE trtmc_server nlohmann_json::nlohmann_json)
    target_compile_options(test_server_ranking_worker PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME server_ranking_worker COMMAND test_server_ranking_worker)
    set_tests_properties(server_ranking_worker PROPERTIES LABELS cpu)

    add_executable(test_server_transcription_worker apps/server/tests/test_transcription_worker.cpp)
    target_include_directories(test_server_transcription_worker PRIVATE
      ${PROJECT_SOURCE_DIR}/apps ${PROJECT_SOURCE_DIR}/core/runtime/include)
    target_link_libraries(test_server_transcription_worker PRIVATE trtmc_server trtmc_media_io nlohmann_json::nlohmann_json)
    target_compile_options(test_server_transcription_worker PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME server_transcription_worker COMMAND test_server_transcription_worker)
    set_tests_properties(server_transcription_worker PROPERTIES LABELS cpu)
    add_executable(test_server_detection_worker apps/server/tests/test_detection_worker.cpp)
    target_include_directories(test_server_detection_worker PRIVATE
      ${PROJECT_SOURCE_DIR}/core/runtime/include ${PROJECT_SOURCE_DIR}/apps)
    target_link_libraries(test_server_detection_worker PRIVATE trtmc_server trtmc_media_io nlohmann_json::nlohmann_json)
    target_compile_options(test_server_detection_worker PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME server_detection_worker COMMAND test_server_detection_worker)
    set_tests_properties(server_detection_worker PROPERTIES LABELS cpu)
    add_executable(test_server_vision_worker apps/server/tests/test_vision_worker.cpp)
    target_include_directories(test_server_vision_worker PRIVATE
      ${PROJECT_SOURCE_DIR}/core/runtime/include ${PROJECT_SOURCE_DIR}/apps)
    target_link_libraries(test_server_vision_worker PRIVATE trtmc_server trtmc_media_io nlohmann_json::nlohmann_json)
    target_compile_options(test_server_vision_worker PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME server_vision_worker COMMAND test_server_vision_worker)
    set_tests_properties(server_vision_worker PROPERTIES LABELS cpu)

    add_executable(test_server_image_worker apps/server/tests/test_image_worker.cpp)
    target_include_directories(test_server_image_worker PRIVATE
      "${PROJECT_SOURCE_DIR}/apps" "${PROJECT_SOURCE_DIR}/apps/cli")
    target_link_libraries(test_server_image_worker PRIVATE trtmc_server trtmc_media_io nlohmann_json::nlohmann_json)
    target_compile_options(test_server_image_worker PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME server_image_worker COMMAND test_server_image_worker)
    set_tests_properties(server_image_worker PROPERTIES LABELS cpu)
    add_executable(test_server_video_worker apps/server/tests/test_video_worker.cpp)
    target_include_directories(test_server_video_worker PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/apps" "${CMAKE_CURRENT_BINARY_DIR}/generated")
    target_link_libraries(test_server_video_worker PRIVATE trtmc_server trtmc_media_io nlohmann_json::nlohmann_json)
    target_compile_options(test_server_video_worker PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME server_video_worker COMMAND test_server_video_worker)
    set_tests_properties(server_video_worker PROPERTIES LABELS cpu)
    add_executable(test_server_image_edit_worker apps/server/tests/test_image_edit_worker.cpp)
    target_include_directories(test_server_image_edit_worker PRIVATE
      ${PROJECT_SOURCE_DIR}/apps ${PROJECT_SOURCE_DIR}/core/runtime/include)
    target_link_libraries(test_server_image_edit_worker PRIVATE trtmc_server trtmc_media_io nlohmann_json::nlohmann_json)
    target_compile_options(test_server_image_edit_worker PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME server_image_edit_worker COMMAND test_server_image_edit_worker)
    set_tests_properties(server_image_edit_worker PROPERTIES LABELS cpu)
  endif()

  add_library(trtmc_test_cli_fixture SHARED apps/cli/tests/test_family_cli.cpp)
  target_compile_definitions(trtmc_test_cli_fixture PRIVATE TRTMC_FAMILY_CLI_FIXTURE)
  target_include_directories(trtmc_test_cli_fixture PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(trtmc_test_cli_fixture PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(trtmc_test_cli_fixture PRIVATE -Wall -Wextra -Wpedantic -Werror)

  add_executable(test_family_cli
    apps/cli/tests/test_family_cli.cpp
    apps/cli/family_cli.cpp
  )
  target_include_directories(test_family_cli PRIVATE
    ${PROJECT_SOURCE_DIR}/apps
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_family_cli PRIVATE nlohmann_json::nlohmann_json ${CMAKE_DL_LIBS})
  target_compile_options(test_family_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_family_cli trtmc_test_cli_fixture)
  add_test(NAME family_cli COMMAND test_family_cli $<TARGET_FILE:trtmc_test_cli_fixture>)
  set_tests_properties(family_cli PROPERTIES LABELS cpu)

  add_executable(test_audio_io apps/cli/tests/test_audio_io.cpp)
  target_include_directories(test_audio_io PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
    ${PROJECT_SOURCE_DIR}/apps
  )
  target_link_libraries(test_audio_io PRIVATE trtmc_media_io)
  target_compile_options(test_audio_io PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME audio_io COMMAND test_audio_io)
  set_tests_properties(audio_io PROPERTIES LABELS "cpu")

  add_executable(test_media_io apps/cli/tests/test_media_io.cpp)
  target_include_directories(test_media_io PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
    ${PROJECT_SOURCE_DIR}/apps
  )
  target_include_directories(test_media_io SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)
  target_link_libraries(test_media_io PRIVATE trtmc_media_io)
  if(JPEG_FOUND)
    target_link_libraries(test_media_io PRIVATE JPEG::JPEG)
    target_compile_definitions(test_media_io PRIVATE TRTMC_HAVE_LIBJPEG=1)
  endif()
  if(TRTMC_REQUIRE_LIBJPEG)
    target_compile_definitions(test_media_io PRIVATE TRTMC_REQUIRE_LIBJPEG=1)
  endif()
  if(UNIX AND NOT APPLE AND _trtmc_jpeg_is_static)
    target_compile_definitions(test_media_io PRIVATE TRTMC_WRAP_MALLOC_TEST=1)
    target_link_options(test_media_io PRIVATE
      -Wl,--wrap=malloc
      -Wl,--wrap=calloc
      -Wl,--wrap=realloc
      -Wl,--wrap=free
    )
  endif()
  target_compile_options(test_media_io PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME media_io COMMAND test_media_io "${PROJECT_SOURCE_DIR}/apps/cli/tests/data/jpeg")
  set_tests_properties(media_io PROPERTIES LABELS "cpu")

  set(_trtmc_test_runtime_root "${CMAKE_BINARY_DIR}/tests/runtime")
  add_library(trtmc_test_backend_fake SHARED core/runtime/tests/fake_backend.cpp)
  target_include_directories(trtmc_test_backend_fake PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(trtmc_test_backend_fake PRIVATE CUDA::cudart)
  set_target_properties(trtmc_test_backend_fake PROPERTIES
    OUTPUT_NAME trtmc_backend_fake
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_test_runtime_root}"
  )

  add_library(trtmc_test_backend_fake_rtx SHARED core/runtime/tests/fake_backend.cpp)
  target_include_directories(trtmc_test_backend_fake_rtx PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(trtmc_test_backend_fake_rtx PRIVATE CUDA::cudart)
  target_compile_definitions(trtmc_test_backend_fake_rtx PRIVATE
    TRTMC_FAKE_BACKEND_NAME="trt_rtx"
  )
  set_target_properties(trtmc_test_backend_fake_rtx PROPERTIES
    OUTPUT_NAME trtmc_backend_trt_rtx
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_test_runtime_root}"
  )

  add_library(trtmc_test_family_fake SHARED core/runtime/tests/fake_family.cpp)
  target_include_directories(trtmc_test_family_fake PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(trtmc_test_family_fake PRIVATE trtmc_core)
  set_target_properties(trtmc_test_family_fake PROPERTIES
    OUTPUT_NAME trtmc_model_fake
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_test_runtime_root}"
    BUILD_RPATH "\$ORIGIN;\$ORIGIN/../.."
  )

  function(_trtmc_add_fake_family_variant target_name family_id out_dir)
    cmake_parse_arguments(ARG "HIDDEN" "" "DEFINES" ${ARGN})
    add_library(${target_name} SHARED core/runtime/tests/fake_family.cpp)
    target_include_directories(${target_name} PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
    target_link_libraries(${target_name} PRIVATE trtmc_core)
    target_compile_definitions(${target_name} PRIVATE
      TRTMC_TEST_FAKE_FAMILY_ID="${family_id}"
      ${ARG_DEFINES}
    )
    if(ARG_HIDDEN)
      set_target_properties(${target_name} PROPERTIES CXX_VISIBILITY_PRESET hidden)
    endif()
    set_target_properties(${target_name} PROPERTIES
      OUTPUT_NAME "trtmc_model_${family_id}"
      LIBRARY_OUTPUT_DIRECTORY "${out_dir}"
      BUILD_RPATH "\$ORIGIN;\$ORIGIN/../..;\$ORIGIN/../../.."
    )
  endfunction()

  _trtmc_add_fake_family_variant(trtmc_test_family_declared_ok declared_ok
    "${_trtmc_test_runtime_root}" HIDDEN
    DEFINES TRTMC_TEST_USE_MACRO_FAMILY_ID="declared_ok"
  )
  _trtmc_add_fake_family_variant(trtmc_test_family_bad_version bad_version
    "${_trtmc_test_runtime_root}"
    DEFINES TRTMC_TEST_DECLARED_VERSION="99.99.99" TRTMC_TEST_DECLARED_FAMILY_ID="bad_version"
  )
  _trtmc_add_fake_family_variant(trtmc_test_family_bad_id bad_id
    "${_trtmc_test_runtime_root}"
    DEFINES TRTMC_TEST_DECLARED_VERSION=TRTMC_RUNTIME_VERSION_STRING TRTMC_TEST_DECLARED_FAMILY_ID="other_family"
  )
  _trtmc_add_fake_family_variant(trtmc_test_family_only_version only_version
    "${_trtmc_test_runtime_root}"
    DEFINES TRTMC_TEST_DECLARED_VERSION=TRTMC_RUNTIME_VERSION_STRING
  )
  set(_trtmc_test_family_extra_targets
    trtmc_test_family_declared_ok
    trtmc_test_family_bad_version
    trtmc_test_family_bad_id
    trtmc_test_family_only_version
  )

  add_executable(test_family_loader core/runtime/tests/test_family_loader.cpp)
  target_include_directories(test_family_loader PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
    ${PROJECT_SOURCE_DIR}/core
  )
  target_link_libraries(test_family_loader PRIVATE trtmc_runtime)
  target_link_libraries(test_family_loader PRIVATE Threads::Threads ${CMAKE_DL_LIBS})
  target_compile_options(test_family_loader PRIVATE -Wall -Wextra -Wpedantic)
  add_custom_target(trtmc_test_default_runtime_root
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      $<TARGET_FILE:trtmc_test_backend_fake>
      $<TARGET_FILE_DIR:trtmc_runtime>
    COMMAND ${CMAKE_COMMAND} -E copy_if_different
      $<TARGET_FILE:trtmc_test_family_fake>
      $<TARGET_FILE_DIR:trtmc_runtime>
    COMMENT "Copying fake runtime DSOs beside libtrtmc_runtime for automatic-root testing"
  )
  add_dependencies(trtmc_test_default_runtime_root
    trtmc_test_backend_fake
    trtmc_test_family_fake
  )
  add_dependencies(test_family_loader
    trtmc_test_backend_fake
    trtmc_test_backend_fake_rtx
    trtmc_test_family_fake
    ${_trtmc_test_family_extra_targets}
    trtmc_test_default_runtime_root
  )
  add_dependencies(test_cli trtmc_test_default_runtime_root)
  add_test(NAME family_loader COMMAND test_family_loader "${_trtmc_test_runtime_root}")
  set_tests_properties(family_loader PROPERTIES LABELS "cpu")

  set(_trtmc_byom_fake_trt_dir "${CMAKE_BINARY_DIR}/tests/byom-fake-trt")
  add_library(trtmc_test_backend_fake_trt SHARED core/runtime/tests/fake_backend.cpp)
  target_include_directories(trtmc_test_backend_fake_trt PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(trtmc_test_backend_fake_trt PRIVATE CUDA::cudart)
  target_compile_definitions(trtmc_test_backend_fake_trt PRIVATE
    TRTMC_FAKE_BACKEND_NAME="trt"
  )
  set_target_properties(trtmc_test_backend_fake_trt PROPERTIES
    OUTPUT_NAME trtmc_backend_trt
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_byom_fake_trt_dir}"
  )
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  add_test(NAME byom_out_of_tree_cpu COMMAND "${Python3_EXECUTABLE}"
    "${PROJECT_SOURCE_DIR}/examples/byom/tests/check_byom_cpu.py"
    --build-dir "${CMAKE_BINARY_DIR}"
    --source-dir "${PROJECT_SOURCE_DIR}"
    --fake-trt-backend $<TARGET_FILE:trtmc_test_backend_fake_trt>
  )
  set_tests_properties(byom_out_of_tree_cpu PROPERTIES LABELS "cpu;e2e")

  add_executable(test_trt_backend_without_cuda core/runtime/tests/test_trt_backend_without_cuda.cpp)
  target_include_directories(test_trt_backend_without_cuda PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_trt_backend_without_cuda SYSTEM PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
  )
  target_link_libraries(test_trt_backend_without_cuda PRIVATE trtmc_backend_trt)
  target_compile_options(test_trt_backend_without_cuda PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME trt_backend_without_cuda COMMAND test_trt_backend_without_cuda)
  set_tests_properties(trt_backend_without_cuda PROPERTIES LABELS cpu)

  set(_trtmc_api_test_runtime_root "${CMAKE_BINARY_DIR}/tests/api-runtime")
  add_library(trtmc_api_test_backend SHARED core/runtime/tests/fake_backend.cpp)
  target_include_directories(trtmc_api_test_backend PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(trtmc_api_test_backend PRIVATE CUDA::cudart)
  set_target_properties(trtmc_api_test_backend PROPERTIES
    OUTPUT_NAME trtmc_backend_fake
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_api_test_runtime_root}"
  )

  add_library(trtmc_api_test_family SHARED core/api/tests/fake_family.cpp)
  target_include_directories(trtmc_api_test_family PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(trtmc_api_test_family PRIVATE trtmc_core)
  set_target_properties(trtmc_api_test_family PROPERTIES
    OUTPUT_NAME trtmc_model_api_fixture
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_api_test_runtime_root}"
    BUILD_RPATH "\$ORIGIN/../.."
  )

  add_library(trtmc_conditional_forecast_fixture SHARED apps/cli/tests/conditional_forecast_family.cpp)
  target_include_directories(trtmc_conditional_forecast_fixture PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(trtmc_conditional_forecast_fixture PRIVATE trtmc_core)
  set_target_properties(trtmc_conditional_forecast_fixture PROPERTIES
    OUTPUT_NAME trtmc_model_conditional_forecast_fixture
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_api_test_runtime_root}"
    BUILD_RPATH "\$ORIGIN/../..")
  add_executable(test_conditional_forecast_cli apps/cli/tests/test_conditional_forecast_cli.cpp)
  target_link_libraries(test_conditional_forecast_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_conditional_forecast_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_conditional_forecast_cli trtmc_api_test_backend trtmc_conditional_forecast_fixture)
  add_test(NAME conditional_forecast_cli COMMAND test_conditional_forecast_cli "${_trtmc_api_test_runtime_root}")

  add_library(trtmc_audio_diffusion_fixture SHARED apps/cli/tests/audio_diffusion_family.cpp)
  target_include_directories(trtmc_audio_diffusion_fixture PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(trtmc_audio_diffusion_fixture PRIVATE trtmc_core)
  set_target_properties(trtmc_audio_diffusion_fixture PROPERTIES
    OUTPUT_NAME trtmc_model_audio_diffusion_fixture
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_api_test_runtime_root}"
    BUILD_RPATH "\$ORIGIN/../..")
  add_executable(test_audio_diffusion_cli apps/cli/tests/test_audio_diffusion_cli.cpp)
  target_link_libraries(test_audio_diffusion_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_audio_diffusion_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_audio_diffusion_cli trtmc_api_test_backend trtmc_audio_diffusion_fixture)
  add_test(NAME audio_diffusion_cli COMMAND test_audio_diffusion_cli "${_trtmc_api_test_runtime_root}")

  add_executable(test_c_api core/api/tests/test_c_api.c)
  target_link_libraries(test_c_api PRIVATE trtmc_c)
  target_compile_options(test_c_api PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_c_api trtmc_api_test_backend trtmc_api_test_family)
  add_test(NAME c_api_e2e COMMAND test_c_api "${_trtmc_api_test_runtime_root}")
  set_tests_properties(c_api_e2e PROPERTIES LABELS "cpu;e2e")

  add_executable(test_cpp_api core/api/tests/test_cpp_api.cpp)
  target_link_libraries(test_cpp_api PRIVATE trtmc_c)
  target_compile_options(test_cpp_api PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_cpp_api
    trtmc_api_test_backend
    trtmc_api_test_family
    trtmc_test_backend_fake
    ${_trtmc_test_family_extra_targets}
  )
  add_test(NAME cpp_api_e2e COMMAND test_cpp_api
    "${_trtmc_api_test_runtime_root}"
    "${_trtmc_test_runtime_root}"
  )
  set_tests_properties(cpp_api_e2e PROPERTIES LABELS "cpu;e2e")

  add_executable(test_sdk_cli apps/cli/tests/test_sdk_cli.cpp)
  target_link_libraries(test_sdk_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_sdk_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_sdk_cli trtmc_api_test_backend trtmc_api_test_family)
  add_test(NAME sdk_cli_e2e COMMAND test_sdk_cli "${_trtmc_api_test_runtime_root}")
  set_tests_properties(sdk_cli_e2e PROPERTIES LABELS "cpu;e2e")

  foreach(_trtmc_fixture IN ITEMS text image image_boxes audio features numeric stream video perception language tracking speech action recurrent structure point_cloud ranking)
    add_library(trtmc_api_test_${_trtmc_fixture}_family SHARED
      core/api/tests/${_trtmc_fixture}_family.cpp
    )
    target_include_directories(trtmc_api_test_${_trtmc_fixture}_family PRIVATE
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_link_libraries(trtmc_api_test_${_trtmc_fixture}_family PRIVATE trtmc_core Threads::Threads)
    set_target_properties(trtmc_api_test_${_trtmc_fixture}_family PROPERTIES
      OUTPUT_NAME trtmc_model_${_trtmc_fixture}_fixture
      LIBRARY_OUTPUT_DIRECTORY "${_trtmc_api_test_runtime_root}"
      BUILD_RPATH "\$ORIGIN/../.."
    )
  endforeach()

  add_executable(test_text_c_api core/api/tests/text_c_test.c)
  add_executable(test_text_cpp_api core/api/tests/text_test.cpp)
  foreach(_trtmc_test IN ITEMS test_text_c_api test_text_cpp_api)
    target_link_libraries(${_trtmc_test} PRIVATE trtmc_c)
    target_compile_options(${_trtmc_test} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_dependencies(${_trtmc_test} trtmc_api_test_backend trtmc_api_test_text_family)
    add_test(NAME ${_trtmc_test} COMMAND ${_trtmc_test} "${_trtmc_api_test_runtime_root}")
    set_tests_properties(${_trtmc_test} PROPERTIES LABELS "cpu;e2e")
  endforeach()

  add_executable(test_image_c_api core/api/tests/test_image_api.c)
  add_executable(test_image_cpp_api core/api/tests/test_image_cpp.cpp)
  foreach(_trtmc_test IN ITEMS test_image_c_api test_image_cpp_api)
    target_link_libraries(${_trtmc_test} PRIVATE trtmc_c)
    target_compile_options(${_trtmc_test} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_dependencies(${_trtmc_test} trtmc_api_test_backend trtmc_api_test_image_family)
    add_test(NAME ${_trtmc_test} COMMAND ${_trtmc_test} "${_trtmc_api_test_runtime_root}")
    set_tests_properties(${_trtmc_test} PROPERTIES LABELS "cpu;e2e")
  endforeach()

  add_dependencies(test_sdk_cli trtmc_api_test_text_family trtmc_api_test_stream_family)

  if(TRTMC_BUILD_SERVER)
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_executable(test_server_sdk_worker apps/server/tests/test_sdk_worker.cpp)
    target_link_libraries(test_server_sdk_worker PRIVATE
      trtmc_server trtmc_media_io trtmc_c nlohmann_json::nlohmann_json)
    target_compile_options(test_server_sdk_worker PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_dependencies(test_server_sdk_worker trtmc-server trtmc_api_test_backend
      trtmc_api_test_family trtmc_api_test_text_family trtmc_api_test_stream_family
      trtmc_api_test_audio_family trtmc_api_test_image_boxes_family)
    add_dependencies(test_server_sdk_worker trtmc_api_test_language_family)
    add_dependencies(test_server_sdk_worker trtmc_api_test_image_family)
    add_dependencies(test_server_sdk_worker trtmc_api_test_video_family)
    add_test(NAME server_sdk_worker
      COMMAND test_server_sdk_worker "${_trtmc_api_test_runtime_root}")
    add_test(NAME server_sdk_worker_process
      COMMAND "${Python3_EXECUTABLE}"
        "${PROJECT_SOURCE_DIR}/apps/server/tests/test_sdk_worker_process.py"
        --binary "$<TARGET_FILE:trtmc-server>"
        --runtime-root "${_trtmc_api_test_runtime_root}")
    set_tests_properties(server_sdk_worker server_sdk_worker_process PROPERTIES LABELS "cpu;e2e")
  endif()

  add_executable(test_sdk_features_cli apps/cli/tests/test_sdk_features_cli.cpp)
  target_link_libraries(test_sdk_features_cli PRIVATE trtmc_cli trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_sdk_features_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_sdk_features_cli trtmc_api_test_backend trtmc_api_test_features_family)
  add_test(NAME sdk_features_cli_e2e
    COMMAND test_sdk_features_cli "${_trtmc_api_test_runtime_root}")
  set_tests_properties(sdk_features_cli_e2e PROPERTIES LABELS "cpu;e2e")

  add_executable(test_sdk_action_cli apps/cli/tests/test_sdk_action_cli.cpp)
  target_link_libraries(test_sdk_action_cli PRIVATE trtmc_cli trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_sdk_action_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_sdk_action_cli trtmc_api_test_backend trtmc_api_test_action_family)
  add_test(NAME sdk_action_cli_e2e COMMAND test_sdk_action_cli "${_trtmc_api_test_runtime_root}")
  set_tests_properties(sdk_action_cli_e2e PROPERTIES LABELS "cpu;e2e")

  add_executable(test_sdk_replay_cli apps/cli/tests/test_sdk_replay_cli.cpp)
  target_link_libraries(test_sdk_replay_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_sdk_replay_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_sdk_replay_cli trtmc_api_test_backend trtmc_api_test_numeric_family)
  add_test(NAME sdk_replay_cli_e2e COMMAND test_sdk_replay_cli "${_trtmc_api_test_runtime_root}")
  set_tests_properties(sdk_replay_cli_e2e PROPERTIES LABELS "cpu;e2e")

  add_executable(test_sdk_audio_cli apps/cli/tests/test_sdk_audio_cli.cpp)
  target_link_libraries(test_sdk_audio_cli PRIVATE trtmc_cli trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_sdk_audio_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_sdk_audio_cli trtmc_api_test_backend trtmc_api_test_audio_family
    trtmc_api_test_speech_family)
  add_test(NAME sdk_audio_cli_e2e COMMAND test_sdk_audio_cli "${_trtmc_api_test_runtime_root}")
  set_tests_properties(sdk_audio_cli_e2e PROPERTIES LABELS "cpu;e2e")

  add_executable(test_sdk_image_cli apps/cli/tests/test_sdk_image_cli.cpp)
  target_link_libraries(test_sdk_image_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_sdk_image_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_sdk_image_cli trtmc_api_test_backend trtmc_api_test_image_family)
  add_test(NAME sdk_image_cli_e2e COMMAND test_sdk_image_cli "${_trtmc_api_test_runtime_root}")
  set_tests_properties(sdk_image_cli_e2e PROPERTIES LABELS "cpu;e2e")

  add_executable(test_sdk_video_cli apps/cli/tests/test_sdk_video_cli.cpp)
  target_link_libraries(test_sdk_video_cli PRIVATE trtmc_cli trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_sdk_video_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_sdk_video_cli trtmc_api_test_backend trtmc_api_test_video_family)
  add_test(NAME sdk_video_cli_e2e COMMAND test_sdk_video_cli "${_trtmc_api_test_runtime_root}")
  set_tests_properties(sdk_video_cli_e2e PROPERTIES LABELS "cpu;e2e")

  add_executable(test_sdk_numeric_cli apps/cli/tests/test_sdk_numeric_cli.cpp)
  target_link_libraries(test_sdk_numeric_cli PRIVATE trtmc_cli trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_sdk_numeric_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_sdk_numeric_cli trtmc_api_test_backend trtmc_api_test_numeric_family)
  add_test(NAME sdk_numeric_cli_e2e COMMAND test_sdk_numeric_cli "${_trtmc_api_test_runtime_root}")
  set_tests_properties(sdk_numeric_cli_e2e PROPERTIES LABELS "cpu;e2e")

  add_executable(test_sdk_perception_cli apps/cli/tests/test_sdk_perception_cli.cpp)
  target_link_libraries(test_sdk_perception_cli PRIVATE trtmc_cli trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_sdk_perception_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_sdk_perception_cli trtmc_api_test_backend trtmc_api_test_perception_family
    trtmc_api_test_tracking_family)
  add_test(NAME sdk_perception_cli_e2e COMMAND test_sdk_perception_cli "${_trtmc_api_test_runtime_root}")
  set_tests_properties(sdk_perception_cli_e2e PROPERTIES LABELS "cpu;e2e")

  add_executable(test_sdk_detection_structure_cli
    apps/cli/tests/test_sdk_detection_structure_cli.cpp)
  target_link_libraries(test_sdk_detection_structure_cli PRIVATE
    trtmc_cli trtmc_c nlohmann_json::nlohmann_json)
  target_compile_options(test_sdk_detection_structure_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_sdk_detection_structure_cli trtmc_api_test_backend
    trtmc_api_test_image_boxes_family trtmc_api_test_structure_family)
  add_test(NAME sdk_detection_structure_cli_e2e COMMAND test_sdk_detection_structure_cli
    "${_trtmc_api_test_runtime_root}")
  set_tests_properties(sdk_detection_structure_cli_e2e PROPERTIES LABELS "cpu;e2e")

  add_library(trtmc_test_video_language_family SHARED apps/cli/tests/video_language_family.cpp)
  target_include_directories(trtmc_test_video_language_family PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(trtmc_test_video_language_family PRIVATE trtmc_core nlohmann_json::nlohmann_json)
  set_target_properties(trtmc_test_video_language_family PROPERTIES
    OUTPUT_NAME trtmc_model_video_language_fixture
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_api_test_runtime_root}")
  add_executable(test_video_language_cli apps/cli/tests/test_video_language_cli.cpp)
  target_link_libraries(test_video_language_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_video_language_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_video_language_cli trtmc_api_test_backend trtmc_test_video_language_family)
  add_test(NAME video_language_cli COMMAND test_video_language_cli "${_trtmc_api_test_runtime_root}")
  set_tests_properties(video_language_cli PROPERTIES LABELS "cpu;e2e")

  add_library(trtmc_test_audio_video_embedding_family SHARED apps/cli/tests/audio_video_embedding_family.cpp)
  target_include_directories(trtmc_test_audio_video_embedding_family PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_link_libraries(trtmc_test_audio_video_embedding_family PRIVATE trtmc_core)
  set_target_properties(trtmc_test_audio_video_embedding_family PROPERTIES
    OUTPUT_NAME trtmc_model_audio_video_embedding_fixture
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_api_test_runtime_root}")
  add_executable(test_audio_video_embedding_cli apps/cli/tests/test_audio_video_embedding_cli.cpp)
  target_link_libraries(test_audio_video_embedding_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_audio_video_embedding_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_audio_video_embedding_cli trtmc_api_test_backend trtmc_test_audio_video_embedding_family)
  add_test(NAME audio_video_embedding_cli COMMAND test_audio_video_embedding_cli "${_trtmc_api_test_runtime_root}")
  set_tests_properties(audio_video_embedding_cli PROPERTIES LABELS "cpu;e2e")

  add_executable(test_sdk_language_cli apps/cli/tests/test_sdk_language_cli.cpp)
  target_link_libraries(test_sdk_language_cli PRIVATE trtmc_cli nlohmann_json::nlohmann_json)
  target_compile_options(test_sdk_language_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_dependencies(test_sdk_language_cli trtmc_api_test_backend trtmc_api_test_language_family)
  add_test(NAME sdk_language_cli_e2e COMMAND test_sdk_language_cli "${_trtmc_api_test_runtime_root}")
  set_tests_properties(sdk_language_cli_e2e PROPERTIES LABELS "cpu;e2e")

  foreach(_trtmc_group IN ITEMS image_boxes audio features numeric stream video perception language tracking speech action recurrent structure point_cloud ranking)
    add_executable(test_${_trtmc_group}_c_api core/api/tests/${_trtmc_group}_c_test.c)
    add_executable(test_${_trtmc_group}_cpp_api core/api/tests/${_trtmc_group}_test.cpp)
    foreach(_trtmc_language IN ITEMS c cpp)
      set(_trtmc_test test_${_trtmc_group}_${_trtmc_language}_api)
      target_link_libraries(${_trtmc_test} PRIVATE trtmc_c Threads::Threads ${CMAKE_DL_LIBS})
      target_compile_options(${_trtmc_test} PRIVATE -Wall -Wextra -Wpedantic -Werror)
      add_dependencies(${_trtmc_test} trtmc_api_test_backend trtmc_api_test_${_trtmc_group}_family)
      add_test(NAME ${_trtmc_test} COMMAND ${_trtmc_test} "${_trtmc_api_test_runtime_root}")
      set_tests_properties(${_trtmc_test} PROPERTIES LABELS "cpu;e2e")
    endforeach()
  endforeach()

  set(_trtmc_control_test_root "${CMAKE_BINARY_DIR}/tests/control-runtime")
  foreach(_trtmc_backend IN ITEMS fake trt_rtx)
    add_library(trtmc_control_test_backend_${_trtmc_backend} SHARED
      core/runtime/tests/fake_backend.cpp
    )
    target_include_directories(trtmc_control_test_backend_${_trtmc_backend} PRIVATE
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_compile_definitions(trtmc_control_test_backend_${_trtmc_backend} PRIVATE
      TRTMC_FAKE_BACKEND_NAME="${_trtmc_backend}"
    )
    target_link_libraries(trtmc_control_test_backend_${_trtmc_backend} PRIVATE CUDA::cudart)
    set_target_properties(trtmc_control_test_backend_${_trtmc_backend} PROPERTIES
      OUTPUT_NAME trtmc_backend_${_trtmc_backend}
      LIBRARY_OUTPUT_DIRECTORY "${_trtmc_control_test_root}"
    )
  endforeach()

  add_library(trtmc_control_test_family SHARED core/api/tests/fake_control_family.cpp)
  target_include_directories(trtmc_control_test_family PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(trtmc_control_test_family PRIVATE trtmc_core)
  set_target_properties(trtmc_control_test_family PROPERTIES
    OUTPUT_NAME trtmc_model_control_fixture
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_control_test_root}"
    BUILD_RPATH "\$ORIGIN/../.."
  )

  add_library(trtmc_control_test_byok SHARED core/api/tests/fake_byok.cpp)
  set_target_properties(trtmc_control_test_byok PROPERTIES
    OUTPUT_NAME trtmc_byok_tvm_ffi
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_control_test_root}"
  )
  add_library(trtmc_control_test_bad_byok SHARED core/runtime/tests/fake_backend.cpp)
  target_include_directories(trtmc_control_test_bad_byok PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(trtmc_control_test_bad_byok PRIVATE CUDA::cudart)
  set_target_properties(trtmc_control_test_bad_byok PROPERTIES
    OUTPUT_NAME trtmc_byok_tvm_ffi
    LIBRARY_OUTPUT_DIRECTORY "${_trtmc_control_test_root}/missing-symbol"
  )

  add_executable(test_control_c_api core/api/tests/test_control_api.c)
  add_executable(test_control_cpp_api core/api/tests/test_control_cpp.cpp)
  foreach(_trtmc_test IN ITEMS test_control_c_api test_control_cpp_api)
    target_link_libraries(${_trtmc_test} PRIVATE trtmc_c ${CMAKE_DL_LIBS})
    target_compile_options(${_trtmc_test} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_dependencies(${_trtmc_test}
      trtmc_control_test_family trtmc_control_test_byok trtmc_control_test_bad_byok
      trtmc_control_test_backend_fake trtmc_control_test_backend_trt_rtx
    )
    add_test(NAME ${_trtmc_test} COMMAND ${_trtmc_test} "${_trtmc_control_test_root}")
    set_tests_properties(${_trtmc_test} PROPERTIES LABELS "cpu;e2e")
  endforeach()

  add_executable(test_trt_module_dynamic_input
    core/runtime/tests/test_trt_module_dynamic_input.cpp
  )
  target_include_directories(test_trt_module_dynamic_input PRIVATE
    ${PROJECT_SOURCE_DIR}/core/runtime/include
    ${PROJECT_SOURCE_DIR}/core
  )
  target_include_directories(test_trt_module_dynamic_input SYSTEM PRIVATE
    ${TRTMC_TRT_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
  )
  target_link_libraries(test_trt_module_dynamic_input PRIVATE
    trtmc_backend_trt
    trtmc_core
    ${TRTMC_TRT_LIBRARY}
    CUDA::cudart
  )
  target_compile_options(test_trt_module_dynamic_input PRIVATE -Wall -Wextra -Wpedantic)
  target_link_libraries(test_trt_module_dynamic_input PRIVATE ${CMAKE_DL_LIBS})
  target_link_options(test_trt_module_dynamic_input PRIVATE
    "-Wl,--export-dynamic-symbol=cudaMemcpy"
    "-Wl,--export-dynamic-symbol=cudaMemcpyAsync"
    "-Wl,--export-dynamic-symbol=cudaStreamSynchronize"
  )
  add_test(NAME trt_module_dynamic_input COMMAND test_trt_module_dynamic_input)
  set_tests_properties(trt_module_dynamic_input PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)

  if(TRTMC_BUILD_EXAMPLES)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    add_executable(trtmc_example_audio_streaming examples/audio_streaming/main.cpp)
    target_link_libraries(trtmc_example_audio_streaming PRIVATE trtmc_c trtmc_runtime)
    target_compile_options(trtmc_example_audio_streaming PRIVATE -Wall -Wextra -Wpedantic)
    add_dependencies(trtmc_example_audio_streaming trtmc_api_test_backend trtmc_api_test_speech_family)
    add_test(NAME example_audio_streaming_sdk COMMAND "${Python3_EXECUTABLE}"
      "${PROJECT_SOURCE_DIR}/examples/audio_streaming/check_sdk_audio_streaming.py"
      --binary $<TARGET_FILE:trtmc_example_audio_streaming>
      --runtime-root "${_trtmc_api_test_runtime_root}"
      --sdk-library $<TARGET_FILE:trtmc_c>)
    set_tests_properties(example_audio_streaming_sdk PROPERTIES LABELS "cpu;e2e")

    add_executable(trtmc_example_recorded_control examples/models/lerobot_act/recorded_control/main.cpp)
    target_include_directories(trtmc_example_recorded_control SYSTEM PRIVATE ${PROJECT_SOURCE_DIR}/third_party/stb)
    target_link_libraries(trtmc_example_recorded_control PRIVATE trtmc_c trtmc_runtime)
    target_compile_options(trtmc_example_recorded_control PRIVATE -Wall -Wextra -Wpedantic)
    add_dependencies(trtmc_example_recorded_control trtmc_api_test_backend trtmc_api_test_action_family)
    add_test(NAME example_recorded_control_sdk COMMAND "${Python3_EXECUTABLE}"
      "${PROJECT_SOURCE_DIR}/examples/models/lerobot_act/recorded_control/check_sdk_recorded_control.py"
      --binary $<TARGET_FILE:trtmc_example_recorded_control>
      --runtime-root "${_trtmc_api_test_runtime_root}")
    set_tests_properties(example_recorded_control_sdk PROPERTIES LABELS "cpu;e2e")

    add_executable(trtmc_example_preprocessed examples/models/foundationpose/preprocessed_refinement/main.cpp)
    target_link_libraries(trtmc_example_preprocessed PRIVATE trtmc_c trtmc_runtime)
    target_compile_options(trtmc_example_preprocessed PRIVATE -Wall -Wextra -Wpedantic)
    add_dependencies(trtmc_example_preprocessed trtmc_api_test_backend trtmc_api_test_perception_family)
    add_test(NAME example_preprocessed_sdk COMMAND "${Python3_EXECUTABLE}"
      "${PROJECT_SOURCE_DIR}/examples/models/foundationpose/preprocessed_refinement/check_sdk_preprocessed.py"
      --binary $<TARGET_FILE:trtmc_example_preprocessed>
      --runtime-root "${_trtmc_api_test_runtime_root}"
      --sdk-library $<TARGET_FILE:trtmc_c>)
    set_tests_properties(example_preprocessed_sdk PROPERTIES LABELS "cpu;e2e")

    add_executable(test_voicechat_sdk_io examples/models/nemotron_voicechat/full_duplex/test_sdk_session_io.cpp)
    target_link_libraries(test_voicechat_sdk_io PRIVATE trtmc_c Threads::Threads)
    target_compile_options(test_voicechat_sdk_io PRIVATE -Wall -Wextra -Wpedantic)
    add_dependencies(test_voicechat_sdk_io trtmc_api_test_backend trtmc_api_test_speech_family)
    add_test(NAME voicechat_sdk_io COMMAND test_voicechat_sdk_io "${_trtmc_api_test_runtime_root}")
    set_tests_properties(voicechat_sdk_io PROPERTIES LABELS "cpu;e2e")

    add_executable(test_audio_observation apps/benchmark/tests/native/test_audio_observation.cpp)
    target_include_directories(test_audio_observation PRIVATE
      ${PROJECT_SOURCE_DIR}/apps/benchmark/native
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_link_libraries(test_audio_observation PRIVATE nlohmann_json::nlohmann_json)
    target_compile_options(test_audio_observation PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME audio_observation COMMAND test_audio_observation)
    set_tests_properties(audio_observation PROPERTIES LABELS "cpu")

    add_executable(test_dataset_answer apps/benchmark/tests/native/test_dataset_answer.cpp)
    target_include_directories(test_dataset_answer PRIVATE
      ${PROJECT_SOURCE_DIR}/apps/benchmark/native
    )
    target_compile_options(test_dataset_answer PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME dataset_answer COMMAND test_dataset_answer)

    add_executable(test_text_generation_config
      apps/benchmark/tests/native/test_text_generation_config.cpp)
    target_include_directories(test_text_generation_config PRIVATE
      ${PROJECT_SOURCE_DIR}/apps/benchmark/native
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_link_libraries(test_text_generation_config PRIVATE nlohmann_json::nlohmann_json)
    target_compile_options(test_text_generation_config PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME text_generation_config COMMAND test_text_generation_config)
    set_tests_properties(text_generation_config PROPERTIES LABELS "cpu")

    add_library(trtmc_dataset_test_family SHARED apps/benchmark/tests/native/dataset_family.cpp)
    target_include_directories(trtmc_dataset_test_family PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
    target_link_libraries(trtmc_dataset_test_family PRIVATE trtmc_core nlohmann_json::nlohmann_json)
    set_target_properties(trtmc_dataset_test_family PROPERTIES
      OUTPUT_NAME trtmc_model_dataset_fixture
      LIBRARY_OUTPUT_DIRECTORY "${_trtmc_api_test_runtime_root}"
      BUILD_RPATH "\$ORIGIN/../.."
    )
    add_executable(test_dataset_benchmark_e2e apps/benchmark/tests/native/test_dataset_benchmark_e2e.cpp)
    target_link_libraries(test_dataset_benchmark_e2e PRIVATE nlohmann_json::nlohmann_json)
    target_compile_options(test_dataset_benchmark_e2e PRIVATE -Wall -Wextra -Wpedantic)
    add_dependencies(test_dataset_benchmark_e2e trtmc_dataset_benchmark mtp_batch_runner
      trtmc_api_test_backend trtmc_api_test_family trtmc_dataset_test_family)
    add_test(NAME dataset_benchmark_e2e COMMAND test_dataset_benchmark_e2e
      $<TARGET_FILE:trtmc_dataset_benchmark> "${_trtmc_api_test_runtime_root}"
      $<TARGET_FILE:mtp_batch_runner>)
    set_tests_properties(dataset_benchmark_e2e PROPERTIES LABELS "cpu;e2e")

    add_executable(test_benchmark_worker_e2e
      apps/benchmark/tests/native/test_benchmark_worker_e2e.cpp
    )
    target_link_libraries(test_benchmark_worker_e2e PRIVATE nlohmann_json::nlohmann_json)
    target_compile_options(test_benchmark_worker_e2e PRIVATE -Wall -Wextra -Wpedantic)
    add_dependencies(test_benchmark_worker_e2e
      trtmc_benchmark_worker
      trtmc_test_backend_fake
      trtmc_test_family_fake
      trtmc_api_test_family
      trtmc_api_test_backend
      trtmc_api_test_text_family
      trtmc_api_test_language_family
      trtmc_api_test_numeric_family
      trtmc_api_test_ranking_family
      trtmc_dataset_test_family
    )
    add_test(NAME benchmark_worker_e2e
      COMMAND test_benchmark_worker_e2e
        $<TARGET_FILE:trtmc_benchmark_worker>
        "${_trtmc_test_runtime_root}"
        "${_trtmc_api_test_runtime_root}"
    )
    set_tests_properties(benchmark_worker_e2e PROPERTIES LABELS "cpu;e2e")

    add_executable(test_benchmark_audio_e2e apps/benchmark/tests/native/test_benchmark_audio_e2e.cpp)
    target_include_directories(test_benchmark_audio_e2e PRIVATE
      ${PROJECT_SOURCE_DIR}/apps ${PROJECT_SOURCE_DIR}/core/runtime/include)
    target_link_libraries(test_benchmark_audio_e2e PRIVATE trtmc_media_io nlohmann_json::nlohmann_json)
    target_compile_options(test_benchmark_audio_e2e PRIVATE -Wall -Wextra -Wpedantic)
    add_dependencies(test_benchmark_audio_e2e trtmc_benchmark_worker trtmc_api_test_backend
      trtmc_api_test_audio_family trtmc_api_test_speech_family)
    add_test(NAME benchmark_audio_e2e COMMAND test_benchmark_audio_e2e
      $<TARGET_FILE:trtmc_benchmark_worker> "${_trtmc_api_test_runtime_root}")
    set_tests_properties(benchmark_audio_e2e PROPERTIES LABELS "cpu;e2e")

    add_executable(test_benchmark_remaining_e2e apps/benchmark/tests/native/test_benchmark_remaining_e2e.cpp)
    target_include_directories(test_benchmark_remaining_e2e PRIVATE
      ${PROJECT_SOURCE_DIR}/apps ${PROJECT_SOURCE_DIR}/core/runtime/include)
    target_link_libraries(test_benchmark_remaining_e2e PRIVATE trtmc_media_io nlohmann_json::nlohmann_json)
    target_compile_options(test_benchmark_remaining_e2e PRIVATE -Wall -Wextra -Wpedantic)
    add_dependencies(test_benchmark_remaining_e2e trtmc_benchmark_worker trtmc_api_test_backend
      trtmc_api_test_perception_family trtmc_api_test_features_family trtmc_api_test_image_family
      trtmc_api_test_video_family trtmc_api_test_action_family
      trtmc_api_test_image_boxes_family trtmc_api_test_structure_family
      trtmc_api_test_tracking_family trtmc_api_test_point_cloud_family trtmc_audio_diffusion_fixture
      trtmc_conditional_forecast_fixture trtmc_test_audio_video_embedding_family)
    add_test(NAME benchmark_remaining_e2e COMMAND test_benchmark_remaining_e2e
      $<TARGET_FILE:trtmc_benchmark_worker> "${_trtmc_api_test_runtime_root}")
    set_tests_properties(benchmark_remaining_e2e PROPERTIES LABELS "cpu;e2e")
  endif()
endif()

if(TRTMC_BUILD_TESTS AND TRTMC_HAS_TVM_FFI)
  add_executable(test_byok_shape_spec core/runtime/tests/test_byok_shape_spec.cpp)
  target_compile_definitions(test_byok_shape_spec PRIVATE
    TRTMC_HAS_TRT=1 TRTMC_HAS_TVM_FFI=1)
  target_include_directories(test_byok_shape_spec SYSTEM PRIVATE
    ${TRTMC_TRT_INCLUDE_DIR}
    ${CUDAToolkit_INCLUDE_DIRS}
    ${TRTMC_TVM_FFI_INCLUDE_DIR}
  )
  target_link_libraries(test_byok_shape_spec PRIVATE
    trtmc_byok_tvm_ffi
    ${TRTMC_TRT_LIBRARY}
    ${TRTMC_TVM_FFI_LIBRARY}
  )
  target_compile_options(test_byok_shape_spec PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME byok_shape_spec COMMAND test_byok_shape_spec)
endif()

if(TRTMC_BUILD_EXAMPLES AND TRTMC_HAS_TVM_FFI)
  add_library(trtmc_byok_identity_copy SHARED
    examples/byok/identity_copy_kernel.cpp
  )
  target_include_directories(trtmc_byok_identity_copy SYSTEM PRIVATE
    ${CUDAToolkit_INCLUDE_DIRS}
    ${TRTMC_TVM_FFI_INCLUDE_DIR}
  )
  target_link_libraries(trtmc_byok_identity_copy PRIVATE
    CUDA::cudart
    ${TRTMC_TVM_FFI_LIBRARY}
  )
  set_target_properties(trtmc_byok_identity_copy PROPERTIES
    PREFIX ""
    OUTPUT_NAME identity_copy_kernel
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/examples/byok"
  )

  if(TRTMC_BUILD_TESTS)
    add_executable(test_byok_tvm_ffi examples/byok/test_tvm_ffi_plugin.cpp)
    target_include_directories(test_byok_tvm_ffi PRIVATE
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_include_directories(test_byok_tvm_ffi SYSTEM PRIVATE
      ${TRTMC_TRT_INCLUDE_DIR}
      ${CUDAToolkit_INCLUDE_DIRS}
      ${TRTMC_TVM_FFI_INCLUDE_DIR}
    )
    target_link_libraries(test_byok_tvm_ffi PRIVATE
      trtmc_byok_tvm_ffi
      ${TRTMC_TRT_LIBRARY}
      CUDA::cudart
      ${TRTMC_TVM_FFI_LIBRARY}
    )
    target_compile_definitions(test_byok_tvm_ffi PRIVATE
      TRTMC_HAS_TRT=1
      TRTMC_HAS_TVM_FFI=1
    )
    target_compile_options(test_byok_tvm_ffi PRIVATE -Wall -Wextra -Wpedantic)
    add_dependencies(test_byok_tvm_ffi trtmc_byok_identity_copy)
    add_test(NAME byok_tvm_ffi
      COMMAND test_byok_tvm_ffi $<TARGET_FILE:trtmc_byok_identity_copy>
    )
    set_tests_properties(byok_tvm_ffi PROPERTIES SKIP_RETURN_CODE 77 LABELS gpu)
  endif()
endif()

include(CMakePackageConfigHelpers)

install(TARGETS trtmc_core trtmc_runtime
  EXPORT trtmcRuntimeTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(TARGETS trtmc_backend_trt
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime
)
if(TARGET trtmc_backend_rtx)
  install(TARGETS trtmc_backend_rtx
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime
  )
endif()
if(TRTMC_HAS_TVM_FFI)
  install(TARGETS trtmc_byok_tvm_ffi
    EXPORT trtmcRuntimeTargets
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT runtime
  )
endif()
install(TARGETS trtmc
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
if(TARGET trtmc-server)
  install(TARGETS trtmc-server
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  )
endif()
if(TRTMC_BUILD_EXAMPLES)
  install(TARGETS trtmc_benchmark_worker trtmc_dataset_benchmark
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  )
endif()
if(_trtmc_jpeg_is_static)
  install(FILES apps/cli/NOTICE
    DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/trtmc"
    RENAME NOTICE.libjpeg-turbo
  )
endif()
install(DIRECTORY core/runtime/include/
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT runtime
)

configure_package_config_file(
  "${PROJECT_SOURCE_DIR}/cmake/trtmcConfig.cmake.in"
  "${PROJECT_BINARY_DIR}/trtmcConfig.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_DATADIR}/cmake/trtmc
)
write_basic_package_version_file(
  "${PROJECT_BINARY_DIR}/trtmcConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY ExactVersion
)
install(EXPORT trtmcRuntimeTargets
  FILE trtmcRuntimeTargets.cmake
  NAMESPACE trtmc::
  DESTINATION ${CMAKE_INSTALL_DATADIR}/cmake/trtmc
  COMPONENT runtime
)
install(TARGETS trtmc_c
  EXPORT trtmcTargets
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT sdk
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR} COMPONENT sdk NAMELINK_COMPONENT sdk
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR} COMPONENT sdk
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(DIRECTORY core/api/include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR} COMPONENT sdk)
install(FILES core/runtime/include/trtmc/runtime/span.h
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}/trtmc/runtime COMPONENT sdk
)
install(EXPORT trtmcTargets
  FILE trtmcTargets.cmake
  NAMESPACE trtmc::
  DESTINATION ${CMAKE_INSTALL_DATADIR}/cmake/trtmc
  COMPONENT sdk
)
install(FILES
  "${PROJECT_BINARY_DIR}/trtmcConfig.cmake"
  "${PROJECT_BINARY_DIR}/trtmcConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_DATADIR}/cmake/trtmc
  COMPONENT sdk
)
