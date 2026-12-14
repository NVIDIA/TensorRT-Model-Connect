# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_deit SHARED
  image_preprocess.cpp
  pipeline.cpp
  plugin.cpp
)

target_include_directories(trtmc_model_deit
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_deit SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_deit PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
# Keep Pillow's coefficient rounding independent of host FMA contraction.
set_source_files_properties(image_preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_compile_options(trtmc_model_deit PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_deit PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_deit
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(FILES ${PROJECT_SOURCE_DIR}/families/deit/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/deit
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_deit_image_preprocess
    ${PROJECT_SOURCE_DIR}/families/deit/tests/cpp/test_image_preprocess.cpp
  )
  target_include_directories(test_deit_image_preprocess PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_deit_image_preprocess PRIVATE
    trtmc_model_deit
  )
  target_compile_options(test_deit_image_preprocess PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(
    NAME deit_image_preprocess
    COMMAND test_deit_image_preprocess
  )
  # Count libc rounding calls in a separate source-level test. The linker
  # cannot wrap calls already bound inside the family shared library.
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU"
      AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
    include(CheckLinkerFlag)
    check_linker_flag(CXX "-Wl,--wrap=lroundf" TRTMC_DEIT_CAN_WRAP_LROUNDF)
    if(TRTMC_DEIT_CAN_WRAP_LROUNDF)
      add_executable(test_deit_resize_work
        image_preprocess.cpp
        ${PROJECT_SOURCE_DIR}/families/deit/tests/cpp/test_resize_work.cpp
      )
      target_include_directories(test_deit_resize_work PRIVATE ${PROJECT_SOURCE_DIR})
      target_compile_options(test_deit_resize_work PRIVATE
        -Wall -Wextra -Wpedantic -fno-builtin-lroundf
      )
      target_link_options(test_deit_resize_work PRIVATE "-Wl,--wrap=lroundf")
      target_link_libraries(test_deit_resize_work PRIVATE m)
      add_test(NAME deit_resize_work COMMAND test_deit_resize_work)
    endif()
  endif()
endif()
