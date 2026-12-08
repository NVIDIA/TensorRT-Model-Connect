# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_convnextv2 SHARED
  image_preprocess.cpp
  pipeline.cpp
  plugin.cpp
)

# Match Pillow's separately rounded polynomial operations on x86 and aarch64.
set_source_files_properties(image_preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

target_include_directories(trtmc_model_convnextv2
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_convnextv2 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_convnextv2 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_convnextv2 PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_convnextv2 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_convnextv2
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(FILES ${PROJECT_SOURCE_DIR}/families/convnextv2/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/convnextv2
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_convnextv2_image_preprocess
    ${PROJECT_SOURCE_DIR}/families/convnextv2/tests/cpp/test_image_preprocess.cpp
  )
  target_include_directories(test_convnextv2_image_preprocess PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_convnextv2_image_preprocess PRIVATE
    trtmc_model_convnextv2
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_convnextv2_image_preprocess PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  add_test(
    NAME convnextv2_image_preprocess
    COMMAND test_convnextv2_image_preprocess
  )
  set_tests_properties(convnextv2_image_preprocess PROPERTIES LABELS "cpu")
endif()
