# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_mobilenet_v1 SHARED
  image_preprocess.cpp
  pipeline.cpp
  plugin.cpp
)

# Match Pillow's separately rounded operations on x86 and aarch64.
set_source_files_properties(image_preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

target_include_directories(trtmc_model_mobilenet_v1
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_mobilenet_v1 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_mobilenet_v1 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_mobilenet_v1 PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_mobilenet_v1 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_mobilenet_v1
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${PROJECT_SOURCE_DIR}/families/mobilenet_v1/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/mobilenet_v1
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_mobilenet_v1_image_preprocess
    ${PROJECT_SOURCE_DIR}/families/mobilenet_v1/tests/cpp/test_image_preprocess.cpp
  )
  target_include_directories(test_mobilenet_v1_image_preprocess PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_mobilenet_v1_image_preprocess PRIVATE
    trtmc_model_mobilenet_v1
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_mobilenet_v1_image_preprocess PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  add_test(
    NAME mobilenet_v1_image_preprocess
    COMMAND test_mobilenet_v1_image_preprocess
  )
  set_tests_properties(mobilenet_v1_image_preprocess PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_mobilenet_v1_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/mobilenet_v1/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_mobilenet_v1_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_mobilenet_v1_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_mobilenet_v1_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_mobilenet_v1_image_preprocess
    test_mobilenet_v1_sdk_c test_mobilenet_v1_sdk_cpp
  )
endif()
