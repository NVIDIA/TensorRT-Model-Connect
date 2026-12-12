# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_ijepa SHARED
  image_preprocess.cpp
  pipeline.cpp
  plugin.cpp
)

# Match Pillow's separately rounded operations on x86 and aarch64.
set_source_files_properties(image_preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

target_include_directories(trtmc_model_ijepa
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_ijepa SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_ijepa PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_ijepa PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_ijepa PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_ijepa
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(FILES ${PROJECT_SOURCE_DIR}/families/ijepa/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/ijepa
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_ijepa_image_preprocess
    ${PROJECT_SOURCE_DIR}/families/ijepa/tests/cpp/test_image_preprocess.cpp
  )
  target_include_directories(test_ijepa_image_preprocess PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_ijepa_image_preprocess PRIVATE
    trtmc_model_ijepa
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_ijepa_image_preprocess PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  set_target_properties(test_ijepa_image_preprocess PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(
    NAME ijepa_image_preprocess
    COMMAND test_ijepa_image_preprocess
  )
  set_tests_properties(ijepa_image_preprocess PROPERTIES LABELS "cpu")

  add_executable(test_ijepa_pipeline
    ${PROJECT_SOURCE_DIR}/families/ijepa/tests/cpp/test_pipeline.cpp
  )
  target_include_directories(test_ijepa_pipeline PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_ijepa_pipeline SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_ijepa_pipeline PRIVATE
    trtmc_model_ijepa
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_ijepa_pipeline PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  set_target_properties(test_ijepa_pipeline PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(
    NAME ijepa_pipeline
    COMMAND test_ijepa_pipeline
  )
  set_tests_properties(ijepa_pipeline PROPERTIES LABELS "cpu")

  add_executable(test_ijepa_sdk_c
    ${PROJECT_SOURCE_DIR}/families/ijepa/tests/sdk_consumer.c
  )
  target_link_libraries(test_ijepa_sdk_c PRIVATE trtmc_c m)
  target_compile_options(test_ijepa_sdk_c PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_ijepa_sdk_c PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_executable(test_ijepa_sdk_cpp
    ${PROJECT_SOURCE_DIR}/families/ijepa/tests/sdk_consumer.cpp
  )
  target_link_libraries(test_ijepa_sdk_cpp PRIVATE trtmc_c)
  target_compile_options(test_ijepa_sdk_cpp PRIVATE -Wall -Wextra -Wpedantic -Werror)
  set_target_properties(test_ijepa_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
endif()
