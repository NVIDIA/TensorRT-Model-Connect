# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_focalnet SHARED
  config.cpp
  image_preprocess.cpp
  pipeline.cpp
  plugin.cpp
)

# Match Pillow's separately rounded filter operations on x86 and aarch64.
set_source_files_properties(image_preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")

target_include_directories(trtmc_model_focalnet
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_focalnet SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_focalnet PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_focalnet PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_focalnet PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_focalnet
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

install(FILES ${PROJECT_SOURCE_DIR}/families/focalnet/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/focalnet
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_focalnet_image_preprocess
    ${PROJECT_SOURCE_DIR}/families/focalnet/tests/cpp/test_image_preprocess.cpp
  )
  target_include_directories(test_focalnet_image_preprocess PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_focalnet_image_preprocess PRIVATE
    trtmc_model_focalnet
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_focalnet_image_preprocess PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  add_test(
    NAME focalnet_image_preprocess
    COMMAND test_focalnet_image_preprocess
  )
  set_tests_properties(focalnet_image_preprocess PROPERTIES LABELS "cpu")

  add_executable(test_focalnet_runtime_config
    ${PROJECT_SOURCE_DIR}/families/focalnet/tests/cpp/test_runtime_config.cpp
  )
  target_include_directories(test_focalnet_runtime_config PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_focalnet_runtime_config PRIVATE
    trtmc_model_focalnet nlohmann_json::nlohmann_json
  )
  target_compile_options(test_focalnet_runtime_config PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  add_test(NAME focalnet_runtime_config COMMAND test_focalnet_runtime_config)
  set_tests_properties(focalnet_runtime_config PROPERTIES LABELS "cpu")
endif()
