# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_edgetam_video SHARED
  image_ops.cpp
  pipeline.cpp
  plugin.cpp
)

target_include_directories(trtmc_model_edgetam_video
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_edgetam_video SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_edgetam_video PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_edgetam_video PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic;-ffp-contract=off>"
)
set_target_properties(trtmc_model_edgetam_video PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_edgetam_video
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${PROJECT_SOURCE_DIR}/families/edgetam_video/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/edgetam_video
)

add_library(trtmc_cli_edgetam_video SHARED
  cli.cpp
)
target_include_directories(trtmc_cli_edgetam_video PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_link_libraries(trtmc_cli_edgetam_video PRIVATE
  trtmc_c
  nlohmann_json::nlohmann_json
)
target_compile_options(trtmc_cli_edgetam_video PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_cli_edgetam_video PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_cli_edgetam_video
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(edgetam_video_image_ops_tool
    ${PROJECT_SOURCE_DIR}/families/edgetam_video/tests/cpp/image_ops_tool.cpp
    image_ops.cpp
  )
  target_include_directories(edgetam_video_image_ops_tool PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_compile_options(edgetam_video_image_ops_tool PRIVATE
    -Wall -Wextra -Wpedantic -Werror -ffp-contract=off
  )
  set_target_properties(edgetam_video_image_ops_tool PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  add_executable(test_edgetam_video_cli
    ${PROJECT_SOURCE_DIR}/families/edgetam_video/tests/cpp/test_cli.cpp
    cli.cpp
  )
  target_include_directories(test_edgetam_video_cli PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_edgetam_video_cli PRIVATE
    trtmc_c
    nlohmann_json::nlohmann_json
  )
  target_compile_options(test_edgetam_video_cli PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME edgetam_video_cli COMMAND test_edgetam_video_cli)
  set_tests_properties(edgetam_video_cli PROPERTIES LABELS "cpu")

  add_executable(test_edgetam_video_runtime
    ${PROJECT_SOURCE_DIR}/families/edgetam_video/tests/cpp/test_runtime.cpp
  )
  target_include_directories(test_edgetam_video_runtime PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_edgetam_video_runtime SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_edgetam_video_runtime PRIVATE
    trtmc_model_edgetam_video
    trtmc_core
    nlohmann_json::nlohmann_json
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_edgetam_video_runtime PRIVATE
    -Wall -Wextra -Wpedantic -Werror -ffp-contract=off
  )
  add_test(NAME edgetam_video_runtime COMMAND test_edgetam_video_runtime)
  set_tests_properties(edgetam_video_runtime PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_edgetam_video_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/edgetam_video/tests/sdk_consumer.${_language}
    )
    target_include_directories(test_edgetam_video_sdk_${_language} PRIVATE
      ${PROJECT_SOURCE_DIR}
    )
    target_link_libraries(test_edgetam_video_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_edgetam_video_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_edgetam_video_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()

  add_dependencies(test_edgetam_video_runtime
    edgetam_video_image_ops_tool
    test_edgetam_video_sdk_c
    test_edgetam_video_sdk_cpp
  )
endif()
