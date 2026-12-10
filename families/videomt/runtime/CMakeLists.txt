# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# Keep explicit float32 rounding consistent across compilers and optimization flags.
set_source_files_properties(image_ops.cpp PROPERTIES
  COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang,AppleClang>:-ffp-contract=off>"
)

add_library(trtmc_model_videomt SHARED
  image_ops.cpp
  pipeline.cpp
  plugin.cpp
)
target_include_directories(trtmc_model_videomt PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_videomt SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_videomt PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_videomt PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_videomt PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_videomt
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
# The library carries image-resampling code adapted from PyTorch / Pillow; ship its notice.
install(FILES ${PROJECT_SOURCE_DIR}/families/videomt/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/videomt
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_videomt_task_contract
    ${PROJECT_SOURCE_DIR}/families/videomt/tests/cpp/test_task_contract.cpp
    image_ops.cpp
    pipeline.cpp
  )
  add_executable(videomt_image_ops_tool
    ${PROJECT_SOURCE_DIR}/families/videomt/tests/cpp/image_ops_tool.cpp
    image_ops.cpp
  )
  foreach(_target IN ITEMS test_videomt_task_contract videomt_image_ops_tool)
    target_include_directories(${_target} PRIVATE
      ${PROJECT_SOURCE_DIR}
      ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_include_directories(${_target} SYSTEM PRIVATE
      ${TRTMC_CUDA_INCLUDE_DIR}
    )
    target_link_libraries(${_target} PRIVATE trtmc_core ${TRTMC_CUDART_LIBRARY})
    target_compile_options(${_target} PRIVATE -Wall -Wextra -Wpedantic -Werror)
  endforeach()
  target_link_libraries(test_videomt_task_contract PRIVATE nlohmann_json::nlohmann_json)
  set_target_properties(videomt_image_ops_tool PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME videomt_task_contract COMMAND test_videomt_task_contract)
  set_tests_properties(videomt_task_contract PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_videomt_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/videomt/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_videomt_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_videomt_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_videomt_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_videomt_task_contract
    videomt_image_ops_tool test_videomt_sdk_c test_videomt_sdk_cpp
  )
endif()
