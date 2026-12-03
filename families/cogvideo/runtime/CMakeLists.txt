# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_cogvideo SHARED
  pipeline.cpp
  plugin.cpp
  runtime_config.cpp
  scheduler.cpp
  t5_tokenizer.cpp
  torch_random.cpp
)

# Host scheduler and RNG mirror reference float rounding; disable FMA contraction.
set_source_files_properties(scheduler.cpp torch_random.cpp PROPERTIES
  COMPILE_OPTIONS "-ffp-contract=off"
)

target_include_directories(trtmc_model_cogvideo
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_cogvideo SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_cogvideo PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
)
target_compile_options(trtmc_model_cogvideo PRIVATE
  -Wall -Wextra -Wpedantic
)
set_target_properties(trtmc_model_cogvideo PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_cogvideo
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/cogvideo
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_cogvideo_host
    ${PROJECT_SOURCE_DIR}/families/cogvideo/tests/cpp/test_cogvideo_host.cpp
    runtime_config.cpp
    scheduler.cpp
    t5_tokenizer.cpp
    torch_random.cpp
  )
  target_include_directories(test_cogvideo_host PRIVATE
    ${PROJECT_SOURCE_DIR}
  )
  target_link_libraries(test_cogvideo_host PRIVATE
    nlohmann_json::nlohmann_json
  )
  target_compile_options(test_cogvideo_host PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  set_target_properties(test_cogvideo_host PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME cogvideo_host COMMAND test_cogvideo_host)
  set_tests_properties(cogvideo_host PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_cogvideo_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/cogvideo/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_cogvideo_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_cogvideo_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_cogvideo_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_cogvideo_host
    test_cogvideo_sdk_c
    test_cogvideo_sdk_cpp
  )
endif()
