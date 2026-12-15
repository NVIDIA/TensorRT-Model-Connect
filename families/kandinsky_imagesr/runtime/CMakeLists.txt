# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_kandinsky_imagesr SHARED
  config.cpp
  pipeline.cpp
  plugin.cpp
  tiling.cpp
)

set_source_files_properties(
  tiling.cpp
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
)

target_include_directories(trtmc_model_kandinsky_imagesr
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_kandinsky_imagesr SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_kandinsky_imagesr PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_kandinsky_imagesr PRIVATE
  -Wall -Wextra -Wpedantic
)
set_target_properties(trtmc_model_kandinsky_imagesr PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_kandinsky_imagesr
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${PROJECT_SOURCE_DIR}/families/kandinsky_imagesr/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/kandinsky_imagesr
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_kandinsky_imagesr_host
    ${PROJECT_SOURCE_DIR}/families/kandinsky_imagesr/tests/cpp/test_kandinsky_imagesr_host.cpp
    config.cpp
    tiling.cpp
  )
  target_include_directories(test_kandinsky_imagesr_host PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_kandinsky_imagesr_host PRIVATE
    nlohmann_json::nlohmann_json
  )
  target_compile_options(test_kandinsky_imagesr_host PRIVATE
    -Wall -Wextra -Wpedantic -Werror -ffp-contract=off
  )
  set_target_properties(test_kandinsky_imagesr_host PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME kandinsky_imagesr_host COMMAND test_kandinsky_imagesr_host)
  set_tests_properties(kandinsky_imagesr_host PROPERTIES LABELS "cpu")

  add_executable(test_kandinsky_imagesr_sdk_cpp
    ${PROJECT_SOURCE_DIR}/families/kandinsky_imagesr/tests/sdk_consumer.cpp
  )
  target_link_libraries(test_kandinsky_imagesr_sdk_cpp PRIVATE trtmc_c)
  target_compile_options(test_kandinsky_imagesr_sdk_cpp PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  set_target_properties(test_kandinsky_imagesr_sdk_cpp PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_dependencies(test_kandinsky_imagesr_host test_kandinsky_imagesr_sdk_cpp)
endif()
