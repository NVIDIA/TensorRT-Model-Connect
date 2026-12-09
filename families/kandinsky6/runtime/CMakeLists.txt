# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

add_library(trtmc_model_kandinsky6 SHARED
  image_io.cpp
  json_utils.cpp
  piflow_scheduler.cpp
  pipeline.cpp
  plugin.cpp
  runtime_config.cpp
  tokenizer.cpp
  torch_random.cpp
)

# Host RNG, PiFlow rollout, and image resampling mirror reference IEEE float rounding.
set_source_files_properties(
  image_io.cpp
  pipeline.cpp
  torch_random.cpp
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off"
)
set_source_files_properties(
  piflow_scheduler.cpp
  PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-frounding-math"
)

target_include_directories(trtmc_model_kandinsky6
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_kandinsky6 SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_kandinsky6 PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ICU::i18n
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_kandinsky6 PRIVATE
  -Wall -Wextra -Wpedantic
)
set_target_properties(trtmc_model_kandinsky6 PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_kandinsky6
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${PROJECT_SOURCE_DIR}/families/kandinsky6/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/kandinsky6
)

if(TRTMC_BUILD_TESTS)
  find_package(ZLIB REQUIRED)
  add_executable(test_kandinsky6_host
    ${PROJECT_SOURCE_DIR}/families/kandinsky6/tests/cpp/test_kandinsky6_host.cpp
    image_io.cpp
    json_utils.cpp
    piflow_scheduler.cpp
    runtime_config.cpp
    tokenizer.cpp
    torch_random.cpp
  )
  target_compile_definitions(test_kandinsky6_host PRIVATE
    TRTMC_KANDINSKY6_ENABLE_PNG_IO=1
    TRTMC_KANDINSKY6_TEST_WORK_DIR="${CMAKE_CURRENT_BINARY_DIR}"
  )
  target_include_directories(test_kandinsky6_host PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_kandinsky6_host PRIVATE
    nlohmann_json::nlohmann_json
    ICU::uc
    ICU::i18n
    ZLIB::ZLIB
  )
  target_compile_options(test_kandinsky6_host PRIVATE
    -Wall -Wextra -Wpedantic -Werror -ffp-contract=off -frounding-math
  )
  set_target_properties(test_kandinsky6_host PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME kandinsky6_host COMMAND test_kandinsky6_host)
  set_tests_properties(kandinsky6_host PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_kandinsky6_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/kandinsky6/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_kandinsky6_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_kandinsky6_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_kandinsky6_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_kandinsky6_host
    test_kandinsky6_sdk_c
    test_kandinsky6_sdk_cpp
  )
endif()
