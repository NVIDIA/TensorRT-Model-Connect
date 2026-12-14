# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_allegro SHARED
  frame_assembly.cpp
  pipeline.cpp
  plugin.cpp
  request_config.cpp
  sampling.cpp
  t5_tokenizer.cpp
  torch_random.cpp
)

# Host scheduler and RNG mirror reference float rounding; disable FMA contraction.
set_source_files_properties(sampling.cpp torch_random.cpp PROPERTIES
  COMPILE_OPTIONS "-ffp-contract=off"
)

target_include_directories(trtmc_model_allegro
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_allegro SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_allegro PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
)
target_compile_options(trtmc_model_allegro PRIVATE
  -Wall -Wextra -Wpedantic
)
set_target_properties(trtmc_model_allegro PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_allegro
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/allegro
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_allegro_host
    ${PROJECT_SOURCE_DIR}/families/allegro/tests/cpp/test_allegro_host.cpp
    frame_assembly.cpp
    request_config.cpp
    sampling.cpp
    t5_tokenizer.cpp
    torch_random.cpp
  )
  target_include_directories(test_allegro_host PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_allegro_host PRIVATE
    nlohmann_json::nlohmann_json
    ICU::uc
  )
  target_compile_options(test_allegro_host PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  set_target_properties(test_allegro_host PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME allegro_host COMMAND test_allegro_host)
  set_tests_properties(allegro_host PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_allegro_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/allegro/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_allegro_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_allegro_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_allegro_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_allegro_host
    test_allegro_sdk_c
    test_allegro_sdk_cpp
  )
endif()
