# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_mgp_str SHARED
  decoder.cpp
  image_preprocess.cpp
  pipeline.cpp
  plugin.cpp
)

target_include_directories(trtmc_model_mgp_str
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_mgp_str SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_mgp_str PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_mgp_str PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_source_files_properties(image_preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_target_properties(trtmc_model_mgp_str PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_mgp_str
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${PROJECT_SOURCE_DIR}/families/mgp_str/NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/mgp_str
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_mgp_str_runtime_contract
    ${PROJECT_SOURCE_DIR}/families/mgp_str/tests/cpp/test_runtime_contract.cpp
  )
  target_include_directories(test_mgp_str_runtime_contract PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_mgp_str_runtime_contract SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_mgp_str_runtime_contract PRIVATE
    trtmc_model_mgp_str
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_mgp_str_runtime_contract PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  add_test(NAME test_mgp_str_runtime_contract COMMAND test_mgp_str_runtime_contract)
  set_tests_properties(test_mgp_str_runtime_contract PROPERTIES LABELS "cpu")

  add_executable(test_mgp_str_native_logits
    ${PROJECT_SOURCE_DIR}/families/mgp_str/tests/cpp/native_logits.cpp
  )
  target_include_directories(test_mgp_str_native_logits PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_mgp_str_native_logits SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_mgp_str_native_logits PRIVATE
    trtmc_model_mgp_str
    trtmc_core
  )
  target_compile_options(test_mgp_str_native_logits PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  set_target_properties(test_mgp_str_native_logits PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )

  foreach(_language IN ITEMS c cpp)
    add_executable(test_mgp_str_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/mgp_str/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_mgp_str_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_mgp_str_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_mgp_str_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_mgp_str_runtime_contract
    test_mgp_str_native_logits
    test_mgp_str_sdk_c
    test_mgp_str_sdk_cpp
  )
endif()
