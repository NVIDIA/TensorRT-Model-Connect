# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_cpmant SHARED
  engine_contract.cpp
  kv_cache.cpp
  model.cpp
  plugin.cpp
  runtime_config.cpp
)
target_include_directories(trtmc_model_cpmant PRIVATE
  ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_cpmant SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_cpmant PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_cpmant PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_cpmant PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_cpmant LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/cpmant)

if(TRTMC_BUILD_TESTS)
  add_executable(test_cpmant_runtime_config ../tests/cpp/test_runtime_config.cpp runtime_config.cpp)
  target_include_directories(test_cpmant_runtime_config PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_cpmant_runtime_config PRIVATE nlohmann_json::nlohmann_json)
  add_test(NAME test_cpmant_runtime_config COMMAND test_cpmant_runtime_config)
  set_tests_properties(test_cpmant_runtime_config PROPERTIES LABELS "cpu")
endif()
