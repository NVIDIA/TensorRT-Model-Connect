# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_olmo_hybrid SHARED
  plugin.cpp
  sampler.cpp
  tokenizer.cpp
)
target_include_directories(trtmc_model_olmo_hybrid PRIVATE
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_olmo_hybrid SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_olmo_hybrid PRIVATE
  trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY} ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_olmo_hybrid PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_olmo_hybrid PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_olmo_hybrid LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/../UNICODE_LICENSE.txt
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/olmo_hybrid
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_olmo_hybrid_text_runtime
    ../tests/cpp/test_text_runtime.cpp sampler.cpp tokenizer.cpp
  )
  target_include_directories(test_olmo_hybrid_text_runtime PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_olmo_hybrid_text_runtime PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_olmo_hybrid_text_runtime PRIVATE -Wall -Wextra -Wpedantic)
  add_test(NAME test_olmo_hybrid_text_runtime COMMAND test_olmo_hybrid_text_runtime)
endif()
