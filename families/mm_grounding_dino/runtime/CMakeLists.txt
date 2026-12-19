# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_mm_grounding_dino SHARED
  image_preprocess_seam.cpp
  pipeline.cpp
  plugin.cpp
  text_inputs.cpp
  wordpiece_tokenizer.cpp
)

target_include_directories(trtmc_model_mm_grounding_dino
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_mm_grounding_dino SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_mm_grounding_dino PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_mm_grounding_dino PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_mm_grounding_dino PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_mm_grounding_dino
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_mm_grounding_dino_text_inputs
    ${PROJECT_SOURCE_DIR}/families/mm_grounding_dino/tests/cpp/test_text_inputs.cpp
  )
  target_include_directories(test_mm_grounding_dino_text_inputs PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_mm_grounding_dino_text_inputs PRIVATE
    trtmc_model_mm_grounding_dino
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_mm_grounding_dino_text_inputs PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_executable(test_mm_grounding_dino_tokenizer
    ${PROJECT_SOURCE_DIR}/families/mm_grounding_dino/tests/cpp/test_tokenizer.cpp
  )
  target_include_directories(test_mm_grounding_dino_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_mm_grounding_dino_tokenizer PRIVATE trtmc_model_mm_grounding_dino trtmc_core)
  add_test(NAME mm_grounding_dino_tokenizer COMMAND test_mm_grounding_dino_tokenizer)
  set_tests_properties(mm_grounding_dino_tokenizer PROPERTIES LABELS cpu)

  add_test(
    NAME mm_grounding_dino_text_inputs
    COMMAND test_mm_grounding_dino_text_inputs
  )
endif()
