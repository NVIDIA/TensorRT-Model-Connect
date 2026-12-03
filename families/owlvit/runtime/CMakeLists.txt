# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)
add_library(trtmc_model_owlvit SHARED
  bpe_tokenizer.cpp
  image_preprocess_seam.cpp
  pipeline.cpp
  plugin.cpp
)

target_include_directories(trtmc_model_owlvit
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_owlvit SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_owlvit PRIVATE
  trtmc_core
  ICU::uc ICU::i18n
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_owlvit PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_owlvit PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_owlvit
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_owlvit_image_preprocess_seam
    ${PROJECT_SOURCE_DIR}/families/owlvit/tests/cpp/test_image_preprocess_seam.cpp
  )
  target_include_directories(test_owlvit_image_preprocess_seam PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_owlvit_image_preprocess_seam PRIVATE
    trtmc_model_owlvit
    trtmc_core
    ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_owlvit_image_preprocess_seam PRIVATE
    -Wall -Wextra -Wpedantic
  )
  add_test(
    NAME owlvit_image_preprocess_seam
    COMMAND test_owlvit_image_preprocess_seam
  )
endif()

if(TRTMC_BUILD_TESTS)
  add_executable(test_owlvit_tokenizer ../tests/cpp/test_tokenizer.cpp)
  target_include_directories(test_owlvit_tokenizer PRIVATE ${PROJECT_SOURCE_DIR})
  target_include_directories(test_owlvit_tokenizer PRIVATE ${PROJECT_SOURCE_DIR}/core/runtime/include)
  target_include_directories(test_owlvit_tokenizer SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
  target_link_libraries(test_owlvit_tokenizer PRIVATE trtmc_model_owlvit nlohmann_json::nlohmann_json)
  set_target_properties(test_owlvit_tokenizer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
