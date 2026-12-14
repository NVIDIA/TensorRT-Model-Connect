# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc i18n)

# Keep fixed-point bicubic tap quantization independent of contraction on the host.
set_source_files_properties(image.cpp PROPERTIES
  COMPILE_OPTIONS "$<$<CXX_COMPILER_ID:GNU,Clang>:-ffp-contract=off>"
)

add_library(trtmc_model_qianfan_ocr SHARED
  image.cpp
  model.cpp
  plugin.cpp
  prompt.cpp
  tokenizer.cpp
)

target_include_directories(trtmc_model_qianfan_ocr
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_qianfan_ocr SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_qianfan_ocr PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ICU::uc ICU::i18n
  ${TRTMC_CUDART_LIBRARY}
)
target_compile_options(trtmc_model_qianfan_ocr PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
)
set_target_properties(trtmc_model_qianfan_ocr PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_qianfan_ocr
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
# Third-party notices for adapted code.
install(FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/qianfan_ocr
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_qianfan_ocr_runtime
    ../tests/cpp/host.cpp
    image.cpp
    prompt.cpp
    tokenizer.cpp
  )
  target_include_directories(test_qianfan_ocr_runtime PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/api/include
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_link_libraries(test_qianfan_ocr_runtime PRIVATE
    nlohmann_json::nlohmann_json ICU::uc ICU::i18n
  )
  set_target_properties(test_qianfan_ocr_runtime PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  )
  add_test(NAME qianfan_ocr_runtime COMMAND test_qianfan_ocr_runtime)
endif()
