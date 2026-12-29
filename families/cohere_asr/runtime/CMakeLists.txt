# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
add_library(trtmc_model_cohere_asr SHARED frontend.cpp pipeline.cpp plugin.cpp)
target_include_directories(trtmc_model_cohere_asr PRIVATE ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_cohere_asr SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_cohere_asr PRIVATE trtmc_core nlohmann_json::nlohmann_json ${TRTMC_CUDART_LIBRARY})
target_compile_options(trtmc_model_cohere_asr PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_cohere_asr PROPERTIES LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}" BUILD_RPATH "\$ORIGIN" INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_cohere_asr LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES
  ${PROJECT_SOURCE_DIR}/families/cohere_asr/NOTICE
  ${PROJECT_SOURCE_DIR}/families/cohere_asr/AUDIO_DEPENDENCIES.md
  ${PROJECT_SOURCE_DIR}/LICENSE
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/cohere_asr
)
if(TRTMC_BUILD_TESTS)
  add_executable(test_cohere_asr_frontend_consumer
    ${PROJECT_SOURCE_DIR}/families/cohere_asr/tests/frontend_consumer.cpp frontend.cpp)
  target_include_directories(test_cohere_asr_frontend_consumer PRIVATE ${PROJECT_SOURCE_DIR})
  set_target_properties(test_cohere_asr_frontend_consumer PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
endif()
if(TRTMC_BUILD_TESTS)
  foreach(_language IN ITEMS c cpp)
    add_executable(test_cohere_asr_sdk_${_language} ${PROJECT_SOURCE_DIR}/families/cohere_asr/tests/sdk_consumer.${_language})
    target_link_libraries(test_cohere_asr_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_cohere_asr_sdk_${_language} PRIVATE -Wall -Wextra -Wpedantic -Werror)
    add_dependencies(test_cohere_asr_sdk_${_language} test_cohere_asr_frontend_consumer)
    set_target_properties(test_cohere_asr_sdk_${_language} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}")
  endforeach()
endif()
if(TRTMC_BUILD_TESTS)
  add_executable(test_cohere_asr_frontend_contract ${PROJECT_SOURCE_DIR}/families/cohere_asr/tests/frontend_contract.cpp frontend.cpp)
  target_include_directories(test_cohere_asr_frontend_contract PRIVATE ${PROJECT_SOURCE_DIR})
  add_test(NAME cohere_asr_frontend_contract COMMAND test_cohere_asr_frontend_contract)
  set_tests_properties(cohere_asr_frontend_contract PROPERTIES LABELS "cpu")
endif()
