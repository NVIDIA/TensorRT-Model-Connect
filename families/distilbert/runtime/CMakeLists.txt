# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_distilbert SHARED
  distributed_runtime.cpp
  wordpiece_tokenizer.cpp
  pipeline.cpp
  plugin.cpp
  plugin_helpers.cpp
)

target_include_directories(trtmc_model_distilbert
  PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_distilbert SYSTEM PRIVATE
  ${TRTMC_CUDA_INCLUDE_DIR}
)
target_link_libraries(trtmc_model_distilbert PRIVATE
  trtmc_core
  nlohmann_json::nlohmann_json
  ${TRTMC_CUDART_LIBRARY}
  ${CMAKE_DL_LIBS}
)
target_compile_options(trtmc_model_distilbert PRIVATE
  "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>"
  "$<$<COMPILE_LANGUAGE:CUDA>:-Wall;-Wextra>"
)
set_target_properties(trtmc_model_distilbert PROPERTIES
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  BUILD_RPATH "\$ORIGIN"
  INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_distilbert
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
)
install(FILES ${CMAKE_CURRENT_SOURCE_DIR}/UNICODE-LICENSE.txt
  DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/distilbert
)

if(TRTMC_BUILD_TESTS)
  add_executable(test_distilbert_wordpiece_accents
    ${PROJECT_SOURCE_DIR}/families/distilbert/tests/cpp/test_wordpiece_accents.cpp
    wordpiece_tokenizer.cpp
  )
  target_include_directories(test_distilbert_wordpiece_accents PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_distilbert_wordpiece_accents PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_distilbert_wordpiece_accents PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME distilbert_wordpiece_accents COMMAND test_distilbert_wordpiece_accents)
  set_tests_properties(distilbert_wordpiece_accents PROPERTIES LABELS "cpu")

  add_executable(test_distilbert_wordpiece_lowercase
    ${PROJECT_SOURCE_DIR}/families/distilbert/tests/cpp/test_wordpiece_lowercase.cpp
    wordpiece_tokenizer.cpp
  )
  target_include_directories(test_distilbert_wordpiece_lowercase PRIVATE ${PROJECT_SOURCE_DIR})
  target_link_libraries(test_distilbert_wordpiece_lowercase PRIVATE nlohmann_json::nlohmann_json)
  target_compile_options(test_distilbert_wordpiece_lowercase PRIVATE -Wall -Wextra -Wpedantic -Werror)
  add_test(NAME distilbert_wordpiece_lowercase COMMAND test_distilbert_wordpiece_lowercase)
  set_tests_properties(distilbert_wordpiece_lowercase PROPERTIES LABELS "cpu")

  add_executable(test_distilbert_task_contract
    ${PROJECT_SOURCE_DIR}/families/distilbert/tests/cpp/test_task_contract.cpp
  )
  target_include_directories(test_distilbert_task_contract PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
  )
  target_include_directories(test_distilbert_task_contract SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR}
  )
  target_link_libraries(test_distilbert_task_contract PRIVATE
    trtmc_model_distilbert trtmc_core ${TRTMC_CUDART_LIBRARY}
  )
  target_compile_options(test_distilbert_task_contract PRIVATE
    -Wall -Wextra -Wpedantic -Werror
  )
  add_test(NAME distilbert_task_contract COMMAND test_distilbert_task_contract)
  set_tests_properties(distilbert_task_contract PROPERTIES LABELS "cpu")

  foreach(_language IN ITEMS c cpp)
    add_executable(test_distilbert_sdk_${_language}
      ${PROJECT_SOURCE_DIR}/families/distilbert/tests/sdk_consumer.${_language}
    )
    target_link_libraries(test_distilbert_sdk_${_language} PRIVATE trtmc_c)
    target_compile_options(test_distilbert_sdk_${_language} PRIVATE
      -Wall -Wextra -Wpedantic -Werror
    )
    set_target_properties(test_distilbert_sdk_${_language} PROPERTIES
      RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
  endforeach()
  add_dependencies(test_distilbert_task_contract
    test_distilbert_sdk_c test_distilbert_sdk_cpp
  )
endif()
