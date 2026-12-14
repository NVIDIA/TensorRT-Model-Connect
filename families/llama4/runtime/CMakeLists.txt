# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

add_library(trtmc_model_llama4 SHARED
    kv_cache.cpp
    plugin.cpp
    preprocess.cpp
    prompt.cpp
    tokenizer.cpp
)
target_include_directories(trtmc_model_llama4 PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_link_libraries(trtmc_model_llama4 PRIVATE
    trtmc_core
    nlohmann_json::nlohmann_json
)
target_compile_options(trtmc_model_llama4 PRIVATE -Wall -Wextra -Wpedantic)
set_source_files_properties(preprocess.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
set_target_properties(trtmc_model_llama4 PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "$ORIGIN"
    INSTALL_RPATH "$ORIGIN"
)
install(TARGETS trtmc_model_llama4 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/../NOTICE"
    DESTINATION "${CMAKE_INSTALL_DATADIR}/trtmc/families/llama4"
)

if(TRTMC_BUILD_TESTS)
    add_executable(test_llama4_host
        ${PROJECT_SOURCE_DIR}/families/llama4/tests/cpp/test_llama4_host.cpp
        preprocess.cpp
        prompt.cpp
        tokenizer.cpp
    )
    target_include_directories(test_llama4_host PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_link_libraries(test_llama4_host PRIVATE nlohmann_json::nlohmann_json)
    target_compile_options(test_llama4_host PRIVATE -Wall -Wextra -Wpedantic)
    set_target_properties(test_llama4_host PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    )
    add_test(NAME test_llama4_host COMMAND test_llama4_host)

    add_executable(test_llama4_sdk_c
        ${PROJECT_SOURCE_DIR}/families/llama4/tests/sdk_consumer.c
    )
    target_include_directories(test_llama4_sdk_c PRIVATE
        ${PROJECT_SOURCE_DIR}/core/api/include
    )
    target_link_libraries(test_llama4_sdk_c PRIVATE trtmc_c)
    set_target_properties(test_llama4_sdk_c PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        BUILD_RPATH "$ORIGIN"
    )

    add_executable(test_llama4_sdk_cpp
        ${PROJECT_SOURCE_DIR}/families/llama4/tests/sdk_consumer.cpp
    )
    target_include_directories(test_llama4_sdk_cpp PRIVATE
        ${PROJECT_SOURCE_DIR}/core/api/include
    )
    target_link_libraries(test_llama4_sdk_cpp PRIVATE
        trtmc_c
        nlohmann_json::nlohmann_json
    )
    set_target_properties(test_llama4_sdk_cpp PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
        BUILD_RPATH "$ORIGIN"
    )
endif()
