# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)

add_library(trtmc_model_longcat_image SHARED
    bpe_tokenizer.cpp
    conditioning.cpp
    pipeline.cpp
    plugin.cpp
    sampling.cpp
)
set_source_files_properties(conditioning.cpp sampling.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
target_include_directories(trtmc_model_longcat_image PRIVATE
    ${PROJECT_SOURCE_DIR}
    ${PROJECT_SOURCE_DIR}/core/runtime/include
)
target_include_directories(trtmc_model_longcat_image SYSTEM PRIVATE ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_longcat_image PRIVATE trtmc_core nlohmann_json::nlohmann_json ICU::uc)
target_compile_options(trtmc_model_longcat_image PRIVATE -Wall -Wextra -Wpedantic)
set_target_properties(trtmc_model_longcat_image PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "\$ORIGIN"
    INSTALL_RPATH "\$ORIGIN"
)
install(TARGETS trtmc_model_longcat_image LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})

if(TRTMC_BUILD_TESTS)
    add_executable(test_longcat_image_host ../tests/cpp/test_host.cpp conditioning.cpp sampling.cpp bpe_tokenizer.cpp)
    target_include_directories(test_longcat_image_host PRIVATE
        ${PROJECT_SOURCE_DIR}
        ${PROJECT_SOURCE_DIR}/core/runtime/include
    )
    target_link_libraries(test_longcat_image_host PRIVATE ICU::uc nlohmann_json::nlohmann_json)
    target_compile_options(test_longcat_image_host PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME longcat_image_host COMMAND test_longcat_image_host)
endif()
install(FILES ../NOTICE DESTINATION ${CMAKE_INSTALL_DATADIR}/trtmc/families/longcat_image)
