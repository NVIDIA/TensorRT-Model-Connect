# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

find_package(ICU REQUIRED COMPONENTS uc)
add_library(trtmc_model_deepseek_v32 SHARED plugin.cpp bpe_tokenizer.cpp)
target_include_directories(trtmc_model_deepseek_v32 PRIVATE
    ${PROJECT_SOURCE_DIR} ${PROJECT_SOURCE_DIR}/core/runtime/include)
target_include_directories(trtmc_model_deepseek_v32 SYSTEM PRIVATE
    ${TRTMC_CUDA_INCLUDE_DIR})
target_link_libraries(trtmc_model_deepseek_v32 PRIVATE
    trtmc_core nlohmann_json::nlohmann_json Threads::Threads ICU::uc)
target_compile_options(trtmc_model_deepseek_v32 PRIVATE
    "$<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra;-Wpedantic>")
set_target_properties(trtmc_model_deepseek_v32 PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
    BUILD_RPATH "\$ORIGIN"
    INSTALL_RPATH "\$ORIGIN")
install(TARGETS trtmc_model_deepseek_v32 LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR})
