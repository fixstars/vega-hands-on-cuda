# Copyright (c) 2026 Fixstars Corporation. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

cmake_minimum_required(VERSION 3.16)
project(image_registration LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Target GPU architecture (NVIDIA T4 = sm_75). Override with
# -DCMAKE_CUDA_ARCHITECTURES=<list> to target other GPUs.
if(NOT CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 75)
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR})

add_subdirectory(src)
