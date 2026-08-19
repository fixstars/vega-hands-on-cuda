# Copyright (c) 2026 Fixstars Corporation. All rights reserved.
# SPDX-License-Identifier: LicenseRef-Fixstars-Proprietary

add_library(image_registration_lib STATIC
    image.cu
    harris.cu
    descriptor.cu
    matcher.cu
    homography.cu
    image_registration.cu
    noop.cu
)

find_package(OpenCV REQUIRED)

target_include_directories(image_registration_lib PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(image_registration_lib PUBLIC
    ${OpenCV_LIBS}
)

add_executable(image_registration
    main.cu
)

target_include_directories(image_registration PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(image_registration PRIVATE
    image_registration_lib
)
