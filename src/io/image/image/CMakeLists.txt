#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME io-image-image)

# collect sources
set(PROJECT_HEADERS
    "image_canvas_impl.h"
    "image_color_space_impl.h"
    "image_mipmap_impl.h"
    "image_module_impl.h"
    "image_tile_impl.h"
    "i_image.h"
    "i_image_access_canvas.h"
    "i_image_access_mipmap.h"
    "i_image_mipmap.h"
    "i_image_pixel_conversion.h"
    "i_image_utilities.h"
    )

set(PROJECT_SOURCES
    "image_module_impl.cpp"
    "image_canvas_impl.cpp"
    "image_color_space_impl.cpp"
    "image_tile_impl.cpp"
    "image_access_canvas.cpp"
    "image_mipmap_impl.cpp"
    "image_access_mipmap.cpp"
    "image_image_api_impl.cpp"
    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    SOURCES ${PROJECT_SOURCES}
    )

# add dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        boost
    )

# add unit tests
add_unit_tests(POST)



function(CREATE_EXAMPLE)
    set(oneValueArgs NAME)
    cmake_parse_arguments(CREATE_EXAMPLE "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})
message(STATUS "${CREATE_EXAMPLE_NAME}")
    set(PROJECT_NAME io-image-image-${CREATE_EXAMPLE_NAME})
message(STATUS "${PROJECT_NAME}")

    set(PROJECT_SOURCES
        "${CREATE_EXAMPLE_NAME}.cpp")

    create_from_base_preset(
        TARGET ${PROJECT_NAME}
        SOURCES ${PROJECT_SOURCES}
        TYPE EXECUTABLE
        OUTPUT_NAME "${CREATE_EXAMPLE_NAME}"
    )

    target_add_dependencies(TARGET ${PROJECT_NAME}
        DEPENDS
            ${LINKER_START_GROUP}
            io-image-image
            ${LINKER_DEPENDENCIES_BASE}
            ${LINKER_END_GROUP}
            boost
        )
endfunction()

create_example(NAME example_import_export)
create_example(NAME example_generate_test_image)
