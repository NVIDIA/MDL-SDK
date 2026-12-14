#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME io-image-image)

# add unit tests
function(CREATE_UNIT_TEST_TEMPLATE)
    set(options USES_IDIFF)
    set(oneValueArgs NAME)
    set(multiValueArgs LINK_LIBRARIES)
    cmake_parse_arguments(CREATE_UNIT_TEST_TEMPLATE "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if(CREATE_UNIT_TEST_TEMPLATE_USES_IDIFF)
        set(_USES_IDIFF "USES_IDIFF")
    endif()

    create_unit_test(
        NAME
            ${CREATE_UNIT_TEST_TEMPLATE_NAME}
        SOURCES
            ../${CREATE_UNIT_TEST_TEMPLATE_NAME}.cpp
        HEADERS
            ../test_shared.h
        DEPENDS
            ${LINKER_START_GROUP}
            io-image-image
            ${LINKER_DEPENDENCIES_BASE}
            ${LINKER_END_GROUP}
            boost
        LINK_LIBRARIES
            ${CREATE_UNIT_TEST_TEMPLATE_LINK_LIBRARIES}
        # Not all tests need all runtime dependencies.
        RUNTIME_DEPENDS
            shaders-plugin-dds
            shaders-plugin-openimageio
        # Not all tests need all paths.
        LIBRARY_PATHS
            ${CMAKE_CURRENT_BINARY_DIR}/../../../../shaders/plugin/dds
            ${CMAKE_CURRENT_BINARY_DIR}/../../../../shaders/plugin/openimageio
        ${_USES_IDIFF}
        )
endfunction()

# add unit tests
create_unit_test_template(NAME test_access_canvas USES_IDIFF)
create_unit_test_template(NAME test_access_mipmap USES_IDIFF)
create_unit_test_template(NAME test_dds USES_IDIFF)
create_unit_test_template(NAME test_huge_tiles)
create_unit_test_template(NAME test_import_export USES_IDIFF)
create_unit_test_template(NAME test_mipmap USES_IDIFF)
create_unit_test_template(NAME test_module)
create_unit_test_template(NAME test_color_space)
create_unit_test_template(NAME test_pixel_conversion)
create_unit_test_template(NAME test_pixel_conversion_sse)
create_unit_test_template(NAME test_quantization)
