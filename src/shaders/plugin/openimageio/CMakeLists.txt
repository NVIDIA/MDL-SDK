#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME shaders-plugin-openimageio)

# collect sources
set(PROJECT_HEADERS
    "openimageio_image_file_reader_impl.h"
    "openimageio_image_file_writer_impl.h"
    "openimageio_image_plugin_impl.h"
    "openimageio_utilities.h"
    )

set(PROJECT_SOURCES
    "openimageio_image_plugin_impl.cpp"
    "openimageio_image_file_reader_impl.cpp"
    "openimageio_image_file_writer_impl.cpp"
    "openimageio_utilities.cpp"
    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    TYPE MODULE
    SOURCES ${PROJECT_SOURCES}
    EMBED_RC "openimageio.rc"
    OUTPUT_NAME "nv_openimageio"
    EXPORTED_SYMBOLS mi_plugin_factory
    # The undefined symbol check might fail w.r.t. __exp2_finite and __exp_finite if
    # vcpkg and the MDL SDK are built on different systems.
    SKIP_UNDEFINED_SYMBOL_CHECK
)

# customize name
set_target_properties(${PROJECT_NAME} PROPERTIES PREFIX "")

if(MACOSX)
    set_target_properties(${PROJECT_NAME} PROPERTIES SUFFIX ".so") # corresponding to the binary release
endif()

# target alias for the custom name
add_library(nv_openimageio ALIAS ${PROJECT_NAME})
add_library(mdl::nv_openimageio ALIAS ${PROJECT_NAME})

# add dependencies other dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        openimageio
        base-system-version
    )

# add unit tests
add_unit_tests(POST)

# create installation rules
add_target_install(
    TARGET ${PROJECT_NAME}
    )
