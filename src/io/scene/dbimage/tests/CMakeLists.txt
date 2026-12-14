#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME io-scene-dbimage)

create_unit_test(
    SOURCES
        ../test.cpp
    HEADERS
        ../test_shared.h
    DEPENDS
        ${LINKER_START_GROUP}
        ${LINKER_DEPENDENCIES_IO}
        ${LINKER_DEPENDENCIES_MDL_NO_JIT}
        ${LINKER_DEPENDENCIES_BASE}
        ${LINKER_END_GROUP}
        boost
    RUNTIME_DEPENDS
        shaders-plugin-dds
        shaders-plugin-openimageio
    LIBRARY_PATHS
        ${CMAKE_CURRENT_BINARY_DIR}/../../../../shaders/plugin/dds
        ${CMAKE_CURRENT_BINARY_DIR}/../../../../shaders/plugin/openimageio
    USES_IDIFF
    )
