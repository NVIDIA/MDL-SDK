#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

set(PROJECT_NAME shaders-plugin-openimageio)

create_unit_test(
    NAME test_utilities
    SOURCES
        ../test_utilities.cpp
        ../openimageio_utilities.cpp
    DEPENDS
        ${LINKER_START_GROUP}
        io-image-image
        ${LINKER_DEPENDENCIES_BASE}
        ${LINKER_END_GROUP}
        openimageio
        boost
    )
