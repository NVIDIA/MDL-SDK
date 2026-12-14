#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME render-mdl-runtime)

create_unit_test(
    SOURCES
        ../test.cpp
    DEPENDS
        ${LINKER_START_GROUP}
        render-mdl-runtime
        ${LINKER_DEPENDENCIES_IO}
        ${LINKER_DEPENDENCIES_MDL_NO_JIT}
        ${LINKER_DEPENDENCIES_BASE}
        ${LINKER_END_GROUP}
        boost
    )
