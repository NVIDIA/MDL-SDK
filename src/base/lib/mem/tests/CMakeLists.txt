#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-lib-mem)

# add unit test
create_unit_test(
    SOURCES
        ../test_mem_consumption.cpp
    DEPENDS
        ${LINKER_START_GROUP}
        ${LINKER_DEPENDENCIES_BASE}
        ${LINKER_END_GROUP}
    )
