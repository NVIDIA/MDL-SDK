#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-hal-time)

# add unit test
create_unit_test(
    SOURCES
        ../test.cpp
        ../test_stopwatch.cpp
        ../test_time.cpp
    DEPENDS
        ${LINKER_START_GROUP}
        ${LINKER_DEPENDENCIES_BASE}
        ${LINKER_END_GROUP}
    )
