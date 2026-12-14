#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-data-serial)

# add unit test
create_unit_test(
    SOURCES
        ../test.cpp
        ../test_buffer_serializer.cpp
        ../test_markers.cpp
        ../test_serializable.cpp
    HEADERS
        ../test_function.h
        ../test_serializable.h
    DEPENDS
        ${LINKER_START_GROUP}
        ${LINKER_DEPENDENCIES_BASE}
        ${LINKER_END_GROUP}
        boost
    )
