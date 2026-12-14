#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-data-attr)

# add unit test
create_unit_test(
    SOURCES
        ../test.cpp
    HEADERS
        ../test_attr_set.h
        ../test_attribute.h
        ../test_attribute_type.h
        ../test_type.h
        ../test_utilities.h
    DEPENDS
        ${LINKER_START_GROUP}
        ${LINKER_DEPENDENCIES_BASE}
        ${LINKER_END_GROUP}
        boost
    )
