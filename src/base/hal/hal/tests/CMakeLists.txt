#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-hal-hal)

# add unit test
create_unit_test(
    SOURCES
        ../test.cpp
    DEPENDS
        ${PROJECT_NAME}
        base-util-string_utils
        base-system-main
    )
