#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-system-stlext)

# add unit test
create_unit_test(
    SOURCES
        ../test.cpp
        ../test_restore.cpp
        ../test_safe_cast.cpp
    DEPENDS
        boost
    )
