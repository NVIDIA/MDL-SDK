#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME base-system-test)

# add unit test
create_unit_test(
    NAME
        test_self
    SOURCES
        ../test_command_line.cpp
        ../test_equal_collections.cpp
        ../test_macros.cpp
        ../test_mi_src_path.cpp
        ../test_object_lifetime.cpp
        ../test_self.cpp
    HEADERS
        ../test_logger.h
    )
