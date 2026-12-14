#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME prod-test-base)

# add unit test
#
# Do not use add_unit_tests() since there is no "tests" subdirectory.
create_unit_test(
    SOURCES
        test.cpp
        test_assert.cpp
        test_atom.cpp
        test_get_interface.cpp
        test_handle.cpp
        test_lock.cpp
        test_logger.cpp
        test_primitive_types.cpp
        test_uuid.cpp
    COMPILE_DEFINITIONS
        "mi_base_assert=MI_REQUIRE"
        "mi_base_assert_msg=MI_REQUIRE_MSG"
    VS_PROJECT_NAME
        base
    )
