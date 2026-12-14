#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME prod-test-math)

# add unit test
#
# Do not use add_unit_tests() since there is no "tests" subdirectory.
create_unit_test(
    SOURCES
        test.cpp
        test_assert.cpp
        test_bbox.cpp
        test_color.cpp
        test_function.cpp
        test_matrix.cpp
        test_special_fp.cpp
        test_spectrum.cpp
        test_vector.cpp
    COMPILE_DEFINITIONS
        "mi_base_assert=MI_REQUIRE"
        "mi_base_assert_msg=MI_REQUIRE_MSG"
        "_USE_MATH_DEFINES" # to get M_PI
    VS_PROJECT_NAME
        math
    )
