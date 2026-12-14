/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"
#include <base/system/test/i_test_auto_case.h>
#include <mi/math/assert.h>

// Not correctly set up in the project files for Windows
#ifndef MI_PLATFORM_WINDOWS

MI_TEST_AUTO_FUNCTION( verify_that_assert_is_overriden_properly )
{
    bool assert_throws_test_suite_failure( false );
    try
    {
        mi_math_assert(false);
    }
    catch(MI::TEST::Test_suite_failure const & )
    {
        assert_throws_test_suite_failure = true;
    }
    MI_CHECK(assert_throws_test_suite_failure);
}

MI_TEST_AUTO_FUNCTION( verify_that_extended_assert_is_overriden_properly )
{
    bool assert_throws_test_suite_failure( false );
    try
    {
        mi_math_assert_msg(false, "this test message is ignored");
    }
    catch(MI::TEST::Test_suite_failure const & )
    {
        assert_throws_test_suite_failure = true;
    }
    MI_CHECK(assert_throws_test_suite_failure);
}

#endif // MI_PLATFORM_WINDOWS
