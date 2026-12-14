/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"
#include "i_stlext_restore.h"
#include <base/system/test/i_test_auto_case.h>


MI_TEST_AUTO_FUNCTION( test_restore )
{
    int val = 42;
    const int check = val;
    {
        MI::STLEXT::Store<int> res(val);
        val = 4711;
    }
    MI_REQUIRE_EQUAL(val,check);
}
