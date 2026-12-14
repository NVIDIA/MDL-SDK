/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"
#include <base/system/test/i_test_auto_case.h>
#include <cstring>

MI_TEST_AUTO_FUNCTION( verify_argc_and_argv_functions )
{
    using namespace std;

    MI_REQUIRE_EQUAL( MI::TEST::get_argc(), 1 );
    string const        my_name("test_self");
    char const * const  prg_name( MI::TEST::get_argv()[0] );
    size_t const        len( min(my_name.size(), strlen(prg_name)) );
    MI_REQUIRE_EQUAL_COLLECTIONS( prg_name, prg_name + len
                                , my_name.begin(), my_name.end()
                                );
}
