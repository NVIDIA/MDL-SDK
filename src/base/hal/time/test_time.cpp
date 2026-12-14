/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/// \file
/// \brief Time class test and examples.

#include "pch.h"

#include "i_time.h"

#include <base/system/test/i_test_auto_case.h>
#ifdef MI_TEST_VERBOSE
#include <iostream>
#endif
using namespace MI::TIME;

//----------------------------------------------------------------------
/// test for localtime
MI_TEST_AUTO_FUNCTION( test_time )
{
    // how to get the local time.
    struct tm nowtime;
    MI_REQUIRE(Time::localtime(&nowtime) == 0); // syscall
    Time t = Time::mktime(&nowtime);
    (void) t;
#ifdef MI_TEST_VERBOSE
    std::cout << "current local time = " << t.to_string_rfc_2822() << std::endl;
    std::cout << "current local time = " << t.to_string_rfc_2616() << std::endl;
#endif
    Time t2 = get_cached_system_time();
    // sleep two seconds.
    MI::TIME::sleep(2);
    Time t3 = get_cached_system_time();
    // since we did not update the system time this should be the same
    MI_REQUIRE(t2 == t3);
    update_cached_system_time();
    Time t4 = get_cached_system_time();
    // Now, since we called update_cached_system_time(), t3 and t4 must be different.
    MI_REQUIRE(t3 != t4);
#ifdef MI_TEST_VERBOSE
    std::cout << "current local time = " << t4.to_string_rfc_2822() << std::endl;
    std::cout << "current local time = " << t4.to_string_rfc_2616() << std::endl;
#endif
}

//----------------------------------------------------------------------
