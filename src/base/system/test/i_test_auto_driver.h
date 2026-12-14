/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief regression test infrastructure
///
/// - init_unit_test_suite()          Run all available auto test cases.
///
/// This module provides a generic init_unit_test_suite() function that
/// will run all available automatic test cases.

#ifndef BASE_SYSTEM_TEST_AUTO_DRIVER_H
#define BASE_SYSTEM_TEST_AUTO_DRIVER_H

#include "i_test_auto_case.h"
#include "i_test_driver.h"

#ifndef MI_TEST_AUTO_SUITE_NAME
#  define MI_TEST_AUTO_SUITE_NAME ""
#endif

namespace MI { namespace TEST {

static int                  global_argc;
static char const * const * global_argv;

int                  get_argc() { return global_argc; }
char const * const * get_argv() { return global_argv; }

Test_suite * get_master_test_suite()
{
    static Test_suite * const suite( MI_TEST_SUITE(MI_TEST_AUTO_SUITE_NAME) );
    return suite;
}

Auto_test_case::Auto_test_case(Test_case * test)
{
    get_master_test_suite()->add(test);
}

}} // MI::TEST

MI::TEST::Test_suite * init_unit_test_suite(int argc, char ** argv)
{
    MI::TEST::global_argc = argc;
    MI::TEST::global_argv = argv;
    return MI::TEST::get_master_test_suite();
}

#endif // BASE_SYSTEM_TEST_AUTO_DRIVER_H
