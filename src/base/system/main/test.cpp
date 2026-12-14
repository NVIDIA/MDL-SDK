/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief  module system test suite

#include "pch.h"
#include "test_module_api.h"
#include "access_module.h"

#define MI_TEST_AUTO_SUITE_NAME "Module System Regression Tests (all implementations)"
#include <base/system/test/i_test_auto_driver.h>

MI_TEST_AUTO_FUNCTION( verify_that_in_place_constructed_access_has_status_initialized )
{
    MI::SYSTEM::Access_module<Test_module> module(false);
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_INITIALIZED);
    module.reset();
}

MI_TEST_AUTO_FUNCTION( verify_that_default_constructed_access_has_status_uninitialized )
{
    MI::SYSTEM::Access_module<Test_module> module;
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_UNINITIALIZED);
}

MI_TEST_AUTO_FUNCTION( verify_that_a_reset_access_has_status_uninitialized )
{
    MI::SYSTEM::Access_module<Test_module> module(false);
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_INITIALIZED);
    module.reset();
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_UNINITIALIZED);
}

MI_TEST_AUTO_FUNCTION( verify_that_the_same_module_can_be_accessed_twice )
{
    MI::SYSTEM::Access_module<Test_module> module1(false);
    MI_CHECK_EQUAL(module1.get_status(), MI::SYSTEM::MODULE_STATUS_INITIALIZED);

    MI::SYSTEM::Access_module<Test_module> module2(false);
    MI_CHECK_EQUAL(module2.get_status(), MI::SYSTEM::MODULE_STATUS_INITIALIZED);
    module1.reset();
    module2.reset();
}

MI_TEST_AUTO_FUNCTION( verify_that_reusing_an_access_does_not_require_reset )
{
    MI::SYSTEM::Access_module<Test_module> module;
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_UNINITIALIZED);

    module.set();
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_INITIALIZED);

    module.set();
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_INITIALIZED);

    module.reset();
    module.reset();
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_UNINITIALIZED);
}

MI_TEST_AUTO_FUNCTION( verify_that_implementation_1_can_be_run )
{
    MI::SYSTEM::Access_module<Test_module> module;
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_UNINITIALIZED);

    MI_CHECK_EQUAL(Test_module::n_impl1_runs, 0u);

    module.set();
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_INITIALIZED);
    module->run();

    MI_CHECK_EQUAL(Test_module::n_impl1_runs, 1u);

    module.set();
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_INITIALIZED);
    module->run();

    MI_CHECK_EQUAL(Test_module::n_impl1_runs, 2u);

    module.reset();
    module.reset();
}
