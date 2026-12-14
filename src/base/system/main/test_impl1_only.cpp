/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief  module system test suite

#include "pch.h"
#include "test_module_api.h"
#include "access_module.h"

#define MI_TEST_AUTO_SUITE_NAME "Module System Regression Tests (implementation 1 only)"
#include <base/system/test/i_test_auto_driver.h>

MI_TEST_AUTO_FUNCTION( require_implementation_1_to_be_available )
{
    MI::SYSTEM::Access_module<Test_module> module(false);
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_INITIALIZED);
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

    module.reset();
    MI_CHECK_EQUAL(module.get_status(), MI::SYSTEM::MODULE_STATUS_UNINITIALIZED);
}
