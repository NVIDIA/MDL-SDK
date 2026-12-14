/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/** \file
 ** \brief Test driver for mi_factory
 **/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Regression Test Suite for prod/lib/neuray"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>

#include <mi/base/handle.h>

#include <mi/neuraylib/factory.h>
#include <mi/neuraylib/ineuray.h>

#include "test_shared.h"

void run_tests( mi::neuraylib::INeuray* neuray)
{
    mi::Sint32 result = 0;

    result = neuray->start();
    MI_CHECK_EQUAL( 0, result);

    result = neuray->shutdown();
    MI_CHECK_EQUAL( 0, result);
}

void load_test_unload()
{
    mi::base::Handle<mi::neuraylib::INeuray> neuray( load_and_get_ineuray());
    MI_CHECK( neuray);

    run_tests( neuray.get());
    run_tests( neuray.get());

    neuray.reset();
    MI_CHECK( unload());
}

MI_TEST_AUTO_FUNCTION( test_neuray_factory )
{
    load_test_unload();
    load_test_unload();
}

MI_TEST_MAIN_CALLING_TEST_MAIN();

