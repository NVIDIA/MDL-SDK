/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/** \file
 ** \brief
 **/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Regression Test Suite for prod/lib/neuray"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>

#include <mi/base/handle.h>

#include <mi/neuraylib/factory.h>
#include <mi/neuraylib/idatabase.h>
#include <mi/neuraylib/ineuray.h>
#include <mi/neuraylib/iscope.h>

#include "test_shared.h"

void run_tests( mi::neuraylib::INeuray* neuray)
{
    MI_CHECK_EQUAL( 0, neuray->start());

    {
        mi::base::Handle<mi::neuraylib::IDatabase> database(
            neuray->get_api_component<mi::neuraylib::IDatabase>());
        MI_CHECK( database);

        database->lock( 42);
        database->lock( 42);
        MI_CHECK_EQUAL( 0, database->unlock( 42));
        MI_CHECK_EQUAL( 0, database->unlock( 42));
        MI_CHECK_NOT_EQUAL( 0, database->unlock( 42));

        MI_CHECK_NOT_EQUAL( 0, database->unlock( 43));

        MI_CHECK_EQUAL( -1, database->remove_scope( 0));
        MI_CHECK_EQUAL( -1, database->remove_scope( "0"));
        MI_CHECK_EQUAL( -1, database->remove_scope( "-1"));
        MI_CHECK_EQUAL( -1, database->remove_scope( "42"));
        MI_CHECK_EQUAL( -1, database->remove_scope( "foo"));

        MI_CHECK( !database->get_scope( 0));
        mi::base::Handle<mi::neuraylib::IScope> scope( database->get_scope( "0"));
        MI_CHECK( scope);
        MI_CHECK( !database->get_scope( "-1"));
        MI_CHECK( !database->get_scope( "42"));
        MI_CHECK( !database->get_scope( "foo"));
    }

    MI_CHECK_EQUAL( 0, neuray->shutdown());
}

MI_TEST_AUTO_FUNCTION( test_idatabase )
{
    mi::base::Handle<mi::neuraylib::INeuray> neuray( load_and_get_ineuray());
    MI_CHECK( neuray);

    run_tests( neuray.get());
    run_tests( neuray.get());

    neuray.reset();
    MI_CHECK( unload());
}

MI_TEST_MAIN_CALLING_TEST_MAIN();

