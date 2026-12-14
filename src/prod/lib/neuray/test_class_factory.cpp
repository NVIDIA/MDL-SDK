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
#include <mi/neuraylib/iattribute_container.h>
#include <mi/neuraylib/ibsdf_measurement.h>
#include <mi/neuraylib/icompiled_material.h>
#include <mi/neuraylib/idatabase.h>
#include <mi/neuraylib/idebug_configuration.h>
#include <mi/neuraylib/iimage.h>
#include <mi/neuraylib/ilightprofile.h>
#include <mi/neuraylib/imaterial_instance.h>
#include <mi/neuraylib/imodule.h>
#include <mi/neuraylib/ineuray.h>
#include <mi/neuraylib/iscope.h>
#include <mi/neuraylib/itexture.h>
#include <mi/neuraylib/itransaction.h>


#include "test_shared.h"

template <typename I>
void test_generic( mi::neuraylib::ITransaction* transaction, const char* class_name)
{
    // test create()

    mi::base::Handle<I> class_( transaction->create<I>( class_name));
    if( !class_)
        std::cerr << "Failed to create instance of class " << class_name << std::endl;
    MI_CHECK( class_);

    // test store(), access() and edit() if it is a scene element and the name does not start with "__"

    mi::base::Handle<mi::neuraylib::IScene_element> scene_element(
        class_.template get_interface<mi::neuraylib::IScene_element>());
    if( scene_element && (class_name[0] != '_') && (class_name[1] != '_')) {

        std::string db_element_name = "instance_of_";
        db_element_name += class_name;

        MI_CHECK_EQUAL( 0, transaction->store( scene_element.get(), db_element_name.c_str()));

        mi::base::Handle<const I> access( transaction->access<I>( db_element_name.c_str()));
        MI_CHECK( access);

        mi::base::Handle<I> edit( transaction->edit<I>( db_element_name.c_str()));
        MI_CHECK( edit);
    }
}

void run_tests( mi::neuraylib::INeuray* neuray)
{
    MI_CHECK_EQUAL( 0, neuray->start());

    {
        mi::base::Handle<mi::neuraylib::IDatabase> database(
            neuray->get_api_component<mi::neuraylib::IDatabase>());
        MI_CHECK( database);

        mi::base::Handle<mi::neuraylib::IScope> global_scope(
            database->get_global_scope());
        MI_CHECK( global_scope);
        MI_CHECK_EQUAL( 0, global_scope->get_privacy_level());

        mi::base::Handle<mi::neuraylib::ITransaction> transaction( global_scope->create_transaction());

        // generic create()/store()/access()/edit() test for API classes with DB counterparts
        test_generic<mi::neuraylib::IAttribute_container>(     transaction.get(), "Attribute_container");
        test_generic<mi::neuraylib::IBsdf_measurement>(        transaction.get(), "Bsdf_measurement");
        test_generic<mi::neuraylib::ICompiled_material>(       transaction.get(), "__Compiled_material");
        test_generic<mi::neuraylib::IImage>(                   transaction.get(), "Image");
        test_generic<mi::neuraylib::ILightprofile>(            transaction.get(), "Lightprofile");
        test_generic<mi::neuraylib::IModule>(                  transaction.get(), "__Module");
        test_generic<mi::neuraylib::ITexture>(                 transaction.get(), "Texture");
        // IFunction_definition and IFunction_call need extra arguments


        MI_CHECK_EQUAL( 0, transaction->commit());
    }

    MI_CHECK_EQUAL( 0, neuray->shutdown());
}

MI_TEST_AUTO_FUNCTION( test_class_factory )
{
    mi::base::Handle<mi::neuraylib::INeuray> neuray( load_and_get_ineuray());
    MI_CHECK( neuray);

    {
        mi::base::Handle<mi::neuraylib::IDebug_configuration> debug_configuration(
            neuray->get_api_component<mi::neuraylib::IDebug_configuration>());
        MI_CHECK_EQUAL( 0, debug_configuration->set_option( "check_serializer_store=1"));
        MI_CHECK_EQUAL( 0, debug_configuration->set_option( "check_serializer_edit=1"));

        run_tests( neuray.get());
        run_tests( neuray.get());
    }

    neuray.reset();
    MI_CHECK( unload());
}

MI_TEST_MAIN_CALLING_TEST_MAIN();

