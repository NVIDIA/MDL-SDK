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

#include <mi/neuraylib/idebug_configuration.h>
#include <mi/neuraylib/ineuray.h>
#include <mi/neuraylib/imdl_configuration.h>
#include <mi/neuraylib/imdl_entity_resolver.h>
#include <mi/neuraylib/istring.h>
#include <mi/neuraylib/idatabase.h>
#include <mi/neuraylib/iscope.h>
#include <mi/neuraylib/itransaction.h>
#include <mi/neuraylib/imdl_factory.h>
#include <mi/neuraylib/imdl_impexp_api.h>
#include <mi/neuraylib/imdl_execution_context.h>

#include "test_shared.h"

MI_TEST_AUTO_FUNCTION( test_imdl_configuration )
{
    mi::base::Handle<mi::neuraylib::INeuray> neuray( load_and_get_ineuray());
    MI_CHECK( neuray);

    {
        mi::base::Handle<mi::neuraylib::IDebug_configuration> debug_configuration(
            neuray->get_api_component<mi::neuraylib::IDebug_configuration>());

        mi::base::Handle<mi::neuraylib::IMdl_configuration> mdl_configuration(
            neuray->get_api_component<mi::neuraylib::IMdl_configuration>());

        std::string path;
        mi::base::Handle<const mi::IString> string;

        // check default paths
        MI_CHECK_EQUAL( 0, mdl_configuration->get_mdl_paths_length());

        string = mdl_configuration->get_mdl_path( 0);
        MI_CHECK( !string);

        MI_CHECK_EQUAL( 0, mdl_configuration->get_resource_paths_length());

        string = mdl_configuration->get_resource_path( 0);
        MI_CHECK( !string);

        // clear default paths (such that the first added path has index 0)
        mdl_configuration->clear_resource_paths();

        MI_CHECK_EQUAL( 0, mdl_configuration->get_mdl_paths_length());
        MI_CHECK_EQUAL( 0, mdl_configuration->get_resource_paths_length());

        // add and check shader paths
        MI_CHECK_EQUAL( -2, mdl_configuration->add_mdl_path( "/non-existing"));
        debug_configuration->set_option( "allow_invalid_search_paths=1");
        MI_CHECK_EQUAL( -2, mdl_configuration->add_mdl_path( "/non-existing"));
        MI_CHECK_EQUAL( 0, mdl_configuration->remove_mdl_path( "/non-existing"));
        debug_configuration->set_option( "allow_invalid_search_paths=0");
        MI_CHECK_EQUAL( -2, mdl_configuration->add_mdl_path( "/non-existing"));

        path = MI::TEST::mi_src_path( "base/system/main");
        MI_CHECK_EQUAL( 0, mdl_configuration->add_mdl_path( path.c_str()));
        MI_CHECK_EQUAL( 1, mdl_configuration->get_mdl_paths_length());
        string = mdl_configuration->get_mdl_path( 0);
        MI_CHECK( string);
        MI_CHECK( string->get_c_str());
        MI_CHECK_EQUAL_CSTR( string->get_c_str(), path.c_str());
        string = mdl_configuration->get_mdl_path( 1);
        MI_CHECK( !string);

        path = MI::TEST::mi_src_path( "base/system/version");
        MI_CHECK_EQUAL( 0, mdl_configuration->add_mdl_path( path.c_str()));
        MI_CHECK_EQUAL( 2, mdl_configuration->get_mdl_paths_length());

        MI_CHECK_EQUAL( 0, mdl_configuration->remove_mdl_path( path.c_str()));
        MI_CHECK_EQUAL( 1, mdl_configuration->get_mdl_paths_length());

        mdl_configuration->clear_mdl_paths();
        MI_CHECK_EQUAL( 0, mdl_configuration->get_mdl_paths_length());

        // add and check resource paths

        path = MI::TEST::mi_src_path( "base/system/test");
        MI_CHECK_EQUAL( 0, mdl_configuration->add_resource_path( path.c_str()));
        MI_CHECK_EQUAL( 1, mdl_configuration->get_resource_paths_length());

        string = mdl_configuration->get_resource_path( 0);
        MI_CHECK( string);
        MI_CHECK( string->get_c_str());
        MI_CHECK_EQUAL_CSTR( string->get_c_str(), path.c_str());
        string = mdl_configuration->get_resource_path( 1);
        MI_CHECK( !string);

        path = MI::TEST::mi_src_path( "base/data/db");
        MI_CHECK_EQUAL( 0, mdl_configuration->add_resource_path( path.c_str()));
        MI_CHECK_EQUAL( 2, mdl_configuration->get_resource_paths_length());

        MI_CHECK_EQUAL( 0, mdl_configuration->remove_resource_path( path.c_str()));
        MI_CHECK_EQUAL( 1, mdl_configuration->get_resource_paths_length());

        mdl_configuration->clear_resource_paths();
        MI_CHECK_EQUAL( 0, mdl_configuration->get_resource_paths_length());

        // check various settings

        MI_CHECK_EQUAL( true, mdl_configuration->get_implicit_cast_enabled());
        MI_CHECK_EQUAL( 0, mdl_configuration->set_implicit_cast_enabled( false));
        MI_CHECK_EQUAL( false, mdl_configuration->get_implicit_cast_enabled());

        MI_CHECK_EQUAL( false, mdl_configuration->get_expose_names_of_let_expressions());
        MI_CHECK_EQUAL( 0, mdl_configuration->set_expose_names_of_let_expressions( true));
        MI_CHECK_EQUAL( true, mdl_configuration->get_expose_names_of_let_expressions());

        MI_CHECK_EQUAL( mi::neuraylib::IType::MK_VARYING,
            mdl_configuration->get_material_ior_frequency());
        MI_CHECK_EQUAL( 0,
            mdl_configuration->set_material_ior_frequency( mi::neuraylib::IType::MK_UNIFORM));
        MI_CHECK_EQUAL( mi::neuraylib::IType::MK_UNIFORM,
            mdl_configuration->get_material_ior_frequency());
        MI_CHECK_EQUAL( -2,
            mdl_configuration->set_material_ior_frequency( mi::neuraylib::IType::MK_NONE));

        // start neuray

        mi::base::Handle<mi::neuraylib::IMdl_entity_resolver> resolver(
            mdl_configuration->get_entity_resolver());
        MI_CHECK( !resolver);

        MI_CHECK_EQUAL( 0, neuray->start());

        resolver = mdl_configuration->get_entity_resolver();
        MI_CHECK( resolver);

        mi::base::Handle<mi::neuraylib::IMdl_entity_resolver> builtin_resolver(
            mdl_configuration->get_builtin_entity_resolver());
        MI_CHECK( builtin_resolver);
        mi::neuraylib::IMdl_entity_resolver* builtin_resolver_pointer = builtin_resolver.get();
        mdl_configuration->set_entity_resolver( builtin_resolver.get());
        builtin_resolver.reset();
        resolver = mdl_configuration->get_entity_resolver();
        MI_CHECK_EQUAL( resolver.get(), builtin_resolver_pointer);

        mdl_configuration->set_entity_resolver( nullptr);
        resolver = mdl_configuration->get_entity_resolver();
        MI_CHECK( resolver);

        mi::base::Handle<mi::neuraylib::IDatabase> database(
            neuray->get_api_component<mi::neuraylib::IDatabase>());
        mi::base::Handle<mi::neuraylib::IScope> scope( database->get_global_scope());
        mi::base::Handle<mi::neuraylib::ITransaction> transaction( scope->create_transaction());

        // these settings cannot be changed after startup

        MI_CHECK_EQUAL( -1, mdl_configuration->set_implicit_cast_enabled( true));
        MI_CHECK_EQUAL( false, mdl_configuration->get_implicit_cast_enabled());

        MI_CHECK_EQUAL( -1, mdl_configuration->set_expose_names_of_let_expressions( false));
        MI_CHECK_EQUAL( true, mdl_configuration->get_expose_names_of_let_expressions());

        MI_CHECK_EQUAL( -1,
            mdl_configuration->set_material_ior_frequency( mi::neuraylib::IType::MK_VARYING));
        MI_CHECK_EQUAL( mi::neuraylib::IType::MK_UNIFORM,
            mdl_configuration->get_material_ior_frequency());

        // verify that the material.ior field is uniform

        mi::base::Handle<mi::neuraylib::IMdl_impexp_api> mdl_impexp_api(
            neuray->get_api_component<mi::neuraylib::IMdl_impexp_api>());
        mi::base::Handle<mi::neuraylib::IMdl_factory> mdl_factory(
            neuray->get_api_component<mi::neuraylib::IMdl_factory>());
        mi::base::Handle<mi::neuraylib::IMdl_execution_context> context(
            mdl_factory->create_execution_context());
        mi::Sint32 result = mdl_impexp_api->load_module(
            transaction.get(), "::%3Cbuiltins%3E", context.get());
        MI_CHECK_CTX( context);
        MI_CHECK_EQUAL( result, 0);
        mi::base::Handle<mi::neuraylib::IType_factory> tf(
            mdl_factory->create_type_factory( transaction.get()));
        mi::base::Handle<const mi::neuraylib::IType_struct> std_mat(
            tf->get_predefined_struct( mi::neuraylib::IType_struct::SID_MATERIAL));
        mi::Size index_ior = std_mat->find_field( "ior");
        mi::base::Handle<const mi::neuraylib::IType> std_mat_ior(
            std_mat->get_field_type( index_ior));
        MI_CHECK_EQUAL( std_mat_ior->get_all_type_modifiers(), mi::neuraylib::IType::MK_UNIFORM);

        // check path settings again

        MI_CHECK_EQUAL( 0, mdl_configuration->get_mdl_paths_length());
        MI_CHECK_EQUAL( 0, mdl_configuration->get_resource_paths_length());

        // add another mdl path

        path = MI::TEST::mi_src_path( "base/data/dblight");
        MI_CHECK_EQUAL( 0, mdl_configuration->add_mdl_path( path.c_str()));
        MI_CHECK_LESS_OR_EQUAL( 1, mdl_configuration->get_mdl_paths_length());

        // add another resource path

        path = MI::TEST::mi_src_path( "base/data/thread_pool");
        MI_CHECK_EQUAL( 0, mdl_configuration->add_resource_path( path.c_str()));
        MI_CHECK_LESS_OR_EQUAL( 1, mdl_configuration->get_resource_paths_length());

        transaction->commit();
    }

    MI_CHECK_EQUAL( 0, neuray->shutdown());

    neuray.reset();
    MI_CHECK( unload());
}

MI_TEST_MAIN_CALLING_TEST_MAIN();

