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

#include <string>

#include <mi/base/handle.h>

#include <mi/neuraylib/factory.h>
#include <mi/neuraylib/iarray.h>
#include <mi/neuraylib/iattribute_container.h>
#include <mi/neuraylib/idatabase.h>
#include <mi/neuraylib/iimage.h>
#include <mi/neuraylib/ineuray.h>
#include <mi/neuraylib/iref.h>
#include <mi/neuraylib/iscope.h>
#include <mi/neuraylib/istring.h>
#include <mi/neuraylib/itexture.h>
#include <mi/neuraylib/itransaction.h>

#include "test_shared.h"

void store_attribute_container(
    mi::neuraylib::ITransaction* transaction,
    const char* name,
    const char* reference_1,
    const char* reference_2 = nullptr)
{
    mi::base::Handle<mi::neuraylib::IAttribute_container> container(
        transaction->create<mi::neuraylib::IAttribute_container>( "Attribute_container"));

    mi::base::Handle<mi::IRef> ref_1(
        container->create_attribute<mi::IRef>( "reference_1", "Ref"));
    MI_CHECK_EQUAL( 0, ref_1->set_reference( reference_1));

    if( reference_2) {
        mi::base::Handle<mi::IRef> ref_2(
            container->create_attribute<mi::IRef>( "reference_2", "Ref"));
        MI_CHECK_EQUAL( 0, ref_2->set_reference( reference_2));
    }

    MI_CHECK_EQUAL( 0, transaction->store( container.get(), name));
}

void run_tests( mi::neuraylib::INeuray* neuray)
{
    MI_CHECK_EQUAL( 0, neuray->start());

    {

        mi::base::Handle<mi::neuraylib::IDatabase> database(
            neuray->get_api_component<mi::neuraylib::IDatabase>());
        mi::base::Handle<mi::neuraylib::IScope> scope( database->get_global_scope());

        mi::base::Handle<mi::neuraylib::ITransaction> transaction;

        // check abort() / get_id()
        transaction = scope->create_transaction();
        MI_CHECK_NOT_EQUAL( nullptr, transaction->get_id());
        MI_CHECK( transaction->is_open());
        transaction->abort();
        MI_CHECK( !transaction->is_open());

        // check commit / get_id()
        transaction = scope->create_transaction();
        MI_CHECK_NOT_EQUAL( nullptr, transaction->get_id());
        MI_CHECK( transaction->is_open());
        MI_CHECK_EQUAL( 0, transaction->commit());
        MI_CHECK( !transaction->is_open());

        constexpr auto compression_1 = mi::neuraylib::TEXTURE_NO_COMPRESSION;
        constexpr auto compression_2 = mi::neuraylib::TEXTURE_MEDIUM_COMPRESSION;
        constexpr auto compression_3 = mi::neuraylib::TEXTURE_HIGH_COMPRESSION;

        // handles to texture
        mi::base::Handle<mi::neuraylib::ITexture> texture;
        mi::base::Handle<const mi::neuraylib::ITexture> c_texture1;
        mi::base::Handle<const mi::neuraylib::ITexture> c_texture2;
        mi::base::Handle<mi::neuraylib::ITexture> m_texture1;
        mi::base::Handle<mi::neuraylib::ITexture> m_texture2;
        mi::base::Handle<mi::neuraylib::ITexture> m_texture3;

        {
            // check that access() before an edit() does NOT see the changes
            transaction = scope->create_transaction();

            texture = transaction->create<mi::neuraylib::ITexture>( "Texture");
            texture->set_compression( compression_1);
            MI_CHECK_EQUAL( 0, transaction->store( texture.get(), "dummy"));
            texture.reset();

            c_texture1 = transaction->access<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, c_texture1->get_compression());

            m_texture1 = transaction->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, m_texture1->get_compression());

            m_texture1->set_compression( compression_2);

            MI_CHECK_EQUAL( compression_1, c_texture1->get_compression());
            MI_CHECK_EQUAL( compression_2, m_texture1->get_compression());

            c_texture1.reset();
            m_texture1.reset();
            c_texture2.reset();
            transaction->commit();
        }
        {
            // check that access() during an active edit() does see the changes
            transaction = scope->create_transaction();

            texture = transaction->create<mi::neuraylib::ITexture>( "Texture");
            texture->set_compression( compression_1);
            MI_CHECK_EQUAL( 0, transaction->store( texture.get(), "dummy"));
            texture.reset();

            m_texture1 = transaction->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, m_texture1->get_compression());

            c_texture1 = transaction->access<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, c_texture1->get_compression());

            m_texture1->set_compression( compression_2);

            c_texture2 = transaction->access<mi::neuraylib::ITexture>( "dummy");

            MI_CHECK_EQUAL( compression_2, m_texture1->get_compression());
            MI_CHECK_EQUAL( compression_2, c_texture1->get_compression());
            MI_CHECK_EQUAL( compression_2, c_texture2->get_compression());

            m_texture1.reset();
            c_texture1.reset();
            c_texture2.reset();
            transaction->commit();
        }
        {
            // check that edit() during an active edit() does NOT see the changes
            transaction = scope->create_transaction();

            texture = transaction->create<mi::neuraylib::ITexture>( "Texture");
            texture->set_compression( compression_1);
            MI_CHECK_EQUAL( 0, transaction->store( texture.get(), "dummy"));
            texture.reset();

            m_texture1 = transaction->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, m_texture1->get_compression());

            m_texture2 = transaction->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, m_texture2->get_compression());

            m_texture1->set_compression( compression_2);

            m_texture3 = transaction->edit<mi::neuraylib::ITexture>( "dummy");

            MI_CHECK_EQUAL( compression_2, m_texture1->get_compression());
            MI_CHECK_EQUAL( compression_1, m_texture2->get_compression());
            MI_CHECK_EQUAL( compression_1, m_texture3->get_compression());

            m_texture1.reset();
            m_texture2.reset();
            m_texture3.reset();
            transaction->commit();
        }
        {
            // check that the last created, not released edit() wins: release in creation order
            transaction = scope->create_transaction();

            texture = transaction->create<mi::neuraylib::ITexture>( "Texture");
            texture->set_compression( compression_1);
            MI_CHECK_EQUAL( 0, transaction->store( texture.get(), "dummy"));
            texture.reset();

            m_texture1 = transaction->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, m_texture1->get_compression());

            m_texture2 = transaction->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, m_texture2->get_compression());

            m_texture1->set_compression( compression_2);
            m_texture2->set_compression( compression_3);
            m_texture1.reset();
            m_texture2.reset();

            c_texture1 = transaction->access<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_3, c_texture1->get_compression());

            c_texture1.reset();
            transaction->commit();
        }
        {
            // check that the last created, not released edit() wins: release in reverse creation
            // order
            transaction = scope->create_transaction();

            texture = transaction->create<mi::neuraylib::ITexture>( "Texture");
            texture->set_compression( compression_1);
            MI_CHECK_EQUAL( 0, transaction->store( texture.get(), "dummy"));
            texture.reset();

            m_texture1 = transaction->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, m_texture1->get_compression());

            m_texture2 = transaction->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, m_texture2->get_compression());

            m_texture1->set_compression( compression_2);
            m_texture2->set_compression( compression_3);
            m_texture2.reset();
            m_texture1.reset();

            c_texture1 = transaction->access<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_3, c_texture1->get_compression());

            c_texture1.reset();
            transaction->commit();
        }

        mi::base::Handle<mi::neuraylib::ITransaction> transaction1;
        mi::base::Handle<mi::neuraylib::ITransaction> transaction2;

        {
            // check that the last started, not committed transaction wins: commit in start order
            transaction = scope->create_transaction();
            texture = transaction->create<mi::neuraylib::ITexture>( "Texture");
            texture->set_compression( compression_1);
            MI_CHECK_EQUAL( 0, transaction->store( texture.get(), "dummy"));
            texture.reset();
            transaction->commit();

            transaction1 = scope->create_transaction();
            transaction2 = scope->create_transaction();

            m_texture1 = transaction1->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, m_texture1->get_compression());
            m_texture2 = transaction2->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, m_texture2->get_compression());

            m_texture1->set_compression( compression_2);
            m_texture2->set_compression( compression_3);
            m_texture1.reset();
            m_texture2.reset();

            transaction1->commit();
            transaction2->commit();

            transaction = scope->create_transaction();

            m_texture1 = transaction->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_3, m_texture1->get_compression());
            m_texture1->set_compression( compression_1);
            m_texture1.reset();

            transaction->commit();
        }
        {
            // check that the last started, not committed transaction wins: commit in reverse start
            // order
            transaction = scope->create_transaction();
            texture = transaction->create<mi::neuraylib::ITexture>( "Texture");
            texture->set_compression( compression_1);
            MI_CHECK_EQUAL( 0, transaction->store( texture.get(), "dummy"));
            texture.reset();
            transaction->commit();

            transaction1 = scope->create_transaction();
            transaction2 = scope->create_transaction();

            m_texture1 = transaction1->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, m_texture1->get_compression());
            m_texture2 = transaction2->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_1, m_texture2->get_compression());

            m_texture1->set_compression( compression_2);
            m_texture2->set_compression( compression_3);
            m_texture1.reset();
            m_texture2.reset();

            transaction2->commit();
            transaction1->commit();

            transaction = scope->create_transaction();

            m_texture1 = transaction->edit<mi::neuraylib::ITexture>( "dummy");
            MI_CHECK_EQUAL( compression_3, m_texture1->get_compression());
            m_texture1->set_compression( compression_1);
            m_texture1.reset();

            transaction->commit();
        }
        {
            // check storing elements under names eligible for GC

            transaction = scope->create_transaction();
            {
                // Create "texture" referencing "image". Flag "image" for removal.
                mi::base::Handle image( transaction->create<mi::neuraylib::IImage>( "Image"));
                MI_CHECK_EQUAL( 0, transaction->store( image.get(), "image"));
                MI_CHECK_EQUAL( 0, transaction->remove( "image"));

                mi::base::Handle texture2(
                    transaction->create<mi::neuraylib::ITexture>( "Texture"));
                MI_CHECK_EQUAL( 0, texture2->set_image( "image"));
                MI_CHECK_EQUAL( 0, transaction->store( texture2.get(), "texture"));
            }
            transaction->commit();
            transaction = scope->create_transaction();
            {
                // Flag "texture" for removal.
                MI_CHECK_EQUAL( 0, transaction->remove( "texture"));
            }
            transaction->commit();
            // "texture" is now eligible for GC, "image" not yet, but will become eligible as
            // soon as "texture" is garbage collected.
            transaction = scope->create_transaction();
            {
                // Store new element under "image".
                mi::base::Handle image( transaction->create<mi::neuraylib::IImage>( "Image"));
                MI_CHECK_EQUAL( 0, transaction->store( image.get(), "image"));

                // Two cases are possible here (not easily distinguishable via the API):
                // - the GC did not yet process "image", and just a new version was stored above
                //   (which inherited the removal flag)
                // - the GC did already process "image", and a new tag was allocated

                // Invoke the synchronous GC (instead of a delay to let the potentially
                // asynchronous GC run).
                database->garbage_collection();

                // Access the version just stored above under "image".
                mi::base::Handle test( transaction->access<mi::neuraylib::IImage>( "image"));
                MI_CHECK( test);
            }
            transaction->commit();
        }
        {
            // test list_elements()
            transaction = scope->create_transaction();
            MI_CHECK( transaction);

            mi::base::Handle<mi::neuraylib::IImage> image(
                transaction->create<mi::neuraylib::IImage>( "Image"));
            MI_CHECK_EQUAL( 0, transaction->store( image.get(), "diamond_image"));
            image.reset();
            store_attribute_container( transaction.get(), "diamond_branch_left", "diamond_image");
            store_attribute_container( transaction.get(), "diamond_branch_right", "diamond_image");
            store_attribute_container(
                transaction.get(), "diamond_root", "diamond_branch_left", "diamond_branch_right");

            mi::base::Handle<mi::IArray> result;
            result = transaction->list_elements( "non-existent");
            MI_CHECK( !result);

            result = transaction->list_elements( "diamond_root");
            MI_CHECK( result);
            MI_CHECK_EQUAL( 4, result->get_length());

            mi::Size image_count = 0;
            mi::Size left_count = 0;
            mi::Size right_count = 0;
            mi::Size root_count = 0;
            mi::Size image_index = 0;
            mi::Size left_index = 0;
            mi::Size right_index = 0;
            mi::Size root_index = 0;

            for( mi::Size i = 0; i < result->get_length(); ++i) {
                mi::base::Handle<const mi::IString> element(
                    result->get_element<mi::IString>( i));
                MI_CHECK( element);
                std::string name = element->get_c_str();
                if( name == "diamond_image") {
                    ++image_count;
                    image_index = i;
                } else if( name == "diamond_branch_left") {
                    ++left_count;
                    left_index = i;
                } else if( name == "diamond_branch_right") {
                    ++right_count;
                    right_index = i;
                } else if( name == "diamond_root") {
                    ++root_count;
                    root_index = i;
                }
            }

            MI_CHECK_EQUAL( 1, image_count);
            MI_CHECK_EQUAL( 1, left_count);
            MI_CHECK_EQUAL( 1, right_count);
            MI_CHECK_EQUAL( 1, root_count);
            MI_CHECK( image_index < left_index);
            MI_CHECK( image_index < right_index);
            MI_CHECK( left_index < root_index);
            MI_CHECK( right_index < root_index);

            result = transaction->list_elements( "diamond_root", "branch");
            MI_CHECK( result);
            MI_CHECK_EQUAL( 2, result->get_length());

            result = transaction->list_elements( "diamond_root", "pattern_does_not_occur");
            MI_CHECK( result);
            MI_CHECK_EQUAL( 0, result->get_length());

            {
                mi::base::Handle<mi::IString> image_type(
                    transaction->create<mi::IString>( "String"));
                image_type->set_c_str( "Image");
                mi::base::Handle<mi::IArray> type_names(
                    transaction->create<mi::IArray>( "String[1]"));
                MI_CHECK_EQUAL( 0, type_names->set_element( 0, image_type.get()));

                result = transaction->list_elements(
                    "diamond_root", nullptr, type_names.get());
                MI_CHECK( result);
                MI_CHECK_EQUAL( 1, result->get_length());
                mi::base::Handle<const mi::IString> element(
                    result->get_element<mi::IString>( 0));
                MI_CHECK( element);
                MI_CHECK_EQUAL_CSTR( element->get_c_str(), "diamond_image");
            }

            MI_CHECK_EQUAL( 0, transaction->commit());
        }
    }

    MI_CHECK_EQUAL( 0, neuray->shutdown());
}

MI_TEST_AUTO_FUNCTION( test_itransaction )
{
    mi::base::Handle<mi::neuraylib::INeuray> neuray( load_and_get_ineuray());
    MI_CHECK( neuray);

    {
        run_tests( neuray.get());
        run_tests( neuray.get());
    }

    neuray.reset();
    MI_CHECK( unload());
}

MI_TEST_MAIN_CALLING_TEST_MAIN();

