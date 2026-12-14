/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Regression Test Suite for io/scene/texture"
#define MI_TEST_IMPLEMENT_TEST_MAIN_INSTEAD_OF_MAIN

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>

#include "i_texture.h"

#include <mi/base/handle.h>
#include <mi/neuraylib/icanvas.h>

#include <base/data/db/i_db_database.h>
#include <base/data/db/i_db_scope.h>
#include <base/data/db/i_db_transaction.h>
#include <base/data/serial/i_serial_buffer_serializer.h>
#include <base/system/main/access_module.h>

#include <io/image/image/i_image.h>
#include <io/image/image/i_image_mipmap.h>
#include <io/scene/dbimage/i_dbimage.h>
#include <io/scene/mdl_elements/test_shared.h>

using namespace MI;

MI_TEST_AUTO_FUNCTION( test_color_space_factories_and_projection )
{
    TEXTURE::Color_space default_color_space;
    TEXTURE::Color_space legacy = TEXTURE::Color_space::create_legacy();
    TEXTURE::Color_space lin_rec709 = TEXTURE::Color_space::create_lin_rec709();
    TEXTURE::Color_space srgb_rec709 = TEXTURE::Color_space::create_srgb_rec709();
    TEXTURE::Color_space g22_rec709 = TEXTURE::Color_space::create_g22_rec709();
    TEXTURE::Color_space gamma18 = TEXTURE::Color_space::create_from_gamma( 1.8f);
    TEXTURE::Color_space metadata = TEXTURE::Color_space::create_metadata();
    TEXTURE::Color_space data = TEXTURE::Color_space::create_data();

    // Basic construction, recognition, and gamma-only compatibility projection.
    MI_CHECK( !TEXTURE::Color_space::create_from_interface( nullptr));
    MI_CHECK( TEXTURE::Color_space::create_from_gamma(
        IMAGE::COLOR_SPACE_GAMMA_DATA) == legacy);
    MI_CHECK( TEXTURE::Color_space::create_from_gamma(
        IMAGE::COLOR_SPACE_GAMMA_LINEAR) == lin_rec709);
    MI_CHECK( TEXTURE::Color_space::create_from_gamma(
        IMAGE::COLOR_SPACE_GAMMA_G22) == g22_rec709);
    MI_CHECK( g22_rec709.is_g22_rec709());
    MI_CHECK_EQUAL_CSTR(
        g22_rec709.origin_identifier.c_str(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709);
    std::string g22_db_name = g22_rec709.get_db_name_component();
    MI_CHECK_EQUAL_CSTR(
        g22_db_name.c_str(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709);
    MI_CHECK( !srgb_rec709.is_g22_rec709());

    MI_CHECK( default_color_space == data);
    MI_CHECK_EQUAL_CSTR( default_color_space.origin_identifier.c_str(),
        IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_DATA);
    MI_CHECK_EQUAL( default_color_space.project_to_gamma(), IMAGE::COLOR_SPACE_GAMMA_DATA);

    MI_CHECK( legacy.is_legacy());
    MI_CHECK( !legacy.is_lin_rec709());
    MI_CHECK( !legacy.is_srgb_rec709());
    MI_CHECK( !legacy.is_metadata());
    MI_CHECK( !legacy.is_data());
    MI_CHECK_EQUAL_CSTR(
        legacy.origin_identifier.c_str(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LEGACY);
    MI_CHECK_EQUAL( legacy.project_to_gamma(), IMAGE::COLOR_SPACE_GAMMA_DATA);

    MI_CHECK( metadata.is_metadata());
    MI_CHECK( !metadata.is_legacy());
    MI_CHECK_EQUAL_CSTR(
        metadata.origin_identifier.c_str(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_METADATA);
    MI_CHECK_EQUAL( metadata.project_to_gamma(), IMAGE::COLOR_SPACE_GAMMA_DATA);

    MI_CHECK( data.is_data());
    MI_CHECK( !data.is_legacy());
    MI_CHECK_EQUAL_CSTR(
        data.origin_identifier.c_str(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_DATA);
    MI_CHECK_EQUAL( data.project_to_gamma(), IMAGE::COLOR_SPACE_GAMMA_DATA);

    MI_CHECK( lin_rec709.is_lin_rec709());
    MI_CHECK( !lin_rec709.is_srgb_rec709());
    MI_CHECK_EQUAL_CSTR(
        lin_rec709.origin_identifier.c_str(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709);
    MI_CHECK_EQUAL( lin_rec709.project_to_gamma(), IMAGE::COLOR_SPACE_GAMMA_LINEAR);

    MI_CHECK( srgb_rec709.is_srgb_rec709());
    MI_CHECK( !srgb_rec709.is_lin_rec709());
    MI_CHECK_EQUAL_CSTR(
        srgb_rec709.origin_identifier.c_str(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709);
    MI_CHECK_EQUAL(
        srgb_rec709.project_to_gamma(), IMAGE::COLOR_SPACE_GAMMA_PROJECTION_SRGB);

    MI_CHECK( !gamma18.is_legacy());
    MI_CHECK( !gamma18.is_lin_rec709());
    MI_CHECK( !gamma18.is_srgb_rec709());
    MI_CHECK( !gamma18.is_metadata());
    MI_CHECK( !gamma18.is_data());
    MI_CHECK( gamma18.origin_identifier.empty());
    MI_CHECK_EQUAL( gamma18.gamma, 1.8f);
    MI_CHECK_EQUAL( gamma18.project_to_gamma(), 1.8f);
    MI_CHECK_EQUAL(
        gamma18.dump(), "0.64/0.33/0.3/0.6/0.15/0.06/0.3127/0.329/1.8/0/0.3127/0.329/");
}

MI_TEST_AUTO_FUNCTION( test_color_space_interface_roundtrip )
{
    TEXTURE::Color_space lin_rec709 = TEXTURE::Color_space::create_lin_rec709();
    TEXTURE::Color_space srgb_rec709 = TEXTURE::Color_space::create_srgb_rec709();
    TEXTURE::Color_space g22_rec709 = TEXTURE::Color_space::create_g22_rec709();
    TEXTURE::Color_space gamma18 = TEXTURE::Color_space::create_from_gamma( 1.8f);
    TEXTURE::Color_space metadata = TEXTURE::Color_space::create_metadata();
    TEXTURE::Color_space legacy = TEXTURE::Color_space::create_legacy();
    TEXTURE::Color_space data = TEXTURE::Color_space::create_data();

    // The texture value type owns conversion to and from the IMAGE interface. Check lossless
    // round trips here; detailed interface member behavior belongs to io/image/image.
    TEXTURE::Color_space roundtrip_values[] = {
        lin_rec709, srgb_rec709, g22_rec709, gamma18, metadata, legacy, data };
    for( const TEXTURE::Color_space& value: roundtrip_values) {
        mi::base::Handle<mi::neuraylib::IColor_space> interface_value(
            value.create_interface());
        MI_CHECK( interface_value);
        std::optional<TEXTURE::Color_space> roundtrip
            = TEXTURE::Color_space::create_from_interface( interface_value.get());
        MI_CHECK( roundtrip);
        MI_CHECK( roundtrip.value() == value);
        MI_CHECK_EQUAL( roundtrip->origin_identifier, value.origin_identifier);
    }

    TEXTURE::Color_space adapted = gamma18;
    adapted.adaptation_white_point = { 0.3457f, 0.3585f };
    mi::base::Handle<mi::neuraylib::IColor_space> adapted_interface( adapted.create_interface());
    MI_CHECK( adapted_interface);
    auto adapted_roundtrip = TEXTURE::Color_space::create_from_interface( adapted_interface.get());
    MI_CHECK( adapted_roundtrip && *adapted_roundtrip == adapted);

    TEXTURE::Color_space biased = gamma18;
    biased.linear_bias = 0.01f;
    MI_CHECK_EQUAL( biased.project_to_gamma(), IMAGE::COLOR_SPACE_GAMMA_PROJECTION_SRGB);

    mi::base::Handle<mi::neuraylib::IColor_space> biased_interface( biased.create_interface());
    MI_CHECK( biased_interface);
    MI_CHECK_EQUAL( biased_interface->get_linear_bias(), 0.01f);
    MI_CHECK( !biased_interface->get_origin_identifier());
}

MI_TEST_AUTO_FUNCTION( test_color_space_identity_and_db_names )
{
    TEXTURE::Color_space lin_rec709 = TEXTURE::Color_space::create_lin_rec709();
    TEXTURE::Color_space srgb_rec709 = TEXTURE::Color_space::create_srgb_rec709();
    TEXTURE::Color_space gamma18 = TEXTURE::Color_space::create_from_gamma( 1.8f);
    TEXTURE::Color_space metadata = TEXTURE::Color_space::create_metadata();
    TEXTURE::Color_space legacy = TEXTURE::Color_space::create_legacy();
    TEXTURE::Color_space data = TEXTURE::Color_space::create_data();

    TEXTURE::Color_space other_origin = gamma18;
    other_origin.origin_identifier = "::color_space::other";
    MI_CHECK( gamma18 == other_origin);
    MI_CHECK( !( gamma18 != other_origin));
    MI_CHECK_EQUAL( gamma18.hash(), other_origin.hash());
    TEXTURE::Color_space other_adaptation = gamma18;
    other_adaptation.adaptation_white_point = { 0.3457f, 0.3585f };
    MI_CHECK( gamma18 != other_adaptation);
    MI_CHECK_NOT_EQUAL( gamma18.hash(), other_adaptation.hash());
    MI_CHECK_NOT_EQUAL( gamma18.get_db_name_component(), other_adaptation.get_db_name_component());

    other_origin.gamma = 2.0f;
    MI_CHECK( gamma18 != other_origin);
    MI_CHECK_NOT_EQUAL( gamma18.hash(), other_origin.hash());

    MI_CHECK_EQUAL(
        lin_rec709.get_db_name_component(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709);
    MI_CHECK_EQUAL(
        srgb_rec709.get_db_name_component(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709);
    MI_CHECK_EQUAL( data.get_db_name_component(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_DATA);
    MI_CHECK_EQUAL(
        metadata.get_db_name_component(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_METADATA);
    MI_CHECK_EQUAL( legacy.get_db_name_component(), IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LEGACY);
    MI_CHECK_EQUAL( gamma18.get_db_name_component(), std::to_string( gamma18.hash()));
}

MI_TEST_AUTO_FUNCTION( test_texture )
{
    Unified_database_access db_access;

    DB::Database* database = db_access.get_database();
    DB::Scope* scope = database->get_global_scope();
    DB::Transaction* transaction = scope->start_transaction();

    TEXTURE::Texture texture;
    MI_CHECK( texture.get_color_space().is_metadata());

    texture.set_color_space( TEXTURE::Color_space{});
    MI_CHECK( texture.get_color_space().is_data());

    TEXTURE::Color_space gamma18 = TEXTURE::Color_space::create_from_gamma( 1.8f);
    gamma18.origin_identifier = "::color_space::test_gamma18";
    gamma18.adaptation_white_point = { 0.3457f, 0.3585f };
    texture.set_color_space( gamma18);
    MI_CHECK( texture.get_color_space() == gamma18);
    MI_CHECK_EQUAL_CSTR(
        texture.get_color_space().origin_identifier.c_str(), "::color_space::test_gamma18");

    SERIAL::Buffer_serializer serializer;
    texture.serialize( &serializer);
    SERIAL::Buffer_deserializer deserializer;
    deserializer.reset( serializer.get_buffer(), serializer.get_buffer_size());
    TEXTURE::Texture deserialized_texture;
    deserialized_texture.deserialize( &deserializer);
    MI_CHECK( deserialized_texture.get_color_space() == gamma18);
    MI_CHECK_EQUAL_CSTR(
        deserialized_texture.get_color_space().origin_identifier.c_str(),
        "::color_space::test_gamma18");

    SYSTEM::Access_module<IMAGE::Image_module> image_module( false);
    mi::base::Handle<IMAGE::IMipmap> mipmap(
        image_module->create_mipmap( IMAGE::PT_RGB, 1, 1));
    MI_CHECK( mipmap);
    mi::base::Handle<mi::neuraylib::IColor_space> image_color_space(
        image_module->create_color_space(
            {0.1f, 0.2f},
            {0.3f, 0.4f},
            {0.5f, 0.6f},
            {0.7f, 0.8f},
            1.8f,
            0.09f,
            {0.7f, 0.8f},
            "::color_space::image"));
    mi::base::Handle<mi::neuraylib::ICanvas> canvas( mipmap->get_level( 0));
    MI_CHECK_EQUAL( canvas->set_color_space( image_color_space.get()), 0);

    auto* image = new DBIMAGE::Image;
    image->set_mipmap( transaction, mipmap.get(), nullptr, {});
    MI_CHECK_EQUAL( image->get_legacy_gamma( transaction, 0, 0), 2.2f);
    DB::Tag image_tag = transaction->store( image);
    MI_CHECK( image_tag);

    TEXTURE::Texture texture_without_image;
    texture_without_image.set_color_space( TEXTURE::Color_space::create_legacy());
    MI_CHECK( texture_without_image.get_effective_color_space(
        transaction, 0, 0).is_legacy());

    TEXTURE::Texture image_texture;
    image_texture.set_image( image_tag);
    image_texture.set_color_space( TEXTURE::Color_space::create_from_gamma( 2.0f));
    MI_CHECK_EQUAL(
        image_texture.get_effective_color_space( transaction, 0, 0).gamma, 2.0f);

    image_texture.set_color_space( TEXTURE::Color_space::create_legacy());
    TEXTURE::Color_space effective = image_texture.get_effective_color_space( transaction, 0, 0);
    MI_CHECK( effective.is_g22_rec709());

    image_texture.set_color_space( TEXTURE::Color_space::create_metadata());
    effective = image_texture.get_effective_color_space( transaction, 0, 0);
    MI_CHECK_EQUAL( effective.red_primary.x, 0.1f);
    MI_CHECK_EQUAL( effective.green_primary.y, 0.4f);
    MI_CHECK_EQUAL( effective.blue_primary.x, 0.5f);
    MI_CHECK_EQUAL( effective.white_point.y, 0.8f);
    MI_CHECK_EQUAL( effective.gamma, 1.8f);
    MI_CHECK_EQUAL( effective.linear_bias, 0.09f);
    MI_CHECK_EQUAL_CSTR( effective.origin_identifier.c_str(), "::color_space::image");

    // Invalid frame and uvtile IDs resolve to the image module's G22 dummy mipmap.
    MI_CHECK( image_texture.get_effective_color_space(
        transaction, 1, 0).is_g22_rec709());
    MI_CHECK( image_texture.get_effective_color_space(
        transaction, 0, 1).is_g22_rec709());

    transaction->commit();
}

MI_TEST_MAIN_CALLING_TEST_MAIN();

