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

#include <cmath>
#include <string>

#include <mi/neuraylib/iarray.h>
#include <mi/neuraylib/icanvas.h>
#include <mi/neuraylib/icolor_space.h>
#include <mi/neuraylib/idatabase.h>
#include <mi/neuraylib/idebug_configuration.h>
#include <mi/neuraylib/iimage.h>
#include <mi/neuraylib/iimage_api.h>
#include <mi/neuraylib/imdl_impexp_api.h>
#include <mi/neuraylib/inumber.h>
#include <mi/neuraylib/iplugin_configuration.h>
#include <mi/neuraylib/ireader.h>
#include <mi/neuraylib/iscope.h>
#include <mi/neuraylib/istring.h>
#include <mi/neuraylib/istructure.h>
#include <mi/neuraylib/itile.h>
#include <mi/neuraylib/itexture.h>
#include <mi/neuraylib/itransaction.h>

#include "test_shared.h"

// Use a larger tolerance to account for mi::math::fast_pow/fast_pow4 instead of std::pow.
const mi::Float32 TRANSFER_APPROXIMATION_TOLERANCE = 2.0e-2f;

struct Data
{
    mi::Size frame_number;
    mi::Sint32 u, v;
    mi::Uint32 width;
    std::string filename;
    mi::Size frame_index;
    mi::Size uvtile_index;
};

const mi::Size data_ok_N = 7;
struct Data data_ok[data_ok_N] = {
    { 7,  0,  0, 1, "test_iimage_1.png", 3, 0 },
    { 2,  1,  2, 2, "test_iimage_2.png", 0, 0 },
    { 2,  2,  3, 3, "test_iimage_3.png", 0, 1 },
    { 2,  3,  4, 4, "test_iimage_4.png", 0, 2 },
    { 4, -2, -2, 5, "test_iimage_5.png", 2, 0 },
    { 4, -3, -3, 6, "test_iimage_6.png", 2, 1 },
    { 3,  7,  7, 7, "test_iimage_7.png", 1, 0 }
};

const mi::Size data_uv_N = 2;
struct Data data_uv[data_uv_N] = {
    { 0,  0,  0, 1, "test_iimage_1.png", 0, 0 },
    { 0,  0,  0, 2, "test_iimage_2.png", 0, 0 },
};

// Checks that a frame/uvtile of \p image matches the properties in \p d.
void check_uvtile( const mi::neuraylib::IImage* image, const Data& d)
{
    MI_CHECK_EQUAL( image->get_frame_number( d.frame_index), d.frame_number);
    MI_CHECK_EQUAL( image->get_frame_id( d.frame_number), d.frame_index);

    mi::Sint32 u, v;
    image->get_uvtile_uv( d.frame_index, d.uvtile_index, u, v);
    MI_CHECK_EQUAL( u, d.u);
    MI_CHECK_EQUAL( v, d.v);
    mi::Size i = image->get_uvtile_id( d.frame_index, d.u, d.v);
    MI_CHECK_EQUAL( i, d.uvtile_index);

    MI_CHECK_EQUAL( image->resolution_x( d.frame_index, d.uvtile_index, 0), d.width);
}

// Converts an array of Data into mi::IArray of "Uvtile" structs.
mi::IArray* create_array_for_canvases(
    mi::neuraylib::ITransaction* transaction,
    mi::neuraylib::IImage_api* image_api,
    const struct Data* data,
    size_t data_N)
{
    std::string type_name = std::string( "Uvtile[") + std::to_string( data_N) + "]";
    auto* array = transaction->create<mi::IArray>( type_name.c_str());

    for( mi::Size i = 0; i < data_N; ++i) {
        mi::base::Handle<mi::IStructure> elem( array->get_element<mi::IStructure>( i));
        mi::base::Handle<mi::ISize> f( elem->get_value<mi::ISize>( "frame"));
        f->set_value( data[i].frame_number);
        mi::base::Handle<mi::ISint32> u( elem->get_value<mi::ISint32>( "u"));
        u->set_value( data[i].u);
        mi::base::Handle<mi::ISint32> v( elem->get_value<mi::ISint32>( "v"));
        v->set_value( data[i].v);
        mi::base::Handle<mi::neuraylib::ICanvas> canvas(
            image_api->create_canvas( "Rgba", data[i].width, 1));
        elem->set_value( "canvas", canvas.get());
    }

    return array;
}

void check_set_from_canvas(
    mi::neuraylib::ITransaction* transaction, mi::neuraylib::IImage_api* image_api)
{
    mi::base::Handle<mi::IArray> array( create_array_for_canvases(
        transaction, image_api, data_ok, data_ok_N));

    mi::base::Handle<mi::neuraylib::IImage> image(
        transaction->create<mi::neuraylib::IImage>( "Image"));
    MI_CHECK( image->set_from_canvas( array.get()));
    MI_CHECK_EQUAL( transaction->store( image.get(), "image_canvas"), 0); // triggers serialization

    mi::base::Handle<const mi::neuraylib::IImage> c_image(
        transaction->access<mi::neuraylib::IImage>( "image_canvas"));

    MI_CHECK_EQUAL( c_image->is_animated(), true);
    MI_CHECK_EQUAL( c_image->is_uvtile(), true);
    MI_CHECK_EQUAL( c_image->get_length(), 4);

    MI_CHECK_EQUAL( c_image->get_frame_length( 0), 3);
    MI_CHECK_EQUAL( c_image->get_frame_length( 1), 1);
    MI_CHECK_EQUAL( c_image->get_frame_length( 2), 2);
    MI_CHECK_EQUAL( c_image->get_frame_length( 3), 1);

    for( auto& d : data_ok) {
        check_uvtile( c_image.get(), d);
        MI_CHECK_EQUAL(
            c_image->get_legacy_gamma( d.frame_index, d.uvtile_index), 2.2f);
    }

    mi::base::Handle<mi::IArray> array_uv( create_array_for_canvases(
        transaction, image_api, data_uv, data_uv_N));

    mi::base::Handle<mi::neuraylib::IImage> image_uv(
        transaction->create<mi::neuraylib::IImage>( "Image"));
    MI_CHECK( !image_uv->set_from_canvas( array_uv.get()));
}

// Converts an array of Data into mi::IArray of "Uvtile_reader" structs.
mi::IArray* create_array_for_readers(
    mi::neuraylib::ITransaction* transaction,
    mi::neuraylib::IImage_api* image_api,
    mi::neuraylib::IMdl_impexp_api* mdl_impexp_api,
    const struct Data* data,
    size_t data_N)
{
    std::string type_name = std::string( "Uvtile_reader[") + std::to_string( data_N) + "]";
    mi::IArray* array = transaction->create<mi::IArray>( type_name.c_str());

    for( mi::Size i = 0; i < data_N; ++i) {

        mi::base::Handle<mi::IStructure> elem( array->get_element<mi::IStructure>( i));
        mi::base::Handle<mi::ISize> f( elem->get_value<mi::ISize>( "frame"));
        f->set_value( data[i].frame_number);
        mi::base::Handle<mi::ISint32> u( elem->get_value<mi::ISint32>( "u"));
        u->set_value( data[i].u);
        mi::base::Handle<mi::ISint32> v( elem->get_value<mi::ISint32>( "v"));
        v->set_value( data[i].v);
        mi::base::Handle<mi::neuraylib::ICanvas> canvas(
            image_api->create_canvas( "Rgba", data[i].width, 1));
        MI_CHECK_EQUAL(
            mdl_impexp_api->export_canvas( data[i].filename.c_str(), canvas.get()), 0);
        mi::base::Handle<mi::neuraylib::IReader> reader(
            mdl_impexp_api->create_reader( data[i].filename.c_str()));
        elem->set_value( "reader", reader.get());
    }

    return array;
}

void check_reset_reader(
    mi::neuraylib::ITransaction* transaction,
    mi::neuraylib::IImage_api* image_api,
    mi::neuraylib::IMdl_impexp_api* mdl_impexp_api)
{
    mi::base::Handle<mi::IArray> array( create_array_for_readers(
        transaction, image_api, mdl_impexp_api, data_ok, data_ok_N));

    mi::base::Handle<mi::neuraylib::IImage> image(
        transaction->create<mi::neuraylib::IImage>( "Image"));
    MI_CHECK_EQUAL( image->reset_reader( array.get(), "png"), 0);
    MI_CHECK_EQUAL( transaction->store( image.get(), "image_reader"), 0); // triggers serialization

    mi::base::Handle<const mi::neuraylib::IImage> c_image(
        transaction->access<mi::neuraylib::IImage>( "image_reader"));

    MI_CHECK_EQUAL( c_image->is_animated(), true);
    MI_CHECK_EQUAL( c_image->is_uvtile(), true);
    MI_CHECK_EQUAL( c_image->get_length(), 4);

    MI_CHECK_EQUAL( c_image->get_frame_length( 0), 3);
    MI_CHECK_EQUAL( c_image->get_frame_length( 1), 1);
    MI_CHECK_EQUAL( c_image->get_frame_length( 2), 2);
    MI_CHECK_EQUAL( c_image->get_frame_length( 3), 1);

    for( mi::Size i = 0; i < data_ok_N; ++i) {
        check_uvtile( c_image.get(), data_ok[i]);
        MI_CHECK_EQUAL( c_image->get_legacy_gamma(
            data_ok[i].frame_index, data_ok[i].uvtile_index), 2.2f);
    }

    mi::base::Handle<mi::IArray> array_uv( create_array_for_readers(
        transaction, image_api, mdl_impexp_api, data_uv, data_uv_N));

    mi::base::Handle<mi::neuraylib::IImage> image_uv(
        transaction->create<mi::neuraylib::IImage>( "Image"));
    MI_CHECK_EQUAL( image_uv->reset_reader( array_uv.get(), "png"), -12);
}

void check_color_space_factory( mi::neuraylib::IImage_api* image_api)
{
    // The complete definition table is covered in io/image/image. At the API boundary, sample the
    // preferred named spaces and the three compatibility sentinels.
    const char* origin_identifiers[] = {
        "::color_space::cs_lin_rec709",
        "::color_space::cs_srgb_rec709",
        "::color_space::cs_g22_rec709",
        "::color_space::cs_data",
        "::color_space::cs_metadata",
        "::color_space::cs_legacy"
    };
    for( const char* origin_identifier: origin_identifiers) {
        mi::base::Handle<mi::neuraylib::IColor_space> color_space(
            image_api->create_color_space( origin_identifier));
        MI_CHECK( color_space);
        MI_CHECK_EQUAL_CSTR( color_space->get_origin_identifier(), origin_identifier);
    }

    MI_CHECK( !image_api->create_color_space( static_cast<const char*>( nullptr)));
    MI_CHECK( !image_api->create_color_space( ""));
    MI_CHECK( !image_api->create_color_space( "color_space::cs_lin_rec709"));
    MI_CHECK( !image_api->create_color_space( "::color_space::does_not_exist"));

    mi::base::Handle<mi::neuraylib::IColor_space> gamma22(
        image_api->create_color_space( 2.2f));
    MI_CHECK( gamma22);
    MI_CHECK_EQUAL_CSTR(
        gamma22->get_origin_identifier(), "::color_space::cs_g22_rec709");
    MI_CHECK_EQUAL( image_api->project_to_gamma( gamma22.get()), 2.2f);
}

void check_color_space_utilities( mi::neuraylib::IImage_api* image_api)
{
    mi::base::Handle<mi::neuraylib::IColor_space> gamma22(
        image_api->create_color_space( 2.2f));

    mi::base::Handle<mi::neuraylib::IColor_space> target(
        image_api->create_color_space( 1.0f));
    MI_CHECK_EQUAL( image_api->assign_color_space_from_to( gamma22.get(), target.get()), 0);
    MI_CHECK_EQUAL( image_api->compare_color_spaces( gamma22.get(), target.get()), 0);

    mi::base::Handle<mi::neuraylib::IColor_space> clone(
        image_api->clone_color_space( gamma22.get()));
    MI_CHECK( clone);
    MI_CHECK_EQUAL( image_api->compare_color_spaces( gamma22.get(), clone.get()), 0);
    mi::Float32 gamma = clone->get_gamma();
    clone->set_gamma( gamma + 0.1f);
    MI_CHECK_EQUAL( image_api->compare_color_spaces( gamma22.get(), clone.get(), 0.09f), -1);
    MI_CHECK_EQUAL( image_api->compare_color_spaces( gamma22.get(), clone.get(), 0.11f), 0);

    mi::base::Handle<const mi::IString> dump(
        image_api->dump_color_space( gamma22.get(), "gamma22"));
    MI_CHECK( dump);
    MI_CHECK(
        std::string( dump->get_c_str()).find( "Color_space gamma22 = {") != std::string::npos);
}

void check_canvas_factory( mi::neuraylib::IImage_api* image_api)
{
    mi::base::Handle<mi::neuraylib::IColor_space> color_space(
        image_api->create_color_space(
            { 0.1f, 0.2f },
            { 0.3f, 0.4f },
            { 0.5f, 0.6f },
            { 0.7f, 0.8f },
            1.8f,
            0.09f,
            { 0.7f, 0.8f },
            "::canvas_factory::test"));
    MI_CHECK( color_space);
    mi::base::Handle<mi::neuraylib::ICanvas> canvas(
        image_api->create_canvas( "Color", 2, 3, 1, false, color_space.get()));
    MI_CHECK( canvas);
    mi::base::Handle<const mi::neuraylib::IColor_space> canvas_color_space(
        canvas->get_color_space());
    MI_CHECK_EQUAL(
        image_api->compare_color_spaces( canvas_color_space.get(), color_space.get()), 0);
    MI_CHECK_EQUAL_CSTR(
        canvas_color_space->get_origin_identifier(), "::canvas_factory::test");

    mi::base::Handle<mi::neuraylib::ICanvas> default_ldr(
        image_api->create_canvas( "Rgba", 1, 1, 1, false, nullptr));
    MI_CHECK( default_ldr);
    mi::base::Handle<const mi::neuraylib::IColor_space> default_ldr_color_space(
        default_ldr->get_color_space());
    mi::base::Handle<mi::neuraylib::IColor_space> expected_ldr(
        image_api->create_color_space( "::color_space::cs_g22_rec709"));
    MI_CHECK_EQUAL( image_api->compare_color_spaces(
        default_ldr_color_space.get(), expected_ldr.get()), 0);

    mi::base::Handle<mi::neuraylib::ICanvas> default_hdr(
        image_api->create_canvas( "Rgb_fp", 1, 1, 1, false, nullptr));
    MI_CHECK( default_hdr);
    mi::base::Handle<const mi::neuraylib::IColor_space> default_hdr_color_space(
        default_hdr->get_color_space());
    mi::base::Handle<mi::neuraylib::IColor_space> expected_hdr(
        image_api->create_color_space( "::color_space::cs_lin_rec709"));
    MI_CHECK_EQUAL( image_api->compare_color_spaces(
        default_hdr_color_space.get(), expected_hdr.get()), 0);

    // Test of deprecated method
    mi::base::Handle<mi::neuraylib::ICanvas> gamma_canvas(
        image_api->deprecated_create_canvas( "Color", 1, 1, 1, false, 1.7f));
    MI_CHECK( gamma_canvas);
    mi::base::Handle<const mi::neuraylib::IColor_space> gamma_color_space(
        gamma_canvas->get_color_space());
    mi::base::Handle<mi::neuraylib::IColor_space> expected_gamma(
        image_api->create_color_space( 1.7f));
    MI_CHECK_EQUAL( image_api->compare_color_spaces(
        gamma_color_space.get(), expected_gamma.get()), 0);
}

mi::Float32 decode_srgb( mi::Float32 value)
{
    if( value <= 0.04045f)
        return value / 12.92f;
    return std::pow( (value + 0.055f) / 1.055f, 2.4f);
}

void check_tile_color_space_adjustment( mi::neuraylib::IImage_api* image_api)
{
    mi::base::Handle<mi::neuraylib::IColor_space> srgb(
        image_api->create_color_space( "::color_space::cs_srgb_rec709"));
    mi::base::Handle<mi::neuraylib::IColor_space> linear(
        image_api->create_color_space( "::color_space::cs_lin_rec709"));
    MI_CHECK( srgb && linear);

    // Test failures with an invalid tile pointer.
    MI_CHECK_EQUAL( image_api->convert_color_space(
        static_cast<mi::neuraylib::ITile*>( nullptr), srgb.get(), linear.get()), -1);

    // Test failures with valid tile
    mi::base::Handle<mi::neuraylib::ITile> validation_tile(
        image_api->create_tile( "Color", 1, 1));
    MI_CHECK_EQUAL( image_api->convert_color_space(
        validation_tile.get(), nullptr, linear.get()), -1);
    mi::base::Handle<mi::neuraylib::IColor_space> special(
        image_api->create_color_space( "::color_space::cs_legacy"));
    mi::Float32 validation_value[4] = { 0.25f, 0.5f, 0.75f, 0.4f };
    validation_tile->set_pixel( 0, 0, validation_value);
    MI_CHECK_EQUAL( image_api->convert_color_space(
        validation_tile.get(), special.get(), linear.get()), -2);
    mi::Float32 actual[4];
    validation_tile->get_pixel( 0, 0, actual);
    MI_CHECK_EQUAL_COLLECTIONS( actual, actual + 4, validation_value, validation_value + 4);

    // Equal color spaces do not modify the pixel data.
    mi::base::Handle<mi::neuraylib::IColor_space> same(
        image_api->clone_color_space( srgb.get()));
    same->set_origin_identifier( "different origin");
    MI_CHECK_EQUAL( image_api->convert_color_space(
        validation_tile.get(), srgb.get(), same.get()), 0);
    validation_tile->get_pixel( 0, 0, actual);
    MI_CHECK_EQUAL_COLLECTIONS( actual, actual + 4, validation_value, validation_value + 4);
}

void check_canvas_color_space_adjustment( mi::neuraylib::IImage_api* image_api)
{
    mi::base::Handle<mi::neuraylib::IColor_space> srgb(
        image_api->create_color_space( "::color_space::cs_srgb_rec709"));
    mi::base::Handle<mi::neuraylib::IColor_space> linear(
        image_api->create_color_space( "::color_space::cs_lin_rec709"));
    linear->set_origin_identifier( "::test::linear_destination");
    mi::base::Handle<mi::neuraylib::IColor_space> special(
        image_api->create_color_space( "::color_space::cs_legacy"));
    mi::Float32 validation_value[4] = { 0.25f, 0.5f, 0.75f, 0.4f };
    mi::Float32 actual[4];

    MI_CHECK_EQUAL( image_api->convert_color_space(
        static_cast<mi::neuraylib::ICanvas*>( nullptr), srgb.get(), linear.get()), -1);
    MI_CHECK_EQUAL( image_api->convert_color_space(
        static_cast<mi::neuraylib::ICanvas*>( nullptr), linear.get()), -1);

    // Test failures with valid canvas
    mi::base::Handle<mi::neuraylib::ICanvas> validation_canvas(
        image_api->create_canvas( "Color", 1, 1));
    MI_CHECK( validation_canvas);
    mi::base::Handle<mi::neuraylib::ITile> validation_canvas_tile(
        validation_canvas->get_tile());
    validation_canvas_tile->set_pixel( 0, 0, validation_value);
    MI_CHECK_EQUAL( validation_canvas->set_color_space( special.get()), 0);
    MI_CHECK_EQUAL( image_api->convert_color_space(
        validation_canvas.get(), nullptr, linear.get()), -1);
    MI_CHECK_EQUAL( image_api->convert_color_space(
        validation_canvas.get(), srgb.get(), nullptr), -1);
    MI_CHECK_EQUAL( image_api->convert_color_space(
        validation_canvas.get(), linear.get()), -2);
    MI_CHECK_EQUAL( image_api->convert_color_space( validation_canvas.get(), nullptr), -1);
    validation_canvas_tile->get_pixel( 0, 0, actual);
    MI_CHECK_EQUAL_COLLECTIONS( actual, actual + 4, validation_value, validation_value + 4);

    // The explicit source color space overrides the canvas metadata.
    MI_CHECK_EQUAL( validation_canvas->set_color_space( special.get()), 0);
    MI_CHECK_EQUAL( image_api->convert_color_space(
        validation_canvas.get(), srgb.get(), linear.get()), 0);
    mi::base::Handle<const mi::neuraylib::IColor_space> canvas_color_space(
        validation_canvas->get_color_space());
    MI_CHECK_EQUAL( canvas_color_space.get(), linear.get());
    validation_canvas_tile->get_pixel( 0, 0, actual);
    for( mi::Size i = 0; i < 3; ++i)
        MI_CHECK_CLOSE(
            actual[i], decode_srgb( validation_value[i]), TRANSFER_APPROXIMATION_TOLERANCE);
    MI_CHECK_EQUAL( actual[3], validation_value[3]);

    // An identity conversion still assigns the complete destination color space.
    mi::base::Handle<mi::neuraylib::IColor_space> same(
        image_api->clone_color_space( srgb.get()));
    same->set_origin_identifier( "different origin");
    validation_canvas_tile->set_pixel( 0, 0, validation_value);
    MI_CHECK_EQUAL( validation_canvas->set_color_space( srgb.get()), 0);
    MI_CHECK_EQUAL( image_api->convert_color_space(
        validation_canvas.get(), same.get()), 0);
    canvas_color_space = validation_canvas->get_color_space();
    MI_CHECK_EQUAL( canvas_color_space.get(), same.get());
    MI_CHECK_EQUAL_CSTR( canvas_color_space->get_origin_identifier(), "different origin");
    validation_canvas_tile->get_pixel( 0, 0, actual);
    MI_CHECK_EQUAL_COLLECTIONS( actual, actual + 4, validation_value, validation_value + 4);
}

void check_white_point_adaptation_default( mi::neuraylib::IImage_api* image_api)
{
    mi::base::Handle<mi::neuraylib::IColor_space> ap1(
        image_api->create_color_space( "::color_space::cs_lin_ap1"));
    mi::base::Handle<mi::neuraylib::IColor_space> xyz_d65(
        image_api->create_color_space( "::color_space::cs_lin_ciexyzd65"));
    MI_CHECK( ap1 && xyz_d65);
    MI_CHECK( ap1->get_white_point().x != xyz_d65->get_white_point().x);

    mi::Float32 default_result[3] = { 1.0f, 0.0f, 0.0f };
    mi::Float32 explicit_true[3] = { 1.0f, 0.0f, 0.0f };
    mi::Float32 explicit_false[3] = { 1.0f, 0.0f, 0.0f };
    MI_CHECK_EQUAL( image_api->convert_color_space(
        default_result, 1, 3, 3, ap1.get(), xyz_d65.get()), 0);
    MI_CHECK_EQUAL( image_api->convert_color_space(
        explicit_true, 1, 3, 3, ap1.get(), xyz_d65.get(), true), 0);
    MI_CHECK_EQUAL( image_api->convert_color_space(
        explicit_false, 1, 3, 3, ap1.get(), xyz_d65.get(), false), 0);

    MI_CHECK_EQUAL_COLLECTIONS( default_result, default_result + 3,
        explicit_true, explicit_true + 3);
    MI_CHECK_CLOSE( default_result[0], 0.652237535f, 3.0e-5f);
    MI_CHECK_CLOSE( explicit_false[0], 0.662454206f, 3.0e-5f);
}

void check_deprecated_gamma_adjustment( mi::neuraylib::IImage_api* image_api)
{
    mi::Float32 actual[4];

    // Canvas gamma adjustment projects its input and lifts its output.
    mi::base::Handle<mi::neuraylib::IColor_space> biased(
        image_api->create_color_space(
            { 0.1f, 0.2f },
            { 0.3f, 0.4f },
            { 0.5f, 0.6f },
            { 0.7f, 0.8f },
            1.7f,
            0.09f,
            { 0.7f, 0.8f },
            "::test::biased"));
    mi::base::Handle<mi::neuraylib::ICanvas> gamma_canvas(
        image_api->create_canvas( "Rgb_fp", 1, 1));
    MI_CHECK_EQUAL( gamma_canvas->set_color_space( biased.get()), 0);
    mi::base::Handle<mi::neuraylib::ITile> gamma_tile( gamma_canvas->get_tile());
    mi::Float32 input[4] = { 0.5f, 0.25f, 0.75f, 0.4f };
    gamma_tile->set_pixel( 0, 0, input);
    // Test of deprecated method
    image_api->deprecated_adjust_gamma( gamma_canvas.get(), 1.8f);
    gamma_tile->get_pixel( 0, 0, actual);
    MI_CHECK_CLOSE(
        actual[0],
        std::pow( input[0], 2.2f / 1.8f),
        TRANSFER_APPROXIMATION_TOLERANCE);
    mi::base::Handle<const mi::neuraylib::IColor_space> canvas_color_space(
        gamma_canvas->get_color_space());
    mi::base::Handle<mi::neuraylib::IColor_space> gamma18(
        image_api->create_color_space( 1.8f));
    MI_CHECK_EQUAL( image_api->compare_color_spaces(
        canvas_color_space.get(), gamma18.get()), 0);
}

void check_texture_color_space(
    mi::neuraylib::ITransaction* transaction, mi::neuraylib::IImage_api* image_api)
{
    mi::base::Handle<mi::neuraylib::ITexture> texture(
        transaction->create<mi::neuraylib::ITexture>( "Texture"));
    MI_CHECK( texture);

    mi::base::Handle<mi::neuraylib::IColor_space> color_space(
        image_api->create_color_space(
            { 0.1f, 0.2f },
            { 0.3f, 0.4f },
            { 0.5f, 0.6f },
            { 0.7f, 0.8f },
            1.8f,
            0.09f,
            { 0.7f, 0.8f },
            "::color_space::test"));
    MI_CHECK( color_space);
    MI_CHECK_EQUAL( 0, texture->set_color_space( color_space.get()));

    mi::base::Handle<const mi::neuraylib::IColor_space> stored_color_space(
        texture->get_color_space());
    MI_CHECK( stored_color_space);
    MI_CHECK_EQUAL(
        image_api->compare_color_spaces( stored_color_space.get(), color_space.get()), 0);
    MI_CHECK_EQUAL_CSTR(
        stored_color_space->get_origin_identifier(), color_space->get_origin_identifier());

    mi::base::Handle<const mi::neuraylib::IColor_space> effective_color_space(
        texture->get_effective_color_space( 0, 0));
    MI_CHECK( effective_color_space);
    MI_CHECK_EQUAL(
        image_api->compare_color_spaces( effective_color_space.get(), color_space.get()), 0);
    MI_CHECK_EQUAL_CSTR(
        effective_color_space->get_origin_identifier(), color_space->get_origin_identifier());
    // Test of deprecated method
    MI_CHECK_EQUAL( texture->deprecated_get_effective_gamma( 0, 0), 2.2f);

    MI_CHECK_EQUAL( -1, texture->set_color_space( nullptr));
    stored_color_space = texture->get_color_space();
    MI_CHECK_EQUAL(
        image_api->compare_color_spaces( stored_color_space.get(), color_space.get()), 0);
    MI_CHECK_EQUAL_CSTR(
        stored_color_space->get_origin_identifier(), color_space->get_origin_identifier());

    std::string filename = MI::TEST::mi_src_path( "io/image/image/tests/test_pt_uint16.png");
    mi::base::Handle<mi::neuraylib::IImage> image(
        transaction->create<mi::neuraylib::IImage>( "Image"));
    MI_CHECK_EQUAL( image->reset_file( filename.c_str()), 0);
    MI_CHECK_EQUAL( image->get_legacy_gamma( 0, 0), 1.0f);
    MI_CHECK_EQUAL( transaction->store( image.get(), "legacy_gamma_image"), 0);

    MI_CHECK_EQUAL( texture->set_image( "legacy_gamma_image"), 0);
    mi::base::Handle<mi::neuraylib::IColor_space> legacy(
        image_api->create_color_space( "::color_space::cs_legacy"));
    MI_CHECK_EQUAL( texture->set_color_space( legacy.get()), 0);
    effective_color_space = texture->get_effective_color_space( 0, 0);
    mi::base::Handle<mi::neuraylib::IColor_space> linear(
        image_api->create_color_space( "::color_space::cs_lin_rec709"));
    MI_CHECK_EQUAL(
        image_api->compare_color_spaces( effective_color_space.get(), linear.get()), 0);
    MI_CHECK_EQUAL_CSTR(
        effective_color_space->get_origin_identifier(), linear->get_origin_identifier());
}

void run_tests( mi::neuraylib::INeuray* neuray)
{
    MI_CHECK_EQUAL( 0, neuray->start());

    {
        mi::base::Handle<mi::neuraylib::IDatabase> database(
            neuray->get_api_component<mi::neuraylib::IDatabase>());
        mi::base::Handle<mi::neuraylib::IScope> global_scope( database->get_global_scope());
        mi::base::Handle<mi::neuraylib::ITransaction> transaction(
            global_scope->create_transaction());

        mi::base::Handle<mi::neuraylib::IImage_api> image_api(
            neuray->get_api_component<mi::neuraylib::IImage_api>());
        mi::base::Handle<mi::neuraylib::IMdl_impexp_api> mdl_impexp_api(
            neuray->get_api_component<mi::neuraylib::IMdl_impexp_api>());

        // reset_file() is tested in io/scene/dbimage/test.cpp
        check_set_from_canvas( transaction.get(), image_api.get());
        check_reset_reader( transaction.get(), image_api.get(), mdl_impexp_api.get());
        check_color_space_factory( image_api.get());
        check_color_space_utilities( image_api.get());
        check_canvas_factory( image_api.get());
        check_tile_color_space_adjustment( image_api.get());
        check_canvas_color_space_adjustment( image_api.get());
        check_white_point_adaptation_default( image_api.get());
        check_deprecated_gamma_adjustment( image_api.get());
        check_texture_color_space( transaction.get(), image_api.get());

        transaction->commit();
    }

    MI_CHECK_EQUAL( 0, neuray->shutdown());
}

MI_TEST_AUTO_FUNCTION( test_iimage )
{
    mi::base::Handle<mi::neuraylib::INeuray> neuray( load_and_get_ineuray());
    MI_CHECK( neuray);

    {
        mi::base::Handle<mi::neuraylib::IDebug_configuration> debug_configuration(
            neuray->get_api_component<mi::neuraylib::IDebug_configuration>());
        MI_CHECK_EQUAL( 0, debug_configuration->set_option( "check_serializer_store=1"));
        MI_CHECK_EQUAL( 0, debug_configuration->set_option( "check_serializer_edit=1"));

        // load plugins
        mi::base::Handle<mi::neuraylib::IPlugin_configuration> plugin_configuration(
            neuray->get_api_component<mi::neuraylib::IPlugin_configuration>());
        MI_CHECK_EQUAL( 0, plugin_configuration->load_plugin_library( plugin_path_openimageio));

        run_tests( neuray.get());
        // MDL SDK must be able to run the test a second time, test that
        run_tests( neuray.get());
    }

    neuray.reset();
    MI_CHECK( unload());
}

MI_TEST_MAIN_CALLING_TEST_MAIN();

