/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "pch.h"

#define MI_TEST_AUTO_SUITE_NAME "Regression Test Suite for shaders/plugin/openimageio utilities"

#include <base/system/test/i_test_auto_driver.h>
#include <base/system/test/i_test_auto_case.h>

#include "openimageio_utilities.h"

#include <mi/base/handle.h>
#include <mi/neuraylib/icolor_space.h>

#include <io/image/image/image_image_api_impl.h>

namespace MI {
namespace MI_OIIO {

MI_TEST_AUTO_FUNCTION( test_color_space_lookup )
{
    g_simplified_color_space_metadata_on_export = false;

    IMAGE::Image_api_impl image_api( nullptr);

    // COLOR_SPACE_MAPPINGS duplicates constants from the IMAGE API. Check every named mapping so
    // additions or edits cannot silently drift away from the authoritative definitions.
    struct Named_mapping {
        const char* oiio_name;
        const char* origin_identifier;
    };
    Named_mapping named_mappings[] = {
        { "lin_ap0_scene",       "::color_space::cs_lin_ap0" },
        { "lin_ap1_scene",       "::color_space::cs_lin_ap1" },
        { "lin_rec709_scene",    "::color_space::cs_lin_rec709" },
        { "lin_p3d65_scene",     "::color_space::cs_lin_p3d65" },
        { "lin_rec2020_scene",   "::color_space::cs_lin_rec2020" },
        { "lin_adobergb_scene",  "::color_space::cs_lin_adobergb" },
        { "lin_ciexyzd65_scene", "::color_space::cs_lin_ciexyzd65" },
        { "srgb_rec709_scene",   "::color_space::cs_srgb_rec709" },
        { "g18_rec709_scene",    "::color_space::cs_g18_rec709" },
        { "g22_rec709_scene",    "::color_space::cs_g22_rec709" },
        { "g24_rec709_scene",    "::color_space::cs_g24_rec709" },
        { "srgb_ap1_scene",      "::color_space::cs_srgb_ap1" },
        { "g22_ap1_scene",       "::color_space::cs_g22_ap1" },
        { "srgb_p3d65_scene",    "::color_space::cs_srgb_p3d65" },
        { "g22_adobergb_scene",  "::color_space::cs_g22_adobergb" },
        { "data",                "::color_space::cs_data" }
    };
    for( auto& mapping: named_mappings) {
        mi::base::Handle<mi::neuraylib::IColor_space> actual(
            get_color_space( &image_api, mapping.oiio_name));
        mi::base::Handle<mi::neuraylib::IColor_space> expected(
            image_api.create_color_space( mapping.origin_identifier));
        MI_CHECK( actual && expected);
        if( !actual || !expected)
            continue;
        MI_CHECK_EQUAL( image_api.compare_color_spaces( actual.get(), expected.get()), 0);
        MI_CHECK_EQUAL_CSTR( actual->get_origin_identifier(), mapping.origin_identifier);
        MI_CHECK_EQUAL( get_oiio_colorspace( &image_api, actual.get()), mapping.oiio_name);
    }

    mi::base::Handle<mi::neuraylib::IColor_space> case_insensitive(
        get_color_space( &image_api, "LiN_Ap1_ScEnE"));
    MI_CHECK( case_insensitive);
    MI_CHECK_EQUAL( get_oiio_colorspace( &image_api, case_insensitive.get()), "lin_ap1_scene");

    // A different adaptation white point must not match, and trigger the gamma-only fallback.
    mi::base::Handle<mi::neuraylib::IColor_space> xyz(
        get_color_space( &image_api, "lin_ciexyzd65_scene"));
    MI_CHECK( xyz);
    xyz->set_adaptation_white_point( xyz->get_white_point());
    MI_CHECK_EQUAL( get_oiio_colorspace( &image_api, xyz.get()), "linear");

    // OIIO-specific anonymous mappings have no API origin to compare against.
    mi::base::Handle<mi::neuraylib::IColor_space> rec709(
        get_color_space( &image_api, "Rec709"));
    MI_CHECK( rec709);
    MI_CHECK_CLOSE( rec709->get_gamma(), 1.0f / 0.45f, 1.0e-6f);
    MI_CHECK_CLOSE( rec709->get_linear_bias(), 0.099f, 1.0e-6f);

    mi::base::Handle<mi::neuraylib::IColor_space> gamma(
        get_color_space( &image_api, "gAmMa1.75"));
    MI_CHECK( gamma);
    MI_CHECK_CLOSE( gamma->get_gamma(), 1.75f, 1.0e-6f);
    MI_CHECK_CLOSE( gamma->get_linear_bias(), 0.0f, 1.0e-6f);
    MI_CHECK( !gamma->get_origin_identifier());
    MI_CHECK_EQUAL( get_oiio_colorspace( &image_api, gamma.get()), "Gamma1.75");

    mi::base::Handle<mi::neuraylib::IColor_space> invalid;
    MI_CHECK( get_oiio_colorspace( &image_api, invalid.get()).empty());

    mi::base::Handle<mi::neuraylib::IColor_space> legacy( image_api.create_color_space( 0.0f));
    MI_CHECK( get_oiio_colorspace( &image_api, legacy.get()).empty());
}

MI_TEST_AUTO_FUNCTION( test_color_space_aliases )
{
    IMAGE::Image_api_impl image_api( nullptr);
    const char* aliases[] = {
        "lin_rec709_display",
        "lin_p3d65_display",
        "lin_rec2020_display",
        "srgb_rec709_display",
        "g22_rec709_display",
        "g24_rec709_display",
        "srgb_p3d65_display",
        "g22_adobergb_display",
        "unknown",
        "lin_rec709",
        "lin_srgb",
        "linear",
        "sRGB",
        "g18_rec709",
        "g22_rec709",
        "AdobeRGB",
        "ACES2065-1",
        "ACEScg"
    };

    for( const char* alias: aliases) {
        mi::base::Handle<mi::neuraylib::IColor_space> color_space(
            get_color_space( &image_api, alias));
        MI_CHECK( color_space);
        if( !color_space)
            continue;
        std::string canonical = get_oiio_colorspace( &image_api, color_space.get());
        MI_CHECK( !canonical.empty());
        MI_CHECK_NOT_EQUAL( canonical, alias);
    }
}

MI_TEST_AUTO_FUNCTION( test_unsupported_color_space_names )
{
    IMAGE::Image_api_impl image_api( nullptr);
    const char* unsupported[] = {
        "",
        "Gamma",
        "Gamma0",
        "Gamma-1",
        "Gamma1.2suffix",
        "GammaNaN",
        "scene_linear",
        "KodakLog",
        "srgbe_p3d65_display",
        "g26_xyzd65_display",
        "pq_p3d65_display",
        "pq_rec2020_display",
        "hlg_rec2020_display",
        "pq_xyzd65_display",
        "not_a_color_space"
    };

    for( const char* name: unsupported) {
        mi::base::Handle<mi::neuraylib::IColor_space> color_space(
            get_color_space( &image_api, name));
        MI_CHECK( !color_space);
    }
}

MI_TEST_AUTO_FUNCTION( test_image_spec_fallback )
{
    IMAGE::Image_api_impl image_api( nullptr);

    OIIO::ImageSpec spec( 1, 1, 3, OIIO::TypeUInt8);
    mi::base::Handle<mi::neuraylib::IColor_space> fallback(
        get_color_space( &image_api, spec));
    MI_CHECK( fallback);
    MI_CHECK_EQUAL( get_oiio_colorspace( &image_api, fallback.get()), "g22_rec709_scene");

    spec["oiio:ColorSpace"] = "unsupported";
    fallback = get_color_space( &image_api, spec);
    MI_CHECK( fallback);
    MI_CHECK_EQUAL( get_oiio_colorspace( &image_api, fallback.get()), "g22_rec709_scene");

    spec["oiio:ColorSpace"] = "lin_ap1_scene";
    mi::base::Handle<mi::neuraylib::IColor_space> from_metadata(
        get_color_space( &image_api, spec));
    MI_CHECK( from_metadata);
    MI_CHECK_EQUAL( get_oiio_colorspace( &image_api, from_metadata.get()), "lin_ap1_scene");

    OIIO::ImageSpec uint16_spec( 1, 1, 1, OIIO::TypeUInt16);
    mi::base::Handle<mi::neuraylib::IColor_space> uint16_fallback(
        get_color_space( &image_api, uint16_spec));
    MI_CHECK( uint16_fallback);
    MI_CHECK_EQUAL( get_oiio_colorspace( &image_api, uint16_fallback.get()), "g22_rec709_scene");
}

} // namespace MI_OIIO
} // namespace MI
