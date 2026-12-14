/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "pch.h"

#include "openimageio_utilities.h"

#include <cassert>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include <OpenImageIO/filesystem.h>

#include <mi/base/handle.h>
#include <mi/math/function.h>
#include <mi/neuraylib/icolor_space.h>
#include <mi/neuraylib/idebug_configuration.h>
#include <mi/neuraylib/iimage_api.h>
#include <mi/neuraylib/ireader.h>
#include <mi/neuraylib/istring.h>
#include <mi/neuraylib/itile.h>
#include <mi/neuraylib/iwriter.h>

namespace MI {

namespace MI_OIIO {

bool g_ignore_color_space_metadata_on_import = false;

bool g_simplified_color_space_metadata_on_export = false;

mi::base::Handle<mi::base::ILogger> g_logger;

void log( mi::base::Message_severity severity, const char* message)
{
    if( !g_logger) {
        // Missing the info message in init() is not problematic, but flag warnings, errors, and
        // fatals if there is no logger present (should happen only in unit tests).
        assert(    severity != mi::base::MESSAGE_SEVERITY_FATAL
                && severity != mi::base::MESSAGE_SEVERITY_ERROR
                && severity != mi::base::MESSAGE_SEVERITY_WARNING);
        return;
    }

    g_logger->message( severity, "OIIO:IMAGE", message);
}

namespace {

bool is_rgb( const OIIO::ImageSpec& spec)
{
    assert( spec.nchannels >= 3);
    assert( spec.channelnames.size() >= 3);
    return spec.channelnames[0] == "R"
        && spec.channelnames[1] == "G"
        && spec.channelnames[2] == "B";
}

bool is_rgba( const OIIO::ImageSpec& spec)
{
    if( spec.nchannels < 4)
        return false;

    assert( spec.channelnames.size() >= 4);
    // Do not check whether spec.channelnames[3] == "A" or "Alpha". There are files where the alpha
    // channel has a generic name, e.g., "channel3".
    return spec.channelnames[0] == "R"
        && spec.channelnames[1] == "G"
        && spec.channelnames[2] == "B";
}

bool has_alpha( const OIIO::ImageSpec& spec)
{
    return spec.alpha_channel != -1;
}

/// Keep in sync with src/mdl/compiler/stdmodule/color_space.mdl and src/io/image/image/i_image.h.

struct Primaries
{
    mi::Float32_2_struct red;
    mi::Float32_2_struct green;
    mi::Float32_2_struct blue;
};

const Primaries PR_NONE      = { { 0.0f, 0.0f }, { 0.0f, 0.0f }, { 0.0f, 0.0f }};
const Primaries PR_AP1       = { { 0.713f, 0.293f }, { 0.165f, 0.830f }, { 0.128f, 0.044f }};
const Primaries PR_AP0       = { { 0.7347f, 0.2653f }, { 0.0f, 1.0f }, { 0.0001f, -0.0770f }};
const Primaries PR_REC709    = { { 0.640f, 0.330f }, { 0.300f, 0.600f }, { 0.150f, 0.060f }};
const Primaries PR_P3_D65    = { { 0.680f, 0.320f }, { 0.265f, 0.690f }, { 0.150f, 0.060f }};
const Primaries PR_REC2020   = { { 0.708f, 0.292f }, { 0.170f, 0.797f }, { 0.131f, 0.046f }};
const Primaries PR_ADOBE_RGB = { { 0.640f, 0.330f }, { 0.210f, 0.710f }, { 0.150f, 0.060f }};
const Primaries PR_CIE_XYZ   = { { 1.0f, 0.0f }, { 0.0f, 1.0f }, { 0.0f, 0.0f }};

const mi::Float32_2_struct WP_NONE = { 0.0f, 0.0f };
const mi::Float32_2_struct WP_D60  = { 0.32168f, 0.33767f };
const mi::Float32_2_struct WP_D65  = { 0.3127f, 0.3290f };
const mi::Float32_2_struct WP_E    = { 1.0f/3.0f, 1.0f/3.0f };

const mi::Float32 GA_LINEAR    = 1.0f;
const mi::Float32 GA_18        = 1.8f;
const mi::Float32 GA_22        = 2.2f;
const mi::Float32 GA_24        = 2.4f;
const mi::Float32 GA_26        = 2.6f;
const mi::Float32 GA_SRGB      = 2.4f;
const mi::Float32 GA_ADOBE_RGB = 563.0f / 256.0f;
const mi::Float32 GA_REC709    = 1.0f / 0.45f;

const mi::Float32 LB_NONE   = 0.0f;
const mi::Float32 LB_SRGB   = 0.055f;
const mi::Float32 LB_REC709 = 0.099f;

const char OR_LIN_AP1[]         = "::color_space::cs_lin_ap1";
const char OR_LIN_AP0[]         = "::color_space::cs_lin_ap0";
const char OR_LIN_REC709[]      = "::color_space::cs_lin_rec709";
const char OR_LIN_P3_D65[]      = "::color_space::cs_lin_p3d65";
const char OR_LIN_REC2020[]     = "::color_space::cs_lin_rec2020";
const char OR_LIN_ADOBE_RGB[]   = "::color_space::cs_lin_adobergb";
const char OR_LIN_CIE_XYZ_D65[] = "::color_space::cs_lin_ciexyzd65";
const char OR_SRGB_REC709[]     = "::color_space::cs_srgb_rec709";
const char OR_G24_REC709[]      = "::color_space::cs_g24_rec709";
const char OR_G22_REC709[]      = "::color_space::cs_g22_rec709";
const char OR_G18_REC709[]      = "::color_space::cs_g18_rec709";
const char OR_SRGB_AP1[]        = "::color_space::cs_srgb_ap1";
const char OR_G22_AP1[]         = "::color_space::cs_g22_ap1";
const char OR_SRGB_P3_D65[]     = "::color_space::cs_srgb_p3d65";
const char OR_G22_ADOBE_RGB[]   = "::color_space::cs_g22_adobergb";
const char OR_DATA[]            = "::color_space::cs_data";

struct Color_space_mapping
{
    const char* oiio_name;
    Primaries primaries;
    mi::Float32_2_struct white_point;
    mi::Float32 gamma;
    mi::Float32 linear_bias;
    mi::Float32_2_struct adaptation_white_point;
    const char* origin_identifier;
};

// Table that maps OIIO color space identification strings to our colorspaces.
//
// References:
// - ASWF Color Interop Forum: Texture Asset Color Spaces
//   https://github.com/AcademySoftwareFoundation/ColorInterop/blob/main/Recommendations/...
//     01_TextureAssetColorSpaces/TextureAssetColorSpaces.md
// - OIIO metadata conventions: Color information
//   https://openimageio.readthedocs.io/en/stable/stdmetadata.html#color-information
// - for "Rec709":
//   see color_ocio.cpp and Rec709_to_linear() in color.h in the OpenImageIO source code
const Color_space_mapping COLOR_SPACE_MAPPINGS[] = {
    { "lin_ap1_scene",       PR_AP1,       WP_D60,  GA_LINEAR,    LB_NONE,   WP_D60,  OR_LIN_AP1         },
    { "lin_ap0_scene",       PR_AP0,       WP_D60,  GA_LINEAR,    LB_NONE,   WP_D60,  OR_LIN_AP0         },
    { "lin_rec709_scene",    PR_REC709,    WP_D65,  GA_LINEAR,    LB_NONE,   WP_D65,  OR_LIN_REC709      },
    { "lin_p3d65_scene",     PR_P3_D65,    WP_D65,  GA_LINEAR,    LB_NONE,   WP_D65,  OR_LIN_P3_D65      },
    { "lin_rec2020_scene",   PR_REC2020,   WP_D65,  GA_LINEAR,    LB_NONE,   WP_D65,  OR_LIN_REC2020     },
    { "lin_adobergb_scene",  PR_ADOBE_RGB, WP_D65,  GA_LINEAR,    LB_NONE,   WP_D65,  OR_LIN_ADOBE_RGB   },
    { "lin_ciexyzd65_scene", PR_CIE_XYZ,   WP_E,    GA_LINEAR,    LB_NONE,   WP_D65,  OR_LIN_CIE_XYZ_D65 },
    { "srgb_rec709_scene",   PR_REC709,    WP_D65,  GA_SRGB,      LB_SRGB,   WP_D65,  OR_SRGB_REC709     },
    { "g24_rec709_scene",    PR_REC709,    WP_D65,  GA_24,        LB_NONE,   WP_D65,  OR_G24_REC709      },
    { "g22_rec709_scene",    PR_REC709,    WP_D65,  GA_22,        LB_NONE,   WP_D65,  OR_G22_REC709      },
    { "g18_rec709_scene",    PR_REC709,    WP_D65,  GA_18,        LB_NONE,   WP_D65,  OR_G18_REC709      },
    { "srgb_ap1_scene",      PR_AP1,       WP_D60,  GA_SRGB,      LB_SRGB,   WP_D60,  OR_SRGB_AP1        },
    { "g22_ap1_scene",       PR_AP1,       WP_D60,  GA_22,        LB_NONE,   WP_D60,  OR_G22_AP1         },
    { "srgb_p3d65_scene",    PR_P3_D65,    WP_D65,  GA_SRGB,      LB_SRGB,   WP_D65,  OR_SRGB_P3_D65     },
    { "g22_adobergb_scene",  PR_ADOBE_RGB, WP_D65,  GA_ADOBE_RGB, LB_NONE,   WP_D65,  OR_G22_ADOBE_RGB   },
    { "data",                PR_NONE,      WP_NONE, 0.0f,         LB_NONE,   WP_NONE, OR_DATA            },
    { "Rec709",              PR_REC709,    WP_D65,  GA_REC709,    LB_REC709, WP_D65,  nullptr            },
    { "g26_p3d65_display",   PR_P3_D65,    WP_D65,  GA_26,        LB_NONE,   WP_D65,  nullptr            }
};

struct Color_space_alias
{
    const char* alias;
    const char* canonical;
};

// Table that normalizes aliases and display-referred names.
const Color_space_alias COLOR_SPACE_ALIASES[] = {
    { "lin_rec709_display",   "lin_rec709_scene" },
    { "lin_p3d65_display",    "lin_p3d65_scene" },
    { "lin_rec2020_display",  "lin_rec2020_scene" },
    { "srgb_rec709_display",  "srgb_rec709_scene" },
    { "g22_rec709_display",   "g22_rec709_scene" },
    { "g24_rec709_display",   "g24_rec709_scene" },
    { "srgb_p3d65_display",   "srgb_p3d65_scene" },
    { "g22_adobergb_display", "g22_adobergb_scene" },
    { "unknown",              "data" },
    { "lin_rec709",           "lin_rec709_scene" },
    { "lin_srgb",             "lin_rec709_scene" },
    { "linear",               "lin_rec709_scene" },
    { "sRGB",                 "srgb_rec709_scene" },
    { "g18_rec709",           "g18_rec709_scene" },
    { "g22_rec709",           "g22_rec709_scene" },
    { "AdobeRGB",             "g22_adobergb_scene" },
    { "ACES2065-1",           "lin_ap0_scene" },
    { "ACEScg",               "lin_ap1_scene" }
};

bool equal_ignore_case( const std::string& lhs, const char* rhs)
{
    size_t n = lhs.size();
    if( n != strlen( rhs))
        return false;
    for( size_t i = 0; i < n; ++i)
        if( std::tolower( static_cast<unsigned char>( lhs[i]))
            != std::tolower( static_cast<unsigned char>( rhs[i])))
            return false;
    return true;
}

const Color_space_mapping* find_color_space_mapping( const std::string& oiio_name)
{
    for( const auto& mapping: COLOR_SPACE_MAPPINGS)
        if( equal_ignore_case( oiio_name, mapping.oiio_name))
            return &mapping;
    return nullptr;
}

const Color_space_mapping* resolve_color_space_mapping( const std::string& oiio_name)
{
    const Color_space_mapping* mapping = find_color_space_mapping( oiio_name);
    if( mapping)
        return mapping;

    for( const auto& alias: COLOR_SPACE_ALIASES)
        if( equal_ignore_case( oiio_name, alias.alias))
            return find_color_space_mapping( alias.canonical);
    return nullptr;
}

bool close( mi::Float32 lhs, mi::Float32 rhs)
{
    return std::abs( lhs - rhs) <= 1.0e-6f;
}

bool close( const mi::Float32_2_struct& lhs, const mi::Float32_2_struct& rhs)
{
    return close( lhs.x, rhs.x) && close( lhs.y, rhs.y);
}

bool has_chromaticities(
    const mi::neuraylib::IColor_space* color_space,
    const Primaries& primaries)
{
    return close( color_space->get_red_primary(), primaries.red)
        && close( color_space->get_green_primary(), primaries.green)
        && close( color_space->get_blue_primary(), primaries.blue);
}

bool matches(
    const mi::neuraylib::IColor_space* color_space, const Color_space_mapping& mapping)
{
    return has_chromaticities( color_space, mapping.primaries)
        && close( color_space->get_white_point(), mapping.white_point)
        && close( color_space->get_gamma(), mapping.gamma)
        && close( color_space->get_linear_bias(), mapping.linear_bias)
        && close( color_space->get_adaptation_white_point(), mapping.adaptation_white_point);
}

} // namespace

IMAGE::Pixel_type get_pixel_type( const OIIO::ImageSpec& spec)
{
    if( spec.deep)
        return IMAGE::PT_UNDEF;
    if( !spec.channelformats.empty())
        return IMAGE::PT_UNDEF;

    if( spec.nchannels == 1) {

        // ignore channel name
        if( spec.format == OIIO::TypeUInt8)
            return IMAGE::PT_SINT8;
        else if( spec.format == OIIO::TypeUInt16)
            return IMAGE::PT_FLOAT32;
        else if( spec.format == OIIO::TypeInt32)
            return IMAGE::PT_SINT32;
        else if( spec.format == OIIO::TypeHalf)
            return IMAGE::PT_FLOAT32;
        else if( spec.format == OIIO::TypeFloat)
            return IMAGE::PT_FLOAT32;
        else
            return IMAGE::PT_UNDEF;

    } else if( (spec.nchannels == 2) && !has_alpha( spec)) {

        if( spec.format == OIIO::TypeHalf)
            return IMAGE::PT_FLOAT32_2;
        if( spec.format == OIIO::TypeFloat)
            return IMAGE::PT_FLOAT32_2;
        else
            return IMAGE::PT_UNDEF;

    } else if(     (spec.nchannels == 3)
               || ((spec.nchannels >= 5) && !has_alpha( spec))) {

        if( !is_rgb( spec) && !has_alpha( spec))
            return IMAGE::PT_FLOAT32_3;

        if( spec.format == OIIO::TypeUInt8)
            return IMAGE::PT_RGB;
        else if( spec.format == OIIO::TypeUInt16)
            return IMAGE::PT_RGB_16;
        else if( spec.format == OIIO::TypeInt16)
            return IMAGE::PT_RGB_16;
        else if( spec.format == OIIO::TypeHalf)
            return IMAGE::PT_RGB_FP;
        else if( spec.format == OIIO::TypeFloat)
            return IMAGE::PT_RGB_FP;
        else
            return IMAGE::PT_UNDEF;

    } else if(    ((spec.nchannels == 2) && has_alpha( spec))
               ||  (spec.nchannels == 4)
               || ((spec.nchannels >= 5) && has_alpha( spec))) {

        if( !is_rgba( spec) && !has_alpha( spec))
            return IMAGE::PT_FLOAT32_4;

        if( spec.format == OIIO::TypeUInt8)
            return IMAGE::PT_RGBA;
        else if( spec.format == OIIO::TypeUInt16)
            return IMAGE::PT_RGBA_16;
        else if( spec.format == OIIO::TypeInt16)
            return IMAGE::PT_RGBA_16;
        else if( spec.format == OIIO::TypeHalf)
            return IMAGE::PT_COLOR;
        else if( spec.format == OIIO::TypeFloat)
            return IMAGE::PT_COLOR;
        else
            return IMAGE::PT_UNDEF;

    } else {

        return IMAGE::PT_UNDEF;
    }
}

mi::Float32 get_gamma( const OIIO::ImageSpec& spec, bool support_cs_legacy)
{
    IMAGE::Pixel_type pixel_type = get_pixel_type( spec);

    if(    pixel_type == IMAGE::PT_FLOAT32
        && spec.nchannels == 1
        && spec.format == OIIO::TypeUInt16)
        return support_cs_legacy ? 1.0f : 2.2f;

    switch( pixel_type) {
        case IMAGE::PT_UNDEF:     return 0.0f;
        case IMAGE::PT_SINT8:
        case IMAGE::PT_RGB:
        case IMAGE::PT_RGBA:
        case IMAGE::PT_RGB_16:
        case IMAGE::PT_RGBA_16:   return 2.2f;
        case IMAGE::PT_SINT32:
        case IMAGE::PT_FLOAT32:
        case IMAGE::PT_FLOAT32_2:
        case IMAGE::PT_FLOAT32_3:
        case IMAGE::PT_FLOAT32_4:
        case IMAGE::PT_RGB_FP:
        case IMAGE::PT_COLOR:     return 1.0f;
        case IMAGE::PT_RGBE:
        case IMAGE::PT_RGBEA:     break;
    }

    assert( false);
    return 0.0f;
}

mi::neuraylib::IColor_space* get_color_space(
    mi::neuraylib::IImage_api* image_api, const std::string& name)
{
    assert( image_api);
    if( !image_api)
        return nullptr;

    // Handle fixed names.
    const Color_space_mapping* mapping = resolve_color_space_mapping( name);
    if( mapping)
        return image_api->create_color_space(
            mapping->primaries.red,
            mapping->primaries.green,
            mapping->primaries.blue,
            mapping->white_point,
            mapping->gamma,
            mapping->linear_bias,
            mapping->adaptation_white_point,
            mapping->origin_identifier);

    // Handle the special "GammaX.Y" name.
    if( name.size() <= 5 || !equal_ignore_case( name.substr( 0, 5), "Gamma"))
        return nullptr;

    errno = 0;
    char* end = nullptr;
    mi::Float32 gamma = std::strtof( name.c_str() + 5, &end);
    if(    errno == ERANGE
        || end != name.c_str() + name.size()
        || !std::isfinite( gamma)
        || gamma <= 0.0f)
        return nullptr;

    return image_api->create_color_space(
        PR_REC709.red,
        PR_REC709.green,
        PR_REC709.blue,
        WP_D65,
        gamma,
        LB_NONE,
        WP_D65,
        nullptr);
}

mi::neuraylib::IColor_space* get_color_space(
    mi::neuraylib::IImage_api* image_api, const OIIO::ImageSpec& spec)
{
    assert( image_api);
    if( !image_api)
        return nullptr;

    std::string name = spec.get_string_attribute( "oiio:ColorSpace");
    mi::neuraylib::IColor_space* color_space = get_color_space( image_api, name);
    if( color_space)
        return color_space;

    return image_api->create_color_space( get_gamma( spec, /*support_cs_legacy*/ false));
}

OIIO::TypeDesc::BASETYPE get_base_type( IMAGE::Pixel_type pixel_type)
{
    switch( pixel_type) {
        case IMAGE::PT_UNDEF:     assert( false); return OIIO::TypeDesc::UNKNOWN;
        case IMAGE::PT_SINT8:     return OIIO::TypeDesc::UINT8;
        case IMAGE::PT_SINT32:    return OIIO::TypeDesc::INT32;
        case IMAGE::PT_FLOAT32:   return OIIO::TypeDesc::FLOAT;
        case IMAGE::PT_FLOAT32_2: return OIIO::TypeDesc::FLOAT;
        case IMAGE::PT_FLOAT32_3: return OIIO::TypeDesc::FLOAT;
        case IMAGE::PT_FLOAT32_4: return OIIO::TypeDesc::FLOAT;
        case IMAGE::PT_RGB:       return OIIO::TypeDesc::UINT8;
        case IMAGE::PT_RGBA:      return OIIO::TypeDesc::UINT8;
        case IMAGE::PT_RGBE:      return OIIO::TypeDesc::FLOAT;
        case IMAGE::PT_RGBEA:     return OIIO::TypeDesc::FLOAT;
        case IMAGE::PT_RGB_16:    return OIIO::TypeDesc::UINT16;
        case IMAGE::PT_RGBA_16:   return OIIO::TypeDesc::UINT16;
        case IMAGE::PT_RGB_FP:    return OIIO::TypeDesc::FLOAT;
        case IMAGE::PT_COLOR:     return OIIO::TypeDesc::FLOAT;
    }

    assert( false);
    return OIIO::TypeDesc::UNKNOWN;
}

OIIO::ImageSpec get_image_spec(
    IMAGE::Pixel_type pixel_type,
    mi::Uint32 resolution_x,
    mi::Uint32 resolution_y,
    mi::Uint32 resolution_z)
{
    int cpp = IMAGE::get_components_per_pixel( pixel_type);
    OIIO::ROI roi( 0, resolution_x, 0, resolution_y, 0, resolution_z, 0, cpp);
    OIIO::TypeDesc type_desc( get_base_type( pixel_type));
    return OIIO::ImageSpec( roi, type_desc);
}

namespace {

double get_bound( mi::Uint8 dummy)   { return   255.0; }
double get_bound( mi::Uint16 dummy)  { return 65535.0; }
double get_bound( mi::Float32 dummy) { return     1.0; }

// Convert to associated alpha, arbitrary gamma.
template <class T>
void associate_alpha( mi::neuraylib::ITile* tile, mi::Float32 gamma)
{
    const mi::Uint32 tile_width   = tile->get_resolution_x();
    const mi::Uint32 tile_height  = tile->get_resolution_y();
    const mi::Size   nr_of_pixels = tile_width * static_cast<mi::Size>( tile_height);

    auto inv_bound = static_cast<float>( (1.0 / get_bound( T())));

    T* const __restrict data = static_cast<T*>( tile->get_data());
    for( mi::Size i = 0; i < 4*nr_of_pixels; i += 4) {
        float a = mi::math::fast_pow( data[i+3] * inv_bound, gamma);
        data[i+0] = static_cast<T>( data[i+0] * a);
        data[i+1] = static_cast<T>( data[i+1] * a);
        data[i+2] = static_cast<T>( data[i+2] * a);
    }
}

// Convert to associated alpha, optimized for gamma = 1.0.
template <class T>
void associate_alpha( mi::neuraylib::ITile* tile)
{
    const mi::Uint32 tile_width   = tile->get_resolution_x();
    const mi::Uint32 tile_height  = tile->get_resolution_y();
    const mi::Size   nr_of_pixels = tile_width * static_cast<mi::Size>( tile_height);

    auto inv_bound = static_cast<float>( (1.0 / get_bound( T())));

    T* const __restrict data = static_cast<T*>( tile->get_data());
    for( mi::Size i = 0; i < 4*nr_of_pixels; i += 4) {
        float a = data[i+3] * inv_bound;
        data[i+0] = static_cast<T>( data[i+0] * a);
        data[i+1] = static_cast<T>( data[i+1] * a);
        data[i+2] = static_cast<T>( data[i+2] * a);
    }
}

// Convert to unassociated alpha, arbitrary gamma, mi::Uint8/16.
template <class T>
void unassociate_alpha( mi::neuraylib::ITile* tile, mi::Float32 gamma)
{
    const mi::Uint32 tile_width   = tile->get_resolution_x();
    const mi::Uint32 tile_height  = tile->get_resolution_y();
    const mi::Size   nr_of_pixels = tile_width * static_cast<mi::Size>( tile_height);

    auto bound = static_cast<float>( get_bound( T()));

    T* const __restrict data = static_cast<T*>( tile->get_data());
    for( mi::Size i = 0; i < 4*nr_of_pixels; i += 4) {
        float a = mi::math::fast_pow( bound / data[i+3], gamma);
        data[i+0] = static_cast<T>( std::min( bound, data[i+0] * a));
        data[i+1] = static_cast<T>( std::min( bound, data[i+1] * a));
        data[i+2] = static_cast<T>( std::min( bound, data[i+2] * a));
    }
}

// Convert to unassociated alpha, arbitrary gamma, mi::Float32.
template <>
void unassociate_alpha<mi::Float32>( mi::neuraylib::ITile* tile, mi::Float32 gamma)
{
    const mi::Uint32 tile_width   = tile->get_resolution_x();
    const mi::Uint32 tile_height  = tile->get_resolution_y();
    const mi::Size   nr_of_pixels = tile_width * static_cast<mi::Size>( tile_height);

    auto* const __restrict data = static_cast<float*>( tile->get_data());
    for( mi::Size i = 0; i < 4*nr_of_pixels; i += 4) {
        float a = mi::math::fast_pow( 1.0f / data[i+3], gamma);
        data[i+0] = static_cast<float>( data[i+0] * a);
        data[i+1] = static_cast<float>( data[i+1] * a);
        data[i+2] = static_cast<float>( data[i+2] * a);
    }
}

// Convert to unassociated alpha, optimized for gamma = 1.0, mi::Uint8/16.
template <class T>
void unassociate_alpha( mi::neuraylib::ITile* tile)
{
    const mi::Uint32 tile_width   = tile->get_resolution_x();
    const mi::Uint32 tile_height  = tile->get_resolution_y();
    const mi::Size   nr_of_pixels = tile_width * static_cast<mi::Size>( tile_height);

    auto bound = static_cast<float>( get_bound( T()));

    T* const __restrict data = static_cast<T*>( tile->get_data());
    for( mi::Size i = 0; i < 4*nr_of_pixels; i += 4) {
        float a = bound / data[i+3];
        data[i+0] = static_cast<T>( std::min( bound, data[i+0] * a));
        data[i+1] = static_cast<T>( std::min( bound, data[i+1] * a));
        data[i+2] = static_cast<T>( std::min( bound, data[i+2] * a));
    }
}

// Convert to unassociated alpha, optimized for gamma = 1.0, mi::Float32.
template <>
void unassociate_alpha<mi::Float32>( mi::neuraylib::ITile* tile)
{
    const mi::Uint32 tile_width   = tile->get_resolution_x();
    const mi::Uint32 tile_height  = tile->get_resolution_y();
    const mi::Size   nr_of_pixels = tile_width * static_cast<mi::Size>( tile_height);

    auto* const __restrict data = static_cast<float*>( tile->get_data());
    for( mi::Size i = 0; i < 4*nr_of_pixels; i += 4) {
        float a = 1.0f / data[i+3];
        data[i+0] = static_cast<float>( data[i+0] * a);
        data[i+1] = static_cast<float>( data[i+1] * a);
        data[i+2] = static_cast<float>( data[i+2] * a);
    }
}

} // namespace

const mi::neuraylib::ITile* associate_alpha(
    mi::neuraylib::IImage_api* image_api, const mi::neuraylib::ITile* tile, mi::Float32 gamma)
{
    const char* pixel_type = tile->get_type();
    IMAGE::Pixel_type pixel_type_enum = IMAGE::convert_pixel_type_string_to_enum( pixel_type);

    switch( pixel_type_enum) {
        case IMAGE::PT_UNDEF:     assert( false); tile->retain(); return tile;

        case IMAGE::PT_SINT8:
        case IMAGE::PT_SINT32:
        case IMAGE::PT_FLOAT32:
        case IMAGE::PT_FLOAT32_2:
        case IMAGE::PT_FLOAT32_3:
        case IMAGE::PT_FLOAT32_4:
        case IMAGE::PT_RGB:
        case IMAGE::PT_RGBE:
        case IMAGE::PT_RGB_16:
        case IMAGE::PT_RGB_FP:    tile->retain(); return tile;

        case IMAGE::PT_RGBA:
        case IMAGE::PT_RGBEA:
        case IMAGE::PT_RGBA_16:
        case IMAGE::PT_COLOR:     break;
    }

    // Convert pixel type "Rgbea" to "Color".
    mi::base::Handle<mi::neuraylib::ITile> tile2;
    if( pixel_type_enum == IMAGE::PT_RGBEA)
        tile2 = image_api->convert_pixel_type( tile, "Color");
    else
        tile2 = image_api->clone_tile( tile);
    tile = nullptr; // prevent accidental misuse

    // Associate alpha.
    if( pixel_type_enum == IMAGE::PT_RGBA)
        gamma == 1.0f
            ? associate_alpha<mi::Uint8>( tile2.get())
            : associate_alpha<mi::Uint8>( tile2.get(), gamma);
    else if( pixel_type_enum == IMAGE::PT_RGBA_16)
        gamma == 1.0f
            ? associate_alpha<mi::Uint16>( tile2.get())
            : associate_alpha<mi::Uint16>( tile2.get(), gamma);
    else if( pixel_type_enum == IMAGE::PT_COLOR || pixel_type_enum == IMAGE::PT_RGBEA)
        gamma == 1.0f
            ? associate_alpha<mi::Float32>( tile2.get())
            : associate_alpha<mi::Float32>( tile2.get(), gamma);
    else
        assert( false);

    // Convert back to pixel type "Rgbea" if necessary.
    if( pixel_type_enum == IMAGE::PT_RGBEA)
        tile2 = image_api->convert_pixel_type( tile2.get(), pixel_type);

    return tile2.extract();
}

mi::neuraylib::ITile* unassociate_alpha(
    mi::neuraylib::IImage_api* image_api, mi::neuraylib::ITile* tile, mi::Float32 gamma)
{
    const char* pixel_type = tile->get_type();
    IMAGE::Pixel_type pixel_type_enum = IMAGE::convert_pixel_type_string_to_enum( pixel_type);

    switch( pixel_type_enum) {
        case IMAGE::PT_UNDEF:     assert( false); tile->retain(); return tile;

        case IMAGE::PT_SINT8:
        case IMAGE::PT_SINT32:
        case IMAGE::PT_FLOAT32:
        case IMAGE::PT_FLOAT32_2:
        case IMAGE::PT_FLOAT32_3:
        case IMAGE::PT_FLOAT32_4:
        case IMAGE::PT_RGB:
        case IMAGE::PT_RGBE:
        case IMAGE::PT_RGB_16:
        case IMAGE::PT_RGB_FP:    tile->retain(); return tile;

        case IMAGE::PT_RGBA:
        case IMAGE::PT_RGBEA:
        case IMAGE::PT_RGBA_16:
        case IMAGE::PT_COLOR:     break;
     }

    // Convert pixel type "Rgbea" to "Color".
    mi::base::Handle<mi::neuraylib::ITile> tile2;
    if( pixel_type_enum == IMAGE::PT_RGBEA)
        tile2 = image_api->convert_pixel_type( tile, "Color");
    else
        tile2 = image_api->clone_tile( tile);
    tile = nullptr; // prevent accidental misuse

    // Associate alpha.
    if( pixel_type_enum == IMAGE::PT_RGBA)
        gamma == 1.0f
            ? unassociate_alpha<mi::Uint8>( tile2.get())
            : unassociate_alpha<mi::Uint8>( tile2.get(), gamma);
    else if( pixel_type_enum == IMAGE::PT_RGBA_16)
        gamma == 1.0f
            ? unassociate_alpha<mi::Uint16>( tile2.get())
            : unassociate_alpha<mi::Uint16>( tile2.get(), gamma);
    else if( pixel_type_enum == IMAGE::PT_COLOR || pixel_type_enum == IMAGE::PT_RGBEA)
        gamma == 1.0f
            ? unassociate_alpha<mi::Float32>( tile2.get())
            : unassociate_alpha<mi::Float32>( tile2.get(), gamma);
    else
        assert( false);

    // Convert back to pixel type "Rgbea" if necessary.
    if( pixel_type_enum == IMAGE::PT_RGBEA)
        tile2 = image_api->convert_pixel_type( tile2.get(), pixel_type);

    return tile2.extract();
}

// Wraps IReader as IOProxy.
class Input_proxy : public OIIO::Filesystem::IOProxy
{
public:
    Input_proxy( mi::neuraylib::IReader* reader);

    const char* proxytype () const override { return "nv_reader"; }
    void close() override { m_reader.reset(); }
#if OIIO_VERSION >= OIIO_MAKE_VERSION(3,0,0)
    int64_t tell() const override { return m_reader->tell_absolute(); }
#else
    int64_t tell() override { return m_reader->tell_absolute(); }
#endif
    bool seek( int64_t offset) override { return m_reader->seek_absolute( offset); }
    size_t read( void* buf, size_t size) override;
    size_t write( const void* buf, size_t size) override;
    size_t pread( void* buf, size_t size, int64_t offset) override;
    size_t pwrite( const void* buf, size_t size, int64_t offset) override;
    size_t size() const override { return m_reader->get_file_size(); }
#if OIIO_VERSION >= OIIO_MAKE_VERSION(3,0,0)
    void flush() override { }
#else
    void flush() const override { }
#endif

private:
    /// The wrapped reader.
    mi::base::Handle<mi::neuraylib::IReader> m_reader;
    /// Lock that protects parallel calls to pread().
    mi::base::Lock m_lock;
};

Input_proxy::Input_proxy( mi::neuraylib::IReader* reader)
  : OIIO::Filesystem::IOProxy( "", OIIO::Filesystem::IOProxy::Read),
    m_reader( reader, mi::base::DUP_INTERFACE)
{
    assert( m_reader);
    assert( m_reader->supports_absolute_access());
}

size_t Input_proxy::read( void* buf, size_t size)
{
    mi::Sint64 result = m_reader->read( static_cast<char*>( buf), size);
    return result == -1 ? 0 : result;
}

size_t Input_proxy::write( const void* buf, size_t size)
{
    assert( false);
    return 0;
}

size_t Input_proxy::pread( void* buf, size_t size, int64_t offset)
{
    mi::base::Lock::Block block( &m_lock);
    mi::Sint64 pos = m_reader->tell_absolute();
    if( pos < 0)
        return 0;

    auto read_pos = static_cast<mi::Sint64>( offset);
    if( pos != read_pos && !m_reader->seek_absolute( read_pos))
        return 0;

    size_t result = read( buf, size);
    if( !m_reader->seek_absolute( pos))
        return 0;

    return result;
}

size_t Input_proxy::pwrite( const void* buf, size_t size, int64_t offset)
{
    assert( false);
    return 0;
}

OIIO::Filesystem::IOProxy* create_input_proxy(
    mi::neuraylib::IReader* reader, bool use_buffer, std::vector<char>* buffer)
{
    if( use_buffer) {
        assert( buffer);
        size_t chunk = 65536;
        mi::Size size = 0;
        while( true) {
            buffer->resize( size + chunk);
            mi::Sint64 result = reader->read( buffer->data() + size, chunk);
            if( result < 0) {
                buffer->clear();
                return nullptr;
            }

            size += static_cast<mi::Size>( result);
            if( result == 0 || reader->eof())
                break;
        }

        buffer->resize( size);
        return new OIIO::Filesystem::IOMemReader(
            buffer->empty() ? nullptr : buffer->data(), buffer->size());
    }

    return new Input_proxy( reader);
}

// Wraps IWriter as IOProxy. Unused (slower than local buffer).
class Output_proxy : public OIIO::Filesystem::IOProxy
{
public:
    Output_proxy( mi::neuraylib::IWriter* writer);

    const char* proxytype () const override { return "nv_writer"; }
    void close() override { m_writer.reset(); }
#if OIIO_VERSION >= OIIO_MAKE_VERSION(3,0,0)
    int64_t tell() const override { return m_writer->tell_absolute(); }
#else
    int64_t tell() override { return m_writer->tell_absolute(); }
#endif
    bool seek( int64_t offset) override { return m_writer->seek_absolute( offset); }
    size_t read( void* buf, size_t size) override;
    size_t write( const void* buf, size_t size) override;
    size_t pread( void* buf, size_t size, int64_t offset) override;
    size_t pwrite( const void* buf, size_t size, int64_t offset) override;
    size_t size() const override { return m_writer->get_file_size(); }
#if OIIO_VERSION >= OIIO_MAKE_VERSION(3,0,0)
    void flush() override { m_writer->flush(); }
#else
    void flush() const override { m_writer->flush(); }
#endif

private:
    /// The wrapped writer.
    mi::base::Handle<mi::neuraylib::IWriter> m_writer;
    /// Lock that protects parallel calls to pwrite().
    mi::base::Lock m_lock;
};

Output_proxy::Output_proxy( mi::neuraylib::IWriter* writer)
  : OIIO::Filesystem::IOProxy( "", OIIO::Filesystem::IOProxy::Write),
    m_writer( writer, mi::base::DUP_INTERFACE)
{
    assert( m_writer);
    assert( m_writer->supports_absolute_access());
}

size_t Output_proxy::read( void* buf, size_t size)
{
    assert( false);
    return 0;
}

size_t Output_proxy::write( const void* buf, size_t size)
{
    mi::Sint64 result = m_writer->write( static_cast<const char*>( buf), size);
    return result == -1 ? 0 : result;
}

size_t Output_proxy::pread( void* buf, size_t size, int64_t offset)
{
    assert( false);
    return 0;
}

size_t Output_proxy::pwrite( const void* buf, size_t size, int64_t offset)
{
    mi::base::Lock::Block block( &m_lock);
    mi::Sint64 pos = m_writer->tell_absolute();
    if( pos < 0)
        return 0;

    auto write_pos = static_cast<mi::Sint64>( offset);
    if( pos != write_pos && !m_writer->seek_absolute( write_pos))
        return 0;

    size_t result = write( buf, size);
    if( !m_writer->seek_absolute( pos))
        return 0;

    return result;
}

OIIO::Filesystem::IOProxy* create_output_proxy( mi::neuraylib::IWriter* writer)
{
    return new Output_proxy( writer);
}

namespace {

template<class T>
void expand_ya_to_rgba(
    mi::Uint32 resolution_x, mi::Uint32 resolution_y, mi::Uint8* data)
{
    const T* src = reinterpret_cast<T*>( data) + 4 * resolution_x * resolution_y;
    T* dst       = reinterpret_cast<T*>( data) + 4 * resolution_x * resolution_y;

    for( mi::Uint32 y = resolution_y; y > 0; --y) { // offset by 1

        src -= 2 * resolution_x;

        for( mi::Uint32 x = resolution_x; x > 0; --x) { // offset by 1
            --src;
            --dst;
            *dst = *src;  // A to A
            --src;
            --dst;
            *dst = *src;  // Y to B
            --dst;
            *dst = *src;  // Y to G
            --dst;
            *dst = *src;  // Y to R
        }
    }
}

} // namespace

void expand_ya_to_rgba(
    int bpc, mi::Uint32 resolution_x, mi::Uint32 resolution_y, mi::Uint8* data)
{
    switch( bpc) {
        case 1: expand_ya_to_rgba<mi::Uint8 >( resolution_x, resolution_y, data); return;
        case 2: expand_ya_to_rgba<mi::Uint16>( resolution_x, resolution_y, data); return;
        case 4: expand_ya_to_rgba<mi::Uint32>( resolution_x, resolution_y, data); return;
    }

    assert( false);
}

namespace {

/// Returns the channel index for which the concatention of \p part_prefix and the channel name
/// equals \p selector.
int get_channel_index(
    const OIIO::ImageSpec& spec, const std::string& part_prefix, const char* selector)
{
    for( int i = 0; i < spec.nchannels;  ++i)
        if( part_prefix + spec.channelnames[i] == selector)
            return i;
    return -1;
}

/// Returns the channel index for which the concatention of \p part_prefix and the channel name
/// equals \p selector1 or \p selector2.
///
/// Search in parallel instead of one after the other mimics what OpenImageIO itself is doing for
/// OpenEXR images.
int get_channel_index(
    const OIIO::ImageSpec& spec,
    const std::string& part_prefix,
    const char* selector1,
    const char* selector2)
{
    for( int i = 0; i < spec.nchannels;  ++i) {
        std::string s = part_prefix + spec.channelnames[i];
        if( s == selector1 || s == selector2)
            return i;
        }
    return -1;
}

/// Returns the range of channel indices for which the concatention of \p part_prefix and the
/// channel name is a prefix of selector_prefix, or (-1,-1) in case of failure.
std::pair<int,int> get_selector_channel_range(
    const OIIO::ImageSpec& spec, const std::string& part_prefix, const std::string& selector_prefix)
{
    int begin = -1;
    int end   = -1;

    size_t n = selector_prefix.size();

    for( int i = 0; i < spec.nchannels;  ++i) {
        if( (part_prefix + spec.channelnames[i]).substr( 0, n) == selector_prefix) {
            // Reject layers with non-contiguous channels.
            if( end != -1)
                return std::pair<int,int>( -1, -1);
            // Reject layers that contain nested layers.
            if( spec.channelnames[i].find( '.', n) != std::string::npos)
                return std::pair<int,int>( -1, -1);
            if( begin == -1)
                begin = i;
        } else {
            if( (begin != -1) && (end == -1))
                end = i;
        }
    }

    if( (begin != -1) && (end == -1))
        end = spec.channelnames.size();

    assert( !((begin == -1) ^ (end == -1)));
    return std::pair<int,int>( begin, end);
}

/// Computes an image spec with only the given channel range.
///
/// \note The computed image spec does \em not match the input image, do \em not pass it to any OIIO
///       functions. It is used as input for get_pixel_type() and to transport the modified channel
///       names.
///
/// \param input           The input spec with all channels.
/// \param channel_begin   The first channel index to import.
/// \param channel_end     The last channel index+1 to import.
/// \param prefix          The prefix to strip from all channel names.
/// \return                The computed image spec.
OIIO::ImageSpec extract_channels(
    const OIIO::ImageSpec& input,
    int channel_begin,
    int channel_end,
    const std::string& prefix)
{
    OIIO::ImageSpec output = input;

    output.nchannels = channel_end - channel_begin;

    if( !input.channelformats.empty())
        output.channelformats = std::vector<OIIO::TypeDesc>(
            input.channelformats.begin() + channel_begin,
            input.channelformats.begin() + channel_end);

    output.channelnames = std::vector<std::string>(
        input.channelnames.begin() + channel_begin,
        input.channelnames.begin() + channel_end);
    size_t n = prefix.size();
    for( auto& s: output.channelnames) {
        assert( s.substr( 0, n) == prefix);
        s = s.substr( n);
    }

    output.alpha_channel = get_channel_index( output, std::string(), "A", "Alpha");
    output.z_channel     = get_channel_index( output, std::string(), "Z");

    return output;
}

} // namespace

bool compute_properties(
    mi::neuraylib::IImage_api* image_api,
    OIIO::ImageInput* input,
    const char* selector,
    mi::Uint32& subimage,
    mi::Uint32& resolution_x,
    mi::Uint32& resolution_y,
    mi::Uint32& resolution_z,
    IMAGE::Pixel_type& pixel_type,
    mi::base::Handle<const mi::neuraylib::IColor_space>& color_space,
    mi::Float32& legacy_gamma,
    std::vector<std::string>& channel_names,
    mi::Sint32& channel_start,
    mi::Sint32& channel_end)
{
    assert( input);
    assert( image_api);

    // No selector, use first subimage.
    if( !selector) {
        subimage      = 0;
        const OIIO::ImageSpec& spec = input->spec();
        resolution_x  = spec.width;
        resolution_y  = spec.height;
        resolution_z  = spec.depth;
        pixel_type    = get_pixel_type( spec);
        color_space   = get_color_space( image_api, spec);
        legacy_gamma  = get_gamma( spec, /*support_cs_legacy*/ true);
        channel_names = spec.channelnames;
        channel_start = 0;
        channel_end   = IMAGE::get_components_per_pixel( pixel_type);
        return (pixel_type != IMAGE::PT_UNDEF) && color_space && (legacy_gamma != 0.0f);
    }

    std::string selector_prefix = std::string( selector) + '.';

    // Loop over subimages.
    subimage = 0;
    while( true) {

        const OIIO::ImageSpec& spec = input->spec();

        // Check whether the part name (if available) is a prefix of the selector.
        std::string part_prefix = spec.get_string_attribute( "oiio:subimagename");
        if( !part_prefix.empty())
            part_prefix += '.';
        if( selector_prefix.substr( 0, part_prefix.size()) == part_prefix) {

            // Check whether selector matches exactly one particular channel name
            int channel = get_channel_index( spec, part_prefix, selector);
            if( channel != -1) {
                resolution_x  = spec.width;
                resolution_y  = spec.height;
                resolution_z  = spec.depth;
                std::string strip_prefix = selector + part_prefix.size();
                OIIO::ImageSpec modified_spec
                    = extract_channels( spec, channel, channel+1, strip_prefix);
                pixel_type    = get_pixel_type( modified_spec);
                color_space   = get_color_space( image_api, modified_spec);
                legacy_gamma  = get_gamma( modified_spec, /*support_cs_legacy*/ true);
                channel_names = modified_spec.channelnames;
                channel_start = channel;
                channel_end   = channel+1;
                return (pixel_type != IMAGE::PT_UNDEF) && color_space && (legacy_gamma != 0.0f);
            }

            // Check whether selector matches a layer
            std::pair<int,int> range
                = get_selector_channel_range( spec, part_prefix, selector_prefix);
            if( range.first != -1) {
                resolution_x  = spec.width;
                resolution_y  = spec.height;
                resolution_z  = spec.depth;
                std::string strip_prefix = selector_prefix.substr( part_prefix.size());
                OIIO::ImageSpec modified_spec
                    = extract_channels( spec, range.first, range.second, strip_prefix);
                pixel_type    = get_pixel_type( modified_spec);
                color_space   = get_color_space( image_api, modified_spec);
                legacy_gamma  = get_gamma( modified_spec, /*support_cs_legacy*/ true);
                channel_names = modified_spec.channelnames;
                channel_start = range.first;
                channel_end   = range.second;
                return (pixel_type != IMAGE::PT_UNDEF) && color_space && (legacy_gamma != 0.0f);
            }

        }

        if( !input->seek_subimage( ++subimage, /*miplevel*/ 0))
            break;
    }

    // No channel/layer matches the selector
    subimage      = 0;
    resolution_x  = 1;
    resolution_y  = 1;
    resolution_z  = 1;
    pixel_type    = IMAGE::PT_UNDEF;
    color_space.reset();
    legacy_gamma  = 0.0f;
    channel_names.clear();
    channel_start = -1;
    channel_end   = -1;
    return false;
}

std::string get_oiio_colorspace( float gamma)
{
    if( gamma <= 0.0f)
        return {};
    if( gamma == 1.0f)
        return "linear";
    if( gamma == 2.2f)
        return "sRGB";

    char buffer[22];
    snprintf( buffer, sizeof( buffer), "Gamma%.9g", gamma);
    return buffer;
}

std::string get_oiio_colorspace(
    mi::neuraylib::IImage_api* image_api, const mi::neuraylib::IColor_space* color_space)
{
    if( g_simplified_color_space_metadata_on_export)
        return get_oiio_colorspace( image_api->project_to_gamma( color_space));

    if( !color_space)
        return {};

    for( auto& mapping: COLOR_SPACE_MAPPINGS)
        if( matches( color_space, mapping))
            return mapping.oiio_name;

    return get_oiio_colorspace( image_api->project_to_gamma( color_space));
}

bool option_to_flag(
    mi::neuraylib::IDebug_configuration* debug_configuration, const char* key, bool& value)
{
    mi::base::Handle<const mi::IString> v( debug_configuration->get_option( key));
    if( !v)
        return true;

    bool tmp = false;
    std::stringstream s;
    s << v->get_c_str();
    s >> std::boolalpha >> tmp;
    if( s.fail() || !s.eof())
        return false;

    value = tmp;
    return true;
}

} // namespace MI_OIIO

} // namespace MI
