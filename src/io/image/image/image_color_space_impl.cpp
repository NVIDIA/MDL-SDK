/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "pch.h"

#include "image_color_space_impl.h"

#include <mi/math/color.h>

#include <cmath>
#include <cstring>
#include <sstream>

#include <base/lib/log/i_log_assert.h>

#include "i_image.h"

namespace MI {

namespace IMAGE {

namespace {

// The only purpose of these aliases with short names is to make the definition table below more
// readable. Do not use the aliases for anything else.

const Primaries PR_NONE     = {};
const Primaries PR_AP1      = { COLOR_SPACE_RED_PRIMARY_AP1,
                                COLOR_SPACE_GREEN_PRIMARY_AP1,
                                COLOR_SPACE_BLUE_PRIMARY_AP1 };
const Primaries PR_AP0      = { COLOR_SPACE_RED_PRIMARY_AP0,
                                COLOR_SPACE_GREEN_PRIMARY_AP0,
                                COLOR_SPACE_BLUE_PRIMARY_AP0 };
const Primaries PR_REC709   = { COLOR_SPACE_RED_PRIMARY_REC709,
                                COLOR_SPACE_GREEN_PRIMARY_REC709,
                                COLOR_SPACE_BLUE_PRIMARY_REC709 };
const Primaries PR_P3D65    = { COLOR_SPACE_RED_PRIMARY_P3D65,
                                COLOR_SPACE_GREEN_PRIMARY_P3D65,
                                COLOR_SPACE_BLUE_PRIMARY_P3D65 };
const Primaries PR_REC2020  = { COLOR_SPACE_RED_PRIMARY_REC2020,
                                COLOR_SPACE_GREEN_PRIMARY_REC2020,
                                COLOR_SPACE_BLUE_PRIMARY_REC2020 };
const Primaries PR_ADOBERGB = { COLOR_SPACE_RED_PRIMARY_ADOBERGB,
                                COLOR_SPACE_GREEN_PRIMARY_ADOBERGB,
                                COLOR_SPACE_BLUE_PRIMARY_ADOBERGB };
const Primaries PR_CIEXYZ   = { COLOR_SPACE_RED_PRIMARY_CIEXYZ,
                                COLOR_SPACE_GREEN_PRIMARY_CIEXYZ,
                                COLOR_SPACE_BLUE_PRIMARY_CIEXYZ };

const mi::Float32_2_struct WP_NONE = {};
const mi::Float32_2_struct WP_D60  = COLOR_SPACE_WHITE_POINT_D60;
const mi::Float32_2_struct WP_D65  = COLOR_SPACE_WHITE_POINT_D65;
const mi::Float32_2_struct WP_E    = COLOR_SPACE_WHITE_POINT_E;

const mi::Float32 GA_DATA     = COLOR_SPACE_GAMMA_DATA;
const mi::Float32 GA_METADATA = COLOR_SPACE_GAMMA_METADATA;
const mi::Float32 GA_LEGACY   = COLOR_SPACE_GAMMA_LEGACY;
const mi::Float32 GA_LINEAR   = COLOR_SPACE_GAMMA_LINEAR;
const mi::Float32 GA_G18      = COLOR_SPACE_GAMMA_G18;
const mi::Float32 GA_G22      = COLOR_SPACE_GAMMA_G22;
const mi::Float32 GA_G24      = COLOR_SPACE_GAMMA_G24;
const mi::Float32 GA_ADOBERGB = COLOR_SPACE_GAMMA_ADOBERGB;
const mi::Float32 GA_SRGB     = COLOR_SPACE_GAMMA_SRGB;

const mi::Float32 LB_NONE = COLOR_SPACE_LINEAR_BIAS_NONE;
const mi::Float32 LB_SRGB = COLOR_SPACE_LINEAR_BIAS_SRGB;

const char* const OR_LIN_AP1       = COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_AP1;
const char* const OR_LIN_AP0       = COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_AP0;
const char* const OR_LIN_REC709    = COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709;
const char* const OR_LIN_P3D65     = COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_P3D65;
const char* const OR_LIN_REC2020   = COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC2020;
const char* const OR_LIN_ADOBERGB  = COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_ADOBERGB;
const char* const OR_LIN_CIEXYZD65 = COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_CIEXYZD65;
const char* const OR_SRGB_REC709   = COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709;
const char* const OR_G24_REC709    = COLOR_SPACE_ORIGIN_IDENTIFIER_G24_REC709;
const char* const OR_G22_REC709    = COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709;
const char* const OR_G18_REC709    = COLOR_SPACE_ORIGIN_IDENTIFIER_G18_REC709;
const char* const OR_SRGB_AP1      = COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_AP1;
const char* const OR_G22_AP1       = COLOR_SPACE_ORIGIN_IDENTIFIER_G22_AP1;
const char* const OR_SRGB_P3D65    = COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_P3D65;
const char* const OR_G22_ADOBERGB  = COLOR_SPACE_ORIGIN_IDENTIFIER_G22_ADOBERGB;
const char* const OR_DATA          = COLOR_SPACE_ORIGIN_IDENTIFIER_DATA;
const char* const OR_METADATA      = COLOR_SPACE_ORIGIN_IDENTIFIER_METADATA;
const char* const OR_LEGACY        = COLOR_SPACE_ORIGIN_IDENTIFIER_LEGACY;

const Color_space_definition COLOR_SPACE_DEFINITIONS[] = {
    { PR_AP1,      WP_D60,  GA_LINEAR,   LB_NONE, WP_D60,  OR_LIN_AP1       },
    { PR_AP0,      WP_D60,  GA_LINEAR,   LB_NONE, WP_D60,  OR_LIN_AP0       },
    { PR_REC709,   WP_D65,  GA_LINEAR,   LB_NONE, WP_D65,  OR_LIN_REC709    },
    { PR_P3D65,    WP_D65,  GA_LINEAR,   LB_NONE, WP_D65,  OR_LIN_P3D65     },
    { PR_REC2020,  WP_D65,  GA_LINEAR,   LB_NONE, WP_D65,  OR_LIN_REC2020   },
    { PR_ADOBERGB, WP_D65,  GA_LINEAR,   LB_NONE, WP_D65,  OR_LIN_ADOBERGB  },
    { PR_CIEXYZ,   WP_E,    GA_LINEAR,   LB_NONE, WP_D65,  OR_LIN_CIEXYZD65 },
    { PR_REC709,   WP_D65,  GA_SRGB,     LB_SRGB, WP_D65,  OR_SRGB_REC709   },
    { PR_REC709,   WP_D65,  GA_G24,      LB_NONE, WP_D65,  OR_G24_REC709    },
    { PR_REC709,   WP_D65,  GA_G22,      LB_NONE, WP_D65,  OR_G22_REC709    },
    { PR_REC709,   WP_D65,  GA_G18,      LB_NONE, WP_D65,  OR_G18_REC709    },
    { PR_AP1,      WP_D60,  GA_SRGB,     LB_SRGB, WP_D60,  OR_SRGB_AP1      },
    { PR_AP1,      WP_D60,  GA_G22,      LB_NONE, WP_D60,  OR_G22_AP1       },
    { PR_P3D65,    WP_D65,  GA_SRGB,     LB_SRGB, WP_D65,  OR_SRGB_P3D65    },
    { PR_ADOBERGB, WP_D65,  GA_ADOBERGB, LB_NONE, WP_D65,  OR_G22_ADOBERGB  },
    { PR_NONE,     WP_NONE, GA_DATA,     LB_NONE, WP_NONE, OR_DATA          },
    { PR_NONE,     WP_NONE, GA_METADATA, LB_NONE, WP_NONE, OR_METADATA      },
    { PR_NONE,     WP_NONE, GA_LEGACY,   LB_NONE, WP_NONE, OR_LEGACY        }
};

} // anonymous namespace

const Color_space_definition* get_color_space_definition( const char* origin_identifier)
{
    if( !origin_identifier)
        return nullptr;

    for( const Color_space_definition& definition: COLOR_SPACE_DEFINITIONS)
        if( std::strcmp( origin_identifier, definition.origin_identifier) == 0)
            return &definition;

    return nullptr;
}

Color_space_definition get_color_space_definition( mi::Float32 gamma)
{
    if( gamma == 0.0f)
        return *get_color_space_definition( COLOR_SPACE_ORIGIN_IDENTIFIER_LEGACY);
    if( gamma == COLOR_SPACE_GAMMA_LINEAR)
        return *get_color_space_definition( COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709);
    if( gamma == COLOR_SPACE_GAMMA_G22)
        return *get_color_space_definition( COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709);

    Color_space_definition result
        = *get_color_space_definition( COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709);
    result.gamma = gamma;
    result.origin_identifier = nullptr;
    return result;
}

mi::Float32 project_to_gamma( mi::Float32 gamma, mi::Float32 linear_bias)
{
    if( gamma == COLOR_SPACE_GAMMA_LEGACY || gamma == COLOR_SPACE_GAMMA_METADATA)
        return COLOR_SPACE_GAMMA_DATA;
    if( linear_bias != 0.0f)
        return COLOR_SPACE_GAMMA_PROJECTION_SRGB;
    return gamma;
}

mi::neuraylib::IColor_space* create_color_space(
    const mi::Float32_2_struct& red_primary,
    const mi::Float32_2_struct& green_primary,
    const mi::Float32_2_struct& blue_primary,
    const mi::Float32_2_struct& white_point,
    mi::Float32 gamma,
    mi::Float32 linear_bias,
    const mi::Float32_2_struct& adaptation_white_point,
    const char* origin_identifier)
{
    return new Color_space_impl(
        red_primary,
        green_primary,
        blue_primary,
        white_point,
        gamma,
        linear_bias,
        adaptation_white_point,
        origin_identifier);
}

mi::neuraylib::IColor_space* create_color_space( const char* origin_identifier)
{
    const Color_space_definition* definition = get_color_space_definition( origin_identifier);
    if( !definition)
        return nullptr;

    return create_color_space(
        definition->primaries.red,
        definition->primaries.green,
        definition->primaries.blue,
        definition->white_point,
        definition->gamma,
        definition->linear_bias,
        definition->adaptation_white_point,
        definition->origin_identifier);
}

mi::neuraylib::IColor_space* create_color_space( mi::Float32 gamma)
{
    Color_space_definition definition = get_color_space_definition( gamma);
    return create_color_space(
        definition.primaries.red,
        definition.primaries.green,
        definition.primaries.blue,
        definition.white_point,
        definition.gamma,
        definition.linear_bias,
        definition.adaptation_white_point,
        definition.origin_identifier);
}

mi::Float32 project_to_gamma( const mi::neuraylib::IColor_space* color_space)
{
    if( !color_space)
        return COLOR_SPACE_GAMMA_DATA;
    return project_to_gamma( color_space->get_gamma(), color_space->get_linear_bias());
}

mi::neuraylib::IColor_space* clone_color_space(
    const mi::neuraylib::IColor_space* color_space)
{
    if( !color_space)
        return nullptr;

    return create_color_space(
        color_space->get_red_primary(),
        color_space->get_green_primary(),
        color_space->get_blue_primary(),
        color_space->get_white_point(),
        color_space->get_gamma(),
        color_space->get_linear_bias(),
        color_space->get_adaptation_white_point(),
        color_space->get_origin_identifier());
}

namespace {

mi::Sint32 compare_float32( mi::Float32 lhs, mi::Float32 rhs, mi::Float32 epsilon)
{
    if( epsilon > 0 && std::abs( lhs-rhs) <= epsilon)
        return 0;
    if( lhs < rhs)
        return -1;
    if( lhs > rhs)
        return +1;
    return 0;
}

} // anonymous namespace

mi::Sint32 compare_color_spaces(
    const mi::neuraylib::IColor_space* lhs,
    const mi::neuraylib::IColor_space* rhs,
    mi::Float32 epsilon)
{
    if( !lhs && !rhs)
        return 0;
    if( !lhs)
        return -1;
    if( !rhs)
        return +1;

    mi::Float32_2_struct lhs_red = lhs->get_red_primary();
    mi::Float32_2_struct rhs_red = rhs->get_red_primary();
    mi::Sint32 result = compare_float32( lhs_red.x, rhs_red.x, epsilon);
    if( result != 0)
        return result;
    result = compare_float32( lhs_red.y, rhs_red.y, epsilon);
    if( result != 0)
        return result;

    mi::Float32_2_struct lhs_green = lhs->get_green_primary();
    mi::Float32_2_struct rhs_green = rhs->get_green_primary();
    result = compare_float32( lhs_green.x, rhs_green.x, epsilon);
    if( result != 0)
        return result;
    result = compare_float32( lhs_green.y, rhs_green.y, epsilon);
    if( result != 0)
        return result;

    mi::Float32_2_struct lhs_blue = lhs->get_blue_primary();
    mi::Float32_2_struct rhs_blue = rhs->get_blue_primary();
    result = compare_float32( lhs_blue.x, rhs_blue.x, epsilon);
    if( result != 0)
        return result;
    result = compare_float32( lhs_blue.y, rhs_blue.y, epsilon);
    if( result != 0)
        return result;

    mi::Float32_2_struct lhs_white = lhs->get_white_point();
    mi::Float32_2_struct rhs_white = rhs->get_white_point();
    result = compare_float32( lhs_white.x, rhs_white.x, epsilon);
    if( result != 0)
        return result;
    result = compare_float32( lhs_white.y, rhs_white.y, epsilon);
    if( result != 0)
        return result;

    result = compare_float32( lhs->get_gamma(), rhs->get_gamma(), epsilon);
    if( result != 0)
        return result;

    result = compare_float32( lhs->get_linear_bias(), rhs->get_linear_bias(), epsilon);
    if( result != 0)
        return result;
    mi::Float32_2_struct lhs_adaptation_white = lhs->get_adaptation_white_point();
    mi::Float32_2_struct rhs_adaptation_white = rhs->get_adaptation_white_point();
    result = compare_float32( lhs_adaptation_white.x, rhs_adaptation_white.x, epsilon);
    if( result != 0)
        return result;
    return compare_float32( lhs_adaptation_white.y, rhs_adaptation_white.y, epsilon);
}

std::string log_color_space( const mi::neuraylib::IColor_space* color_space)
{
    if( !color_space)
        return {};

    const char* origin_identifier = color_space->get_origin_identifier();
    if( origin_identifier)
        return origin_identifier;

    mi::Float32_2_struct red_primary   = color_space->get_red_primary();
    mi::Float32_2_struct green_primary = color_space->get_green_primary();
    mi::Float32_2_struct blue_primary  = color_space->get_blue_primary();
    mi::Float32_2_struct white_point   = color_space->get_white_point();
    mi::Float32_2_struct adaptation_white_point = color_space->get_adaptation_white_point();

    std::ostringstream s;
    s << red_primary.x   << '/' << red_primary.y   << '/'
      << green_primary.x << '/' << green_primary.y << '/'
      << blue_primary.x  << '/' << blue_primary.y  << '/'
      << white_point.x   << '/' << white_point.y   << '/'
      << color_space->get_gamma() << '/' << color_space->get_linear_bias() << '/'
      << adaptation_white_point.x << '/' << adaptation_white_point.y;
    return s.str();
}

/// Indicates whether \p color_space is a special color space without a numerical transformation.
bool is_unsupported_color_space( const mi::neuraylib::IColor_space* color_space)
{
    mi::Float32 gamma = color_space->get_gamma();
    return gamma == COLOR_SPACE_GAMMA_DATA
        || gamma == COLOR_SPACE_GAMMA_METADATA
        || gamma == COLOR_SPACE_GAMMA_LEGACY;
}

namespace {

/// Indicates whether all matrix elements are finite.
bool is_finite( const mi::Float32_3_3& matrix)
{
    for( mi::Float32 value : matrix)
        if( !std::isfinite( value))
            return false;
    return true;
}

/// Indicates whether all matrix elements are finite.
bool is_finite( const mi::Float64_3_3& matrix)
{
    for( mi::Float64 value : matrix)
        if( !std::isfinite( value))
            return false;
    return true;
}

/// Inverts \p matrix in \p result and indicates success or failure.
bool invert( const mi::Float64_3_3& matrix, mi::Float64_3_3& result)
{
    mi::Float64 determinant = matrix.det33();
    if( !std::isfinite( determinant) || std::abs( determinant) < 1.0e-12)
        return false;

    result = matrix;
    return result.invert() && is_finite( result);
}

/// Converts an xy chromaticity to XYZ coordinates and indicates success or failure.
bool xy_to_xyz( const mi::Float32_2_struct& xy, mi::Float64_3& xyz)
{
    mi::Float64 x = xy.x;
    mi::Float64 y = xy.y;
    if( !std::isfinite( x) || !std::isfinite( y) || std::abs( y) < 1.0e-12)
        return false;

    xyz[0] = x / y;
    xyz[1] = 1.0;
    xyz[2] = (1.0 - x - y) / y;
    return std::isfinite( xyz[0]) && std::isfinite( xyz[2]);
}

/// Indicates whether two chromaticities are identical.
bool equal_chromaticities(
    const mi::Float32_2_struct& lhs, const mi::Float32_2_struct& rhs)
{
    return lhs.x == rhs.x && lhs.y == rhs.y;
}

/// Indicates whether two color spaces have identical primaries.
bool equal_primaries(
    const mi::neuraylib::IColor_space* lhs, const mi::neuraylib::IColor_space* rhs)
{
    return equal_chromaticities( lhs->get_red_primary(), rhs->get_red_primary())
        && equal_chromaticities( lhs->get_green_primary(), rhs->get_green_primary())
        && equal_chromaticities( lhs->get_blue_primary(), rhs->get_blue_primary());
}

/// Indicates whether two color spaces have identical white points.
bool equal_white_points(
    const mi::neuraylib::IColor_space* lhs, const mi::neuraylib::IColor_space* rhs)
{
    return equal_chromaticities( lhs->get_white_point(), rhs->get_white_point());
}

/// Indicates whether two color spaces have identical adaptation white points.
bool equal_adaptation_white_points(
    const mi::neuraylib::IColor_space* lhs, const mi::neuraylib::IColor_space* rhs)
{
    return equal_chromaticities(
        lhs->get_adaptation_white_point(), rhs->get_adaptation_white_point());
}

/// Computes the RGB-to-XYZ matrix for \p color_space and indicates success or failure.
bool get_rgb_to_xyz(
    const mi::neuraylib::IColor_space* color_space, mi::Float64_3_3& result)
{
    mi::Float32_2_struct r = color_space->get_red_primary();
    mi::Float32_2_struct g = color_space->get_green_primary();
    mi::Float32_2_struct b = color_space->get_blue_primary();

    mi::Float32_2_struct white_point = color_space->get_white_point();

    mi::Float64_3 white;
    if( !xy_to_xyz( white_point, white))
        return false;

    mi::Float64_3_3 primaries(
        r.x,         g.x,         b.x,
        r.y,         g.y,         b.y,
        1.0-r.x-r.y, 1.0-g.x-g.y, 1.0-b.x-b.y);
    if( !is_finite( primaries))
        return false;

    mi::Float64_3_3 inverse_primaries;
    if( !invert( primaries, inverse_primaries))
        return false;

    mi::Float64_3 scale = inverse_primaries * white;

    // result = primaries * diag(scale)
    for( mi::Size row = 0; row < 3; ++row)
        for( mi::Size column = 0; column < 3; ++column)
            result( row, column) = primaries( row, column) * scale[column];

    return is_finite( result);
}

/// Prepares the transfer function for \p color_space and indicates success or failure.
bool prepare_transfer(
    const mi::neuraylib::IColor_space* color_space, Transfer_function& result)
{
    mi::Float32 gamma = color_space->get_gamma();
    mi::Float32 bias  = color_space->get_linear_bias();
    if( !std::isfinite( gamma) || !std::isfinite( bias) || gamma <= 0.0f || bias < 0.0f)
        return false;

    result.gamma = gamma;
    result.inverse_gamma = 1.0f / gamma;
    if( gamma == 1.0f) {
        result.kind = Transfer_function::TK_LINEAR;
        return true;
    }
    if( bias == 0.0f) {
        result.kind = Transfer_function::TK_POWER;
        return true;
    }
    if( gamma == COLOR_SPACE_GAMMA_SRGB
        && bias == COLOR_SPACE_LINEAR_BIAS_SRGB) {
        result.kind = Transfer_function::TK_PIECEWISE;
        result.gamma = COLOR_SPACE_GAMMA_SRGB;
        result.inverse_gamma = 1.0f / result.gamma;
        result.scale = COLOR_SPACE_SCALE_SRGB;
        result.offset = COLOR_SPACE_OFFSET_SRGB;
        result.encoded_breakpoint = COLOR_SPACE_ENCODED_BREAKPOINT_SRGB;
        result.linear_breakpoint = COLOR_SPACE_LINEAR_BREAKPOINT_SRGB;
        result.linear_slope = COLOR_SPACE_LINEAR_SLOPE_SRGB;
        return true;
    }

    // Match NanoColor's biased transfer-curve parameterization. The bias is the additive
    // constant of the non-linear section, not a breakpoint in the linear domain. A gamma of
    // exactly 1.0 has been handled above; smaller values have no continuous toe.
    if( gamma < 1.0f)
        return false;

    result.kind = Transfer_function::TK_PIECEWISE;
    mi::Float32 gamma_minus_one = gamma - 1.0f;
    mi::Float32 base = gamma * bias / (gamma_minus_one * (1.0f + bias));
    mi::Float32 power = std::pow( base, gamma);
    result.scale = 1.0f + bias;
    result.offset = bias;
    result.encoded_breakpoint = bias / gamma_minus_one;
    result.linear_slope = bias / (gamma_minus_one * power);
    result.linear_breakpoint = result.encoded_breakpoint / result.linear_slope;
    return std::isfinite( result.scale)
        && std::isfinite( result.offset)
        && std::isfinite( result.encoded_breakpoint)
        && std::isfinite( result.linear_breakpoint)
        && std::isfinite( result.linear_slope)
        && result.encoded_breakpoint > 0.0f
        && result.linear_breakpoint > 0.0f
        && result.linear_slope > 0.0f;
}

/// Computes the Bradford adaptation matrix and indicates success or failure.
bool get_chromatic_adaptation(
    const mi::neuraylib::IColor_space* old_color_space,
    const mi::neuraylib::IColor_space* new_color_space,
    mi::Float64_3_3& result)
{
    ASSERT( M_IMAGE, !equal_adaptation_white_points( old_color_space, new_color_space));

    mi::Float32_2_struct old_white_point = old_color_space->get_adaptation_white_point();
    mi::Float32_2_struct new_white_point = new_color_space->get_adaptation_white_point();

    mi::Float64_3 old_white, new_white;
    if(    !xy_to_xyz( old_white_point, old_white)
        || !xy_to_xyz( new_white_point, new_white))
        return false;

    mi::Float64_3_3 bradford(
         0.8951,  0.2664, -0.1614,
        -0.7502,  1.7135,  0.0367,
         0.0389, -0.0685,  1.0296);
    mi::Float64_3_3 inverse_bradford;
    if( !invert( bradford, inverse_bradford))
        return false;

    mi::Float64_3 old_cone = bradford * old_white;
    mi::Float64_3 new_cone = bradford * new_white;
    for( mi::Size i = 0; i < 3; ++i)
        if(    !std::isfinite( old_cone[i])
            || !std::isfinite( new_cone[i])
            || std::abs( old_cone[i]) < 1.0e-12)
            return false;

    mi::Float64_3_3 scale(
        new_cone[0] / old_cone[0], 0.0, 0.0,
        0.0, new_cone[1] / old_cone[1], 0.0,
        0.0, 0.0, new_cone[2] / old_cone[2]);
    result = inverse_bradford * scale * bradford;
    return is_finite( result);
}

} // anonymous namespace

/// Prepares the conversion between two color spaces and indicates success or failure.
bool prepare_color_space_conversion(
    const mi::neuraylib::IColor_space* old_color_space,
    const mi::neuraylib::IColor_space* new_color_space,
    bool adapt_white_point,
    Color_space_conversion& result)
{
    ASSERT( M_IMAGE, compare_color_spaces( old_color_space, new_color_space) != 0);

    if( !prepare_transfer( old_color_space, result.old_transfer))
        return false;

    if( !prepare_transfer( new_color_space, result.new_transfer))
        return false;

    bool same_white_point = equal_white_points( old_color_space, new_color_space);
    bool same_primaries = equal_primaries( old_color_space, new_color_space);
    bool same_adaptation_white_point
        = equal_adaptation_white_points( old_color_space, new_color_space);

    if( same_white_point
        && same_primaries
        && (!adapt_white_point || same_adaptation_white_point)) {
        result.matrix = mi::Float32_3_3( 1.0f);
        result.transform_primaries = false;
        return true;
    }

    mi::Float64_3_3 old_rgb_to_xyz, new_rgb_to_xyz;
    if(    !get_rgb_to_xyz( old_color_space, old_rgb_to_xyz)
        || !get_rgb_to_xyz( new_color_space, new_rgb_to_xyz))
        return false;

    mi::Float64_3_3 xyz_to_new_rgb;
    if( !invert( new_rgb_to_xyz, xyz_to_new_rgb))
        return false;

    mi::Float64_3_3 adaptation( 1.0);
    if( adapt_white_point
        && !same_adaptation_white_point
        && !get_chromatic_adaptation( old_color_space, new_color_space, adaptation))
        return false;

    mi::Float64_3_3 matrix = xyz_to_new_rgb * adaptation * old_rgb_to_xyz;
    result.matrix = mi::Float32_3_3( matrix);
    result.transform_primaries = is_finite( result.matrix);
    return result.transform_primaries;
}

namespace {

/// Computes an approximate power while passing non-positive values through unchanged.
MI_FORCE_INLINE mi::Float32 power_with_negative_pass_through(
    mi::Float32 value, mi::Float32 exponent)
{
    return value <= 0.0f ? value : mi::math::fast_pow( value, exponent);
}

/// Decodes \p value with a compile-time-selected transfer operation.
template <Transfer_function::Kind Operation>
MI_FORCE_INLINE mi::Float32 decode_transfer(
    const Transfer_function& transfer, mi::Float32 value)
{
    if constexpr( Operation == Transfer_function::TK_LINEAR)
        return value;
    if constexpr( Operation == Transfer_function::TK_POWER)
        return power_with_negative_pass_through( value, transfer.gamma);
    return value <= transfer.encoded_breakpoint
        ? value / transfer.linear_slope
        : mi::math::fast_pow(
            (value + transfer.offset) / transfer.scale, transfer.gamma);
}

/// Encodes linear \p value with a compile-time-selected transfer operation.
template <Transfer_function::Kind Operation>
MI_FORCE_INLINE mi::Float32 encode_transfer(
    const Transfer_function& transfer, mi::Float32 value)
{
    if constexpr( Operation == Transfer_function::TK_LINEAR)
        return value;
    if constexpr( Operation == Transfer_function::TK_POWER)
        return power_with_negative_pass_through( value, transfer.inverse_gamma);
    return value <= transfer.linear_breakpoint
        ? value * transfer.linear_slope
        : transfer.scale * mi::math::fast_pow( value, transfer.inverse_gamma)
            - transfer.offset;
}

#if defined(HAS_SSE) || defined(SSE_INTRINSICS)

/// Selects one value per lane. Comparison intrinsics produce the all-one/all-zero masks expected
/// by the bitwise operations below.
MI_FORCE_INLINE __m128 select4( __m128 mask, __m128 true_value, __m128 false_value)
{
    return _mm_or_ps( _mm_and_ps( mask, true_value), _mm_andnot_ps( mask, false_value));
}

/// Computes four approximate powers while passing non-positive values through unchanged.
MI_FORCE_INLINE __m128 power_with_negative_pass_through4( __m128 value, __m128 exponent)
{
    __m128 non_positive = _mm_cmple_ps( value, _mm_setzero_ps());
    __m128 magnitude = _mm_andnot_ps( _mm_set1_ps( -0.0f), value);
    return select4( non_positive, value, fast_pow4( magnitude, exponent));
}

/// Broadcast SIMD constants for one transfer function. Constructed once per buffer conversion.
struct Transfer_function4
{
    __m128 gamma;
    __m128 inverse_gamma;
    __m128 scale;
    __m128 offset;
    __m128 encoded_breakpoint;
    __m128 linear_breakpoint;
    __m128 linear_slope;
};

Transfer_function4 prepare_transfer4( const Transfer_function& transfer)
{
    Transfer_function4 result;
    result.gamma = _mm_set1_ps( transfer.gamma);
    result.inverse_gamma = _mm_set1_ps( transfer.inverse_gamma);
    result.scale = _mm_set1_ps( transfer.scale);
    result.offset = _mm_set1_ps( transfer.offset);
    result.encoded_breakpoint = _mm_set1_ps( transfer.encoded_breakpoint);
    result.linear_breakpoint = _mm_set1_ps( transfer.linear_breakpoint);
    result.linear_slope = _mm_set1_ps( transfer.linear_slope);
    return result;
}

/// Decodes four values with a compile-time-selected transfer operation.
template <Transfer_function::Kind Operation>
MI_FORCE_INLINE __m128 decode_transfer4( const Transfer_function4& transfer, __m128 value)
{
    if constexpr( Operation == Transfer_function::TK_LINEAR)
        return value;
    if constexpr( Operation == Transfer_function::TK_POWER)
        return power_with_negative_pass_through4( value, transfer.gamma);

    // Evaluate both parts of the piecewise transfer function. The lane mask below selects the
    // applicable result independently for each value.
    __m128 linear = _mm_div_ps( value, transfer.linear_slope);
    __m128 nonlinear_base = _mm_div_ps( _mm_add_ps( value, transfer.offset), transfer.scale);
    __m128 nonlinear = fast_pow4( nonlinear_base, transfer.gamma);

    // Values at and below the encoded breakpoint use the linear toe.
    __m128 linear_mask = _mm_cmple_ps( value, transfer.encoded_breakpoint);
    return select4( linear_mask, linear, nonlinear);
}

/// Encodes four values with a compile-time-selected transfer operation.
template <Transfer_function::Kind Operation>
MI_FORCE_INLINE __m128 encode_transfer4( const Transfer_function4& transfer, __m128 value)
{
    if constexpr( Operation == Transfer_function::TK_LINEAR)
        return value;
    if constexpr( Operation == Transfer_function::TK_POWER)
        return power_with_negative_pass_through4( value, transfer.inverse_gamma);

    // As in decode_transfer4(), calculate both branches and select per lane afterwards.
    __m128 linear = _mm_mul_ps( value, transfer.linear_slope);
    __m128 nonlinear = _mm_sub_ps(
        _mm_mul_ps( transfer.scale, fast_pow4( value, transfer.inverse_gamma)),
        transfer.offset);

    // Linear-domain values at and below the breakpoint use the linear toe.
    __m128 linear_mask = _mm_cmple_ps( value, transfer.linear_breakpoint);
    return select4( linear_mask, linear, nonlinear);
}

/// Loads one channel from four pixels into lanes [0, 1, 2, 3].
MI_FORCE_INLINE __m128 load_channel4(
    const mi::Float32* data, mi::Size stride, mi::Size channel)
{
    // A one-channel image is already contiguous and permits a single unaligned vector load.
    if( stride == 1)
        return _mm_loadu_ps( data);

    // Interleaved images require a gather. _mm_set_ps() lists its lanes in reverse order, hence
    // pixel 3 is the first argument and pixel 0 is the last argument.
    return _mm_set_ps(
        data[3 * stride + channel],
        data[2 * stride + channel],
        data[stride + channel],
        data[channel]);
}

/// Stores lanes [0, 1, 2, 3] into one channel of four pixels.
MI_FORCE_INLINE void store_channel4(
    mi::Float32* data, mi::Size stride, mi::Size channel, __m128 value)
{
    // Mirror the contiguous fast path in load_channel4().
    if( stride == 1) {
        _mm_storeu_ps( data, value);
        return;
    }

    // SSE has no general strided scatter. Store to an aligned temporary and distribute its lanes
    // while leaving all other channels, including alpha or padding, untouched.
    alignas(16) mi::Float32 lanes[4];
    _mm_store_ps( lanes, value);
    data[channel] = lanes[0];
    data[stride + channel] = lanes[1];
    data[2 * stride + channel] = lanes[2];
    data[3 * stride + channel] = lanes[3];
}

/// Applies one row of a 3x3 color-space matrix to three four-pixel channel vectors.
MI_FORCE_INLINE __m128 transform_channel4(
    const mi::Float32_3_3& matrix, mi::Size row, __m128 channel0, __m128 channel1, __m128 channel2)
{
    return _mm_add_ps(
        _mm_add_ps(
            _mm_mul_ps(
                _mm_set1_ps( matrix( row, 0)), channel0),
            _mm_mul_ps(
                _mm_set1_ps( matrix( row, 1)), channel1)),
        _mm_mul_ps(
            _mm_set1_ps( matrix( row, 2)), channel2));
}

#endif // defined(HAS_SSE) || defined(SSE_INTRINSICS)

/// Applies the required stages of a prepared color-space conversion to raw pixel data.
///
/// Transfer operations and the primary transformation are template arguments so that transfer-kind
/// switches, linear transfer functions, and identity matrices disappear from the pixel loop.
template <Transfer_function::Kind Decode, bool Transform, Transfer_function::Kind Encode>
void apply_color_space_conversion_stages(
    mi::Float32* data,
    mi::Size count,
    mi::Size channels,
    mi::Size stride,
    const Color_space_conversion& conversion)
{
#if defined(HAS_SSE) || defined(SSE_INTRINSICS)
    mi::Size i = 0;
    Transfer_function4 old_transfer = prepare_transfer4( conversion.old_transfer);
    Transfer_function4 new_transfer = prepare_transfer4( conversion.new_transfer);

    if( channels == 3 && stride == 4) {

        // Four RGBA or padded RGB pixels occupy four complete vectors. Transposing the 4x4 block
        // creates one vector per channel without scalar gathers, and the inverse transpose writes
        // complete pixels without scalar scatters. The fourth channel passes through unchanged.
        for( ; i + 4 <= count; i += 4) {
            mi::Float32* pixels = data + 4 * i;

            // Load four complete pixels as the rows of a 4x4 matrix.
            __m128 channel0 = _mm_loadu_ps( pixels);
            __m128 channel1 = _mm_loadu_ps( pixels + 4);
            __m128 channel2 = _mm_loadu_ps( pixels + 8);
            __m128 channel3 = _mm_loadu_ps( pixels + 12);

            // Transpose the rows so that each register contains one channel of four pixels.
            _MM_TRANSPOSE4_PS( channel0, channel1, channel2, channel3);

            // Decode only RGB; channel3 holds alpha or padding and must remain bit-identical.
            if constexpr( Decode != Transfer_function::TK_LINEAR) {
                channel0 = decode_transfer4<Decode>( old_transfer, channel0);
                channel1 = decode_transfer4<Decode>( old_transfer, channel1);
                channel2 = decode_transfer4<Decode>( old_transfer, channel2);
            }

            // Apply the 3x3 primary conversion to the three channel vectors in parallel.
            if constexpr( Transform) {
                __m128 transformed0 = transform_channel4(
                    conversion.matrix, 0, channel0, channel1, channel2);
                __m128 transformed1 = transform_channel4(
                    conversion.matrix, 1, channel0, channel1, channel2);
                __m128 transformed2 = transform_channel4(
                    conversion.matrix, 2, channel0, channel1, channel2);
                channel0 = transformed0;
                channel1 = transformed1;
                channel2 = transformed2;
            }

            // Encode the converted RGB vectors, again leaving channel3 untouched.
            if constexpr( Encode != Transfer_function::TK_LINEAR) {
                channel0 = encode_transfer4<Encode>( new_transfer, channel0);
                channel1 = encode_transfer4<Encode>( new_transfer, channel1);
                channel2 = encode_transfer4<Encode>( new_transfer, channel2);
            }

            // The transpose macro is its own inverse, restoring one register per pixel.
            _MM_TRANSPOSE4_PS( channel0, channel1, channel2, channel3);

            // Store the four complete pixels without a scalar scatter.
            _mm_storeu_ps( pixels, channel0);
            _mm_storeu_ps( pixels + 4, channel1);
            _mm_storeu_ps( pixels + 8, channel2);
            _mm_storeu_ps( pixels + 12, channel3);
        }

    } else {

        // Other layouts use one register per channel across four pixels and retain the generic
        // gather/scatter path.
        for( ; i + 4 <= count; i += 4) {
            mi::Float32* pixels = data + i * stride;
            __m128 linear[3];

            for( mi::Size channel = 0; channel < channels; ++channel) {
                __m128 value = load_channel4( pixels, stride, channel);
                if constexpr( Decode != Transfer_function::TK_LINEAR)
                    value = decode_transfer4<Decode>( old_transfer, value);
                linear[channel] = value;
            }

            if constexpr( Transform) {
                __m128 transformed[3];
                for( mi::Size row = 0; row < 3; ++row)
                    transformed[row] = transform_channel4(
                        conversion.matrix, row, linear[0], linear[1], linear[2]);
                linear[0] = transformed[0];
                linear[1] = transformed[1];
                linear[2] = transformed[2];
            }

            for( mi::Size channel = 0; channel < channels; ++channel) {
                __m128 value = linear[channel];
                if constexpr( Encode != Transfer_function::TK_LINEAR)
                    value = encode_transfer4<Encode>( new_transfer, value);
                store_channel4( pixels, stride, channel, value);
            }
        }
    }
#else
    mi::Size i = 0;
#endif

    // Handle zero to three trailing pixels, or the entire buffer on targets without SIMD support.
    for( ; i < count; ++i) {
        mi::Float32* pixel = data + i * stride;
        mi::Float32_3 linear( 0.0f);
        for( mi::Size channel = 0; channel < channels; ++channel) {
            mi::Float32 value = pixel[channel];
            if constexpr( Decode != Transfer_function::TK_LINEAR)
                value = decode_transfer<Decode>( conversion.old_transfer, value);
            linear[channel] = value;
        }

        if constexpr( Transform)
            linear = conversion.matrix * linear;

        for( mi::Size channel = 0; channel < channels; ++channel) {
            mi::Float32 value = linear[channel];
            if constexpr( Encode != Transfer_function::TK_LINEAR)
                value = encode_transfer<Encode>( conversion.new_transfer, value);
            pixel[channel] = value;
        }
    }
}

/// Dispatches the destination transfer operation outside the pixel loop.
template <Transfer_function::Kind Decode, bool Transform>
void dispatch_encode_transfer(
    mi::Float32* data,
    mi::Size count,
    mi::Size channels,
    mi::Size stride,
    const Color_space_conversion& conversion,
    Transfer_function::Kind encode)
{
    switch( encode) {
        case Transfer_function::TK_LINEAR:
            apply_color_space_conversion_stages<
                Decode, Transform, Transfer_function::TK_LINEAR>(
                data, count, channels, stride, conversion);
            return;
        case Transfer_function::TK_POWER:
            apply_color_space_conversion_stages<
                Decode, Transform, Transfer_function::TK_POWER>(
                data, count, channels, stride, conversion);
            return;
        case Transfer_function::TK_PIECEWISE:
            apply_color_space_conversion_stages<
                Decode, Transform, Transfer_function::TK_PIECEWISE>(
                data, count, channels, stride, conversion);
            return;
    }
}

/// Dispatches the optional primary transformation outside the pixel loop.
template <Transfer_function::Kind Decode>
void dispatch_primary_transform(
    mi::Float32* data,
    mi::Size count,
    mi::Size channels,
    mi::Size stride,
    const Color_space_conversion& conversion,
    bool transform,
    Transfer_function::Kind encode)
{
    if( transform)
        dispatch_encode_transfer<Decode, true>(
            data, count, channels, stride, conversion, encode);
    else
        dispatch_encode_transfer<Decode, false>(
            data, count, channels, stride, conversion, encode);
}


} // anonymous namespace

/// Dispatches all conversion operations once per buffer.
void apply_color_space_conversion(
    mi::Float32* data,
    mi::Size count,
    mi::Size channels,
    mi::Size stride,
    const Color_space_conversion& conversion)
{
    Transfer_function::Kind decode = conversion.old_transfer.kind;
    Transfer_function::Kind encode = conversion.new_transfer.kind;
    bool transform = channels == 3 && conversion.transform_primaries;

    switch( decode) {
        case Transfer_function::TK_LINEAR:
            dispatch_primary_transform<Transfer_function::TK_LINEAR>(
                data, count, channels, stride, conversion, transform, encode);
            return;
        case Transfer_function::TK_POWER:
            dispatch_primary_transform<Transfer_function::TK_POWER>(
                data, count, channels, stride, conversion, transform, encode);
            return;
        case Transfer_function::TK_PIECEWISE:
            dispatch_primary_transform<Transfer_function::TK_PIECEWISE>(
                data, count, channels, stride, conversion, transform, encode);
            return;
    }
}

} // namespace IMAGE

} // namespace MI
