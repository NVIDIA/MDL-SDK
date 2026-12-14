/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef IO_IMAGE_IMAGE_IMAGE_COLOR_SPACE_IMPL_H
#define IO_IMAGE_IMAGE_IMAGE_COLOR_SPACE_IMPL_H

#include <mi/base/handle.h>
#include <mi/base/interface_implement.h>
#include <mi/math/color.h>
#include <mi/neuraylib/icolor_space.h>
#include <mi/neuraylib/matrix_typedefs.h>

#include <string>

#if defined(HAS_SSE) || defined(SSE_INTRINSICS)
#ifdef MI_ARCH_X86_64
#include <xmmintrin.h>
#elif defined(MI_ARCH_ARM_64)
#define SIMDE_ENABLE_NATIVE_ALIASES
#include <base/lib/simde/x86/sse2.h>
#endif
#endif

namespace MI {

namespace IMAGE {

/// Chromaticity coordinates for the RGB primaries of a color space.
struct Primaries
{
    mi::Float32_2_struct red;
    mi::Float32_2_struct green;
    mi::Float32_2_struct blue;
};

/// Immutable color-space properties used by the image color-space factories.
struct Color_space_definition
{
    Primaries primaries;
    mi::Float32_2_struct white_point;
    mi::Float32 gamma;
    mi::Float32 linear_bias; ///< Additive bias of the non-linear transfer-curve section.
    mi::Float32_2_struct adaptation_white_point;
    const char* origin_identifier;
};

/// Returns the definition for a known origin identifier, or \c nullptr if it is unknown.
const Color_space_definition* get_color_space_definition( const char* origin_identifier);

/// Returns the color-space definition corresponding to a gamma-only representation.
Color_space_definition get_color_space_definition( mi::Float32 gamma);

/// Projects the transfer-function properties onto a gamma-only representation.
mi::Float32 project_to_gamma( mi::Float32 gamma, mi::Float32 linear_bias);

/// Default implementation of mi::neuraylib::IColor_space.
class Color_space_impl final
  : public mi::base::Interface_implement<mi::neuraylib::IColor_space>
{
public:
    Color_space_impl(
        const mi::Float32_2_struct& red_primary,
        const mi::Float32_2_struct& green_primary,
        const mi::Float32_2_struct& blue_primary,
        const mi::Float32_2_struct& white_point,
        mi::Float32 gamma,
        mi::Float32 linear_bias,
        const mi::Float32_2_struct& adaptation_white_point,
        const char* origin_identifier)
      : m_red_primary( red_primary),
        m_green_primary( green_primary),
        m_blue_primary( blue_primary),
        m_white_point( white_point),
        m_gamma( gamma),
        m_linear_bias( linear_bias),
        m_adaptation_white_point( adaptation_white_point),
        m_origin_identifier( origin_identifier ? origin_identifier : "")
    {
    }

    mi::Float32_2_struct get_red_primary() const final { return m_red_primary; }
    void set_red_primary( const mi::Float32_2_struct& value) final { m_red_primary = value; }

    mi::Float32_2_struct get_green_primary() const final { return m_green_primary; }
    void set_green_primary( const mi::Float32_2_struct& value) final { m_green_primary = value; }

    mi::Float32_2_struct get_blue_primary() const final { return m_blue_primary; }
    void set_blue_primary( const mi::Float32_2_struct& value) final { m_blue_primary = value; }

    mi::Float32_2_struct get_white_point() const final { return m_white_point; }
    void set_white_point( const mi::Float32_2_struct& value) final { m_white_point = value; }

    mi::Float32 get_gamma() const final { return m_gamma; }
    void set_gamma( mi::Float32 value) final { m_gamma = value; }

    mi::Float32 get_linear_bias() const final { return m_linear_bias; }
    void set_linear_bias( mi::Float32 value) final { m_linear_bias = value; }

    mi::Float32_2_struct get_adaptation_white_point() const final
    { return m_adaptation_white_point; }
    void set_adaptation_white_point( const mi::Float32_2_struct& value) final
    { m_adaptation_white_point = value; }

    const char* get_origin_identifier() const final
    { return m_origin_identifier.empty() ? nullptr : m_origin_identifier.c_str(); }

    void set_origin_identifier( const char* value) final
    { m_origin_identifier = value ? value : ""; }

private:
    mi::Float32_2_struct m_red_primary;
    mi::Float32_2_struct m_green_primary;
    mi::Float32_2_struct m_blue_primary;
    mi::Float32_2_struct m_white_point;
    mi::Float32 m_gamma;
    mi::Float32 m_linear_bias;
    mi::Float32_2_struct m_adaptation_white_point;
    std::string m_origin_identifier;
};

/// Returns a compact description of a color space suitable for log messages.
std::string log_color_space( const mi::neuraylib::IColor_space* color_space);

/// Parameters of a prepared transfer function.
struct Transfer_function
{
    enum Kind {
        TK_LINEAR,    ///< Uses the identity transfer function
        TK_POWER,     ///< Uses an unbiased power function that passes negatives through
        TK_PIECEWISE  ///< Uses linear and non-linear sections
    } kind = TK_LINEAR;

    mi::Float32 gamma = 1.0f;
    mi::Float32 inverse_gamma = 1.0f;
    mi::Float32 scale = 1.0f;
    mi::Float32 offset = 0.0f;
    mi::Float32 encoded_breakpoint = 0.0f;
    mi::Float32 linear_breakpoint = 0.0f;
    mi::Float32 linear_slope = 1.0f;
};

/// Prepared data for repeatedly converting pixels between two color spaces.
struct Color_space_conversion
{
    Transfer_function old_transfer;
    Transfer_function new_transfer;
    mi::Float32_3_3 matrix{0.0f};
    bool transform_primaries = false;
};

/// Indicates whether \p color_space is a special color space without a numerical transformation.
bool is_unsupported_color_space( const mi::neuraylib::IColor_space* color_space);

/// Prepares a numerical conversion between two different color spaces.
bool prepare_color_space_conversion(
    const mi::neuraylib::IColor_space* old_color_space,
    const mi::neuraylib::IColor_space* new_color_space,
    bool adapt_white_point,
    Color_space_conversion& result);

/// Applies a prepared color-space conversion to a strided floating-point pixel buffer.
void apply_color_space_conversion(
    mi::Float32* data,
    mi::Size count,
    mi::Size channels,
    mi::Size stride,
    const Color_space_conversion& conversion);

/// Approximates base^exponent for four positive floating-point bases.
///
/// Used by apply_color_space_conversion() above and apply_gamma()/create_miplevel(). The ability
/// to inline the call for apply_gamma()/create_miplevel() is important.
#if defined(HAS_SSE) || defined(SSE_INTRINSICS)
MI_FORCE_INLINE __m128 fast_pow4( __m128 base, __m128 exponent);
#endif

#if defined(HAS_SSE) || defined(SSE_INTRINSICS)

/// Approximates base^exponent for four positive floating-point bases.
///
/// The approximation treats the IEEE-754 representation of each base as an affine estimate of
/// log2(base), applies a quadratic correction to its fractional part, multiplies by the exponent,
/// and performs the inverse construction to approximate exp2(). This is substantially cheaper
/// than four scalar pow() calls, but intentionally less accurate. Callers that need to process
/// negative values must handle them separately.
MI_FORCE_INLINE __m128 fast_pow4( __m128 base, __m128 exponent)
{
    // Reinterpret the IEEE-754 bits as integers. Scaling by 2^-23 turns the exponent/mantissa bit
    // pattern into an affine log2 estimate; subtracting the exponent bias maps 1.0f to zero.
    __m128 x = _mm_sub_ps(
        _mm_mul_ps(
            _mm_cvtepi32_ps( _mm_castps_si128( base)),
            _mm_set1_ps( 0.00000011920928955078125f)),
        _mm_set1_ps( 127.0f));

    // Extract floor(x). Conversion truncates towards zero, therefore subtract one for negative x.
    __m128i xi = _mm_cvttps_epi32( x);
    __m128 y = _mm_sub_ps(
        x,
        _mm_cvtepi32_ps(
            _mm_sub_epi32( xi, _mm_srli_epi32( _mm_castps_si128( x), 31))));

    // Correct the affine estimate over the fractional interval with y * (1 - y).
    __m128 logarithm = _mm_add_ps(
        x,
        _mm_mul_ps(
            _mm_sub_ps( y, _mm_mul_ps( y, y)),
            _mm_set1_ps( 0.346607f)));

    // base^exponent = exp2(exponent * log2(base)).
    __m128 powered_logarithm = _mm_mul_ps( exponent, logarithm);

    // Extract the fractional part of exponent * log2(base), again correcting truncation for
    // negative values so that the following exp2 approximation sees a value in [0, 1).
    __m128i powered_logarithm_i = _mm_cvttps_epi32( powered_logarithm);
    __m128 fraction = _mm_sub_ps(
        powered_logarithm,
        _mm_cvtepi32_ps(
            _mm_sub_epi32(
                powered_logarithm_i,
                _mm_srli_epi32( _mm_castps_si128( powered_logarithm), 31))));

    // Construct approximate IEEE-754 result bits. 2^23 converts a base-2 exponent to the float
    // exponent/mantissa bit scale, 127 * 2^23 supplies the exponent bias, and the quadratic term
    // corrects the fractional part. Clamping prevents negative bit patterns on underflow.
    __m128 bits = _mm_max_ps(
        _mm_sub_ps(
            _mm_add_ps(
                _mm_mul_ps( powered_logarithm, _mm_set1_ps( 8388608.0f)),
                _mm_set1_ps( 127.0f * 8388608.0f)),
            _mm_mul_ps(
                _mm_sub_ps( fraction, _mm_mul_ps( fraction, fraction)),
                _mm_set1_ps( 0.33971f * 8388608.0f))),
        _mm_setzero_ps());

    // Convert the constructed bit patterns back to floats. Explicitly mask zero bases because the
    // logarithm approximation above is based on their all-zero bit pattern, not on log2(0).
    return _mm_and_ps(
        _mm_castsi128_ps( _mm_cvttps_epi32( bits)),
        _mm_cmpneq_ps( base, _mm_setzero_ps()));
}

#endif // defined(HAS_SSE) || defined(SSE_INTRINSICS)

} // namespace IMAGE

} // namespace MI

#endif // IO_IMAGE_IMAGE_IMAGE_COLOR_SPACE_IMPL_H
