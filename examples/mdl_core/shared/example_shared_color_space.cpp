/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "example_shared_color_space.h"

#include <mi/mdl/mdl_definitions.h>
#include <mi/mdl/mdl_modules.h>
#include <mi/mdl/mdl_symbols.h>

#include <cassert>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <locale>
#include <sstream>

namespace {

struct Matrix3
{
    double m[3][3];
};

bool is_finite(Matrix3 const& matrix)
{
    for (size_t row = 0; row < 3; ++row)
        for (size_t column = 0; column < 3; ++column)
            if (!std::isfinite(matrix.m[row][column]))
                return false;
    return true;
}

void multiply(Matrix3 const& matrix, double const input[3], double output[3])
{
    for (size_t row = 0; row < 3; ++row) {
        output[row] = matrix.m[row][0] * input[0]
            + matrix.m[row][1] * input[1]
            + matrix.m[row][2] * input[2];
    }
}

Matrix3 multiply(Matrix3 const& left, Matrix3 const& right)
{
    Matrix3 result = {};
    for (size_t row = 0; row < 3; ++row)
        for (size_t column = 0; column < 3; ++column)
            for (size_t i = 0; i < 3; ++i)
                result.m[row][column] += left.m[row][i] * right.m[i][column];
    return result;
}

bool invert(Matrix3 const& matrix, Matrix3& result)
{
    if (!is_finite(matrix))
        return false;

    double const determinant =
          matrix.m[0][0] * (matrix.m[1][1] * matrix.m[2][2] - matrix.m[1][2] * matrix.m[2][1])
        - matrix.m[0][1] * (matrix.m[1][0] * matrix.m[2][2] - matrix.m[1][2] * matrix.m[2][0])
        + matrix.m[0][2] * (matrix.m[1][0] * matrix.m[2][1] - matrix.m[1][1] * matrix.m[2][0]);
    if (!std::isfinite(determinant) || std::abs(determinant) < 1.0e-12)
        return false;

    double const inverse_determinant = 1.0 / determinant;
    result.m[0][0] =  (matrix.m[1][1] * matrix.m[2][2] - matrix.m[1][2] * matrix.m[2][1]) * inverse_determinant;
    result.m[0][1] = -(matrix.m[0][1] * matrix.m[2][2] - matrix.m[0][2] * matrix.m[2][1]) * inverse_determinant;
    result.m[0][2] =  (matrix.m[0][1] * matrix.m[1][2] - matrix.m[0][2] * matrix.m[1][1]) * inverse_determinant;
    result.m[1][0] = -(matrix.m[1][0] * matrix.m[2][2] - matrix.m[1][2] * matrix.m[2][0]) * inverse_determinant;
    result.m[1][1] =  (matrix.m[0][0] * matrix.m[2][2] - matrix.m[0][2] * matrix.m[2][0]) * inverse_determinant;
    result.m[1][2] = -(matrix.m[0][0] * matrix.m[1][2] - matrix.m[0][2] * matrix.m[1][0]) * inverse_determinant;
    result.m[2][0] =  (matrix.m[1][0] * matrix.m[2][1] - matrix.m[1][1] * matrix.m[2][0]) * inverse_determinant;
    result.m[2][1] = -(matrix.m[0][0] * matrix.m[2][1] - matrix.m[0][1] * matrix.m[2][0]) * inverse_determinant;
    result.m[2][2] =  (matrix.m[0][0] * matrix.m[1][1] - matrix.m[0][1] * matrix.m[1][0]) * inverse_determinant;
    return is_finite(result);
}

bool get_float2(mi::mdl::IValue const* value, float result[2])
{
    mi::mdl::IValue_vector const* vector = mi::mdl::as<mi::mdl::IValue_vector>(value);
    if (vector == nullptr || vector->get_component_count() != 2)
        return false;
    for (size_t i = 0; i < 2; ++i) {
        mi::mdl::IValue_float const* component =
            mi::mdl::as<mi::mdl::IValue_float>(vector->get_value(i));
        if (component == nullptr)
            return false;
        result[i] = component->get_value();
    }
    return true;
}

bool get_float(mi::mdl::IValue const* value, float& result)
{
    mi::mdl::IValue_float const* scalar = mi::mdl::as<mi::mdl::IValue_float>(value);
    if (scalar == nullptr)
        return false;
    result = scalar->get_value();
    return true;
}

bool xy_to_xyz(float const xy[2], double xyz[3])
{
    if (!std::isfinite(xy[0]) || !std::isfinite(xy[1]) || std::abs(xy[1]) < 1.0e-12f)
        return false;
    xyz[0] = xy[0] / xy[1];
    xyz[1] = 1.0;
    xyz[2] = (1.0 - xy[0] - xy[1]) / xy[1];
    return std::isfinite(xyz[0]) && std::isfinite(xyz[2]);
}

bool has_valid_transfer(Example_color_space const& color_space)
{
    if (!std::isfinite(color_space.gamma) || !std::isfinite(color_space.linear_bias)
        || color_space.gamma <= 0.0f || color_space.linear_bias < 0.0f)
        return false;

    // A positive bias selects the continuous toe curve, which is only defined
    // for gamma values greater than one.
    return color_space.linear_bias == 0.0f || color_space.gamma > 1.0f;
}

bool source_rgb_to_xyz(Example_color_space const& color_space, Matrix3& result)
{
    double white[3];
    if (!xy_to_xyz(color_space.white_point, white))
        return false;

    double const rx = color_space.red_primary[0], ry = color_space.red_primary[1];
    double const gx = color_space.green_primary[0], gy = color_space.green_primary[1];
    double const bx = color_space.blue_primary[0], by = color_space.blue_primary[1];
    Matrix3 primaries = {{{rx, gx, bx},
                          {ry, gy, by},
                          {1.0 - rx - ry, 1.0 - gx - gy, 1.0 - bx - by}}};
    if (!is_finite(primaries))
        return false;
    Matrix3 inverse_primaries;
    if (!invert(primaries, inverse_primaries))
        return false;

    double scale[3];
    multiply(inverse_primaries, white, scale);
    for (size_t row = 0; row < 3; ++row)
        for (size_t column = 0; column < 3; ++column)
            result.m[row][column] = primaries.m[row][column] * scale[column];
    return is_finite(result);
}

bool get_conversion_matrix(Example_color_space const& color_space, Matrix3& result)
{
    Matrix3 source_to_xyz;
    if (!source_rgb_to_xyz(color_space, source_to_xyz))
        return false;

    double source_white[3];
    if (!xy_to_xyz(color_space.adaptation_white_point, source_white))
        return false;
    double const destination_white[3] = {
        0.3127 / 0.3290,
        1.0,
        (1.0 - 0.3127 - 0.3290) / 0.3290
    };

    Matrix3 const bradford = {{{ 0.8951,  0.2664, -0.1614},
                               {-0.7502,  1.7135,  0.0367},
                               { 0.0389, -0.0685,  1.0296}}};
    Matrix3 inverse_bradford;
    if (!invert(bradford, inverse_bradford))
        return false;

    double source_cone[3], destination_cone[3];
    multiply(bradford, source_white, source_cone);
    multiply(bradford, destination_white, destination_cone);
    for (size_t i = 0; i < 3; ++i) {
        if (!std::isfinite(source_cone[i]) || !std::isfinite(destination_cone[i])
            || std::abs(source_cone[i]) < 1.0e-12)
            return false;
    }
    Matrix3 scale = {{{destination_cone[0] / source_cone[0], 0.0, 0.0},
                      {0.0, destination_cone[1] / source_cone[1], 0.0},
                      {0.0, 0.0, destination_cone[2] / source_cone[2]}}};
    Matrix3 const adaptation = multiply(multiply(inverse_bradford, scale), bradford);

    Matrix3 const xyz_to_rec709 = {{{ 3.2409699419, -1.5373831776, -0.4986107603},
                                    {-0.9692436363,  1.8759675015,  0.0415550574},
                                    { 0.0556300797, -0.2039769589,  1.0569715142}}};
    result = multiply(multiply(xyz_to_rec709, adaptation), source_to_xyz);
    return is_finite(result);
}

double power_with_negative_pass_through(double value, double exponent)
{
    return value <= 0.0 ? value : std::pow(value, exponent);
}

bool decode_transfer(Example_color_space const& color_space, double value, double& result)
{
    if (color_space.mode == Example_color_space::Mode::data) {
        result = value;
        return true;
    }
    if (color_space.mode == Example_color_space::Mode::legacy
        || color_space.mode == Example_color_space::Mode::metadata)
    {
        result = power_with_negative_pass_through(value, 2.2);
        return true;
    }
    if (color_space.gamma <= 0.0f || color_space.linear_bias < 0.0f)
        return false;
    if (color_space.gamma == 1.0f) {
        result = value;
        return true;
    }
    if (color_space.linear_bias == 0.0f) {
        result = power_with_negative_pass_through(value, color_space.gamma);
        return true;
    }

    // The canonical sRGB pair uses the standardized, slightly discontinuous curve.
    if (color_space.gamma == 2.4f && color_space.linear_bias == 0.055f) {
        result = value <= 0.04045
            ? value / 12.92
            : std::pow((value + 0.055) / 1.055, 2.4);
        return true;
    }

    // For other positive biases, use NanoColor's continuous and differentiable toe.
    double const gamma = color_space.gamma;
    if (gamma <= 1.0)
        return false;
    double const bias = color_space.linear_bias;
    double const gamma_minus_one = gamma - 1.0;
    double const encoded_breakpoint = bias / gamma_minus_one;
    double const base = gamma * bias / (gamma_minus_one * (1.0 + bias));
    double const linear_slope = bias /
        (gamma_minus_one * std::pow(base, gamma));
    result = value <= encoded_breakpoint
        ? value / linear_slope
        : std::pow((value + bias) / (1.0 + bias), gamma);
    return std::isfinite(result) && std::isfinite(linear_slope) && linear_slope > 0.0;
}

} // namespace

mi::mdl::IValue_struct const* create_stdlib_color_space(
    mi::mdl::IModule const*  color_space_module,
    mi::mdl::IValue_factory& value_factory,
    char const*             color_space_name)
{
    if (color_space_module == nullptr || color_space_name == nullptr)
        return nullptr;

    for (size_t i = 0, n = color_space_module->get_exported_definition_count(); i < n; ++i) {
        mi::mdl::IDefinition const* def = color_space_module->get_exported_definition(i);
        if (def->get_kind() != mi::mdl::IDefinition::DK_CONSTANT)
            continue;

        mi::mdl::ISymbol const* symbol = def->get_symbol();
        if (symbol == nullptr || strcmp(symbol->get_name(), color_space_name) != 0)
            continue;

        mi::mdl::IValue_struct const* value =
            mi::mdl::as<mi::mdl::IValue_struct>(def->get_constant_value());
        if (value == nullptr
            || value->get_type()->get_predefined_id() != mi::mdl::IType_struct::SID_COLOR_SPACE)
            return nullptr;

        // Import the value into the caller's factory so it can be used there.
        return mi::mdl::as<mi::mdl::IValue_struct>(value_factory.import(value));
    }
    return nullptr;
}

Example_color_space get_legacy_example_color_space()
{
    Example_color_space result = {
        {0.640f, 0.330f},
        {0.300f, 0.600f},
        {0.150f, 0.060f},
        {0.3127f, 0.3290f},
        2.2f,
        0.0f,
        {0.3127f, 0.3290f},
        Example_color_space::Mode::legacy
    };
    return result;
}

Example_color_space get_example_color_space(mi::mdl::IValue_struct const* value)
{
    assert(value != nullptr);

    Example_color_space result = {};
    bool const valid =
        value->get_type()->get_predefined_id() == mi::mdl::IType_struct::SID_COLOR_SPACE
        && get_float2(value->get_value("red_primary"), result.red_primary)
        && get_float2(value->get_value("green_primary"), result.green_primary)
        && get_float2(value->get_value("blue_primary"), result.blue_primary)
        && get_float2(value->get_value("white_point"), result.white_point)
        && get_float(value->get_value("gamma"), result.gamma)
        && get_float(value->get_value("linear_bias"), result.linear_bias)
        && get_float2(value->get_value("adaptation_white_point"), result.adaptation_white_point);
    assert(valid);
    (void)valid;

    result.mode = result.gamma == 0.0f
        ? Example_color_space::Mode::data
        : result.gamma == -1.0f
            ? Example_color_space::Mode::metadata
            : result.gamma == -2.0f
                ? Example_color_space::Mode::legacy
                : Example_color_space::Mode::explicit_space;
    return result;
}

std::string get_example_color_space_key(Example_color_space const& color_space)
{
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << static_cast<int>(color_space.mode) << ':' << std::hexfloat
        << color_space.red_primary[0] << ':' << color_space.red_primary[1] << ':'
        << color_space.green_primary[0] << ':' << color_space.green_primary[1] << ':'
        << color_space.blue_primary[0] << ':' << color_space.blue_primary[1] << ':'
        << color_space.white_point[0] << ':' << color_space.white_point[1] << ':'
        << color_space.gamma << ':' << color_space.linear_bias << ':'
        << color_space.adaptation_white_point[0] << ':' << color_space.adaptation_white_point[1];
    return stream.str();
}

bool convert_to_linear_rec709(
    Example_color_space const& color_space,
    float                      rgb[3])
{
    return convert_pixels_to_linear_rec709(color_space, rgb, 1, 3);
}

bool convert_pixels_to_linear_rec709(
    Example_color_space const& color_space,
    float*                     pixels,
    size_t                     pixel_count,
    size_t                     component_count)
{
    if (pixels == nullptr || component_count < 3)
        return false;
    if (color_space.mode == Example_color_space::Mode::data)
        return true;

    Example_color_space effective = color_space;
    if (effective.mode == Example_color_space::Mode::legacy
        || effective.mode == Example_color_space::Mode::metadata)
        effective = get_legacy_example_color_space();

    if (!has_valid_transfer(effective))
        return false;

    Matrix3 matrix;
    if (!get_conversion_matrix(effective, matrix))
        return false;
    double validation_result;
    if (!decode_transfer(effective, 0.0, validation_result))
        return false;

    for (size_t pixel_index = 0; pixel_index < pixel_count; ++pixel_index) {
        float* pixel = pixels + pixel_index * component_count;
        double linear[3];
        for (size_t i = 0; i < 3; ++i) {
            if (!decode_transfer(effective, pixel[i], linear[i]))
                return false;
        }

        double converted[3];
        multiply(matrix, linear, converted);
        for (size_t i = 0; i < 3; ++i)
            pixel[i] = static_cast<float>(converted[i]);
    }
    return true;
}
