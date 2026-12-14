/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef EXAMPLE_SHARED_COLOR_SPACE_H
#define EXAMPLE_SHARED_COLOR_SPACE_H

#include <mi/mdl/mdl_values.h>

#include <cstddef>
#include <string>

namespace mi { namespace mdl { class IModule; } }

/// Look up a standard color space by its constant name in the given
/// ::color_space module and import its value into `value_factory`.
///
/// The `color_space_name` must be one of the color space constants exported by
/// the MDL ::color_space standard module:
///   cs_lin_ap1, cs_lin_ap0, cs_lin_rec709, cs_lin_p3d65, cs_lin_rec2020,
///   cs_lin_adobergb, cs_lin_ciexyzd65, cs_srgb_rec709, cs_g24_rec709,
///   cs_g22_rec709, cs_g18_rec709, cs_srgb_ap1, cs_g22_ap1, cs_srgb_p3d65,
///   cs_g22_adobergb, cs_data, cs_metadata, cs_legacy.
///
/// \param color_space_module  the loaded ::color_space module (see IMDL::load_module)
/// \param value_factory      the value factory the returned value is imported into
/// \param color_space_name   the name of the color space constant to look up
///
/// \return the color space struct value owned by `value_factory`, or nullptr if
///         `color_space_name` is not a color space constant in the module.
mi::mdl::IValue_struct const* create_stdlib_color_space(
    mi::mdl::IModule const*  color_space_module,
    mi::mdl::IValue_factory& value_factory,
    char const*             color_space_name);

/// Color space data copied from an MDL ::color_space::color_space value.
struct Example_color_space
{
    enum class Mode {
        explicit_space,
        data,
        metadata,
        legacy
    };

    float red_primary[2];
    float green_primary[2];
    float blue_primary[2];
    float white_point[2];
    float gamma;
    float linear_bias; ///< Additive bias of the non-linear transfer-curve section.
    float adaptation_white_point[2];
    Mode mode;
};

/// Copy an MDL color space value into storage owned by the example.
/// The value must be a non-null ::color_space::color_space value.
Example_color_space get_example_color_space(mi::mdl::IValue_struct const* value);

/// Return the legacy example color space: gamma 2.2 with Rec.709 primaries.
Example_color_space get_legacy_example_color_space();

/// Return a stable, exact cache-key representation of a color space.
std::string get_example_color_space_key(Example_color_space const& color_space);

/// Convert one RGB value from the given color space to linear Rec.709.
/// Returns false if the color space is malformed. The input is unchanged on failure.
bool convert_to_linear_rec709(
    Example_color_space const& color_space,
    float                      rgb[3]);

/// Convert an interleaved RGB/RGBA image to linear Rec.709 in place.
bool convert_pixels_to_linear_rec709(
    Example_color_space const& color_space,
    float*                     pixels,
    size_t                     pixel_count,
    size_t                     component_count);

#endif // EXAMPLE_SHARED_COLOR_SPACE_H
