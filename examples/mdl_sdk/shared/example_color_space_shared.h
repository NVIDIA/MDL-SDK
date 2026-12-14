/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// examples/mdl_sdk/shared/example_color_space_shared.h
//
// Color-space handling shared by all examples that upload or bake texture data.
//
// MDL 1.12 describes the color space of a texture with the ::color_space::color_space
// struct (primaries + white point + gamma + linear bias) instead of the MDL 1.11
// ::tex::gamma_mode argument. For simplicity the examples convert the pixel data into
// the operating color space once, when the texture is uploaded, rather than converting
// on the fly in the texture lookup. This header is the single place where they do that.
//
// It also holds the helpers used by the baking examples to tag and export baked canvases.

#ifndef EXAMPLE_COLOR_SPACE_SHARED_H
#define EXAMPLE_COLOR_SPACE_SHARED_H

#include <cstring>
#include <iostream>

#include "example_shared.h"

namespace mi { namespace examples { namespace color_space {

/// The operating color space the examples convert their texture data into:
/// \c cs_lin_rec709.
///
/// the MDL SDK operates in \c cs_lin_rec709, which is also the default
/// color space of the MDL color constructors, so the examples use it as well.
inline mi::neuraylib::IColor_space* create_operating_color_space(
    mi::neuraylib::IImage_api* image_api)
{
    return image_api->create_color_space("::color_space::cs_lin_rec709");
}

/// Returns true if pixel data of type \p current can be used as-is where \p wanted is
/// expected, i.e. no conversion is needed.
///
/// \c "Color" and \c "Float32<4>" are four consecutive Float32 per pixel and are
/// therefore interchangeable for renderers that just upload the raw data as float4.
inline bool is_pixel_type_compatible(const char* current, const char* wanted)
{
    if (strcmp(current, wanted) == 0)
        return true;

    const bool current_is_float4
        = strcmp(current, "Color") == 0 || strcmp(current, "Float32<4>") == 0;
    const bool wanted_is_float4
        = strcmp(wanted, "Color") == 0 || strcmp(wanted, "Float32<4>") == 0;
    return current_is_float4 && wanted_is_float4;
}

/// Returns true if \p color_space is \c cs_data, i.e. the texture holds numbers rather
/// than colors (masks, roughness, normal maps, ...).
///
/// Such data must never be color converted, and it must not be re-tagged either. Note
/// that ITexture::get_effective_color_space() already resolves \c cs_metadata and
/// \c cs_legacy, so \c cs_data is the only sentinel that can still show up here.
inline bool is_data_color_space(
    mi::neuraylib::IImage_api* image_api,
    const mi::neuraylib::IColor_space* color_space)
{
    if (!color_space)
        return false;

    mi::base::Handle<const mi::neuraylib::IColor_space> data_color_space(
        image_api->create_color_space("::color_space::cs_data"));
    return image_api->compare_color_spaces(color_space, data_color_space.get()) == 0;
}

/// Tags \p canvas as \c cs_data, i.e. as holding numbers rather than colors (masks,
/// roughness, normal maps, ...). The pixel data itself is not changed.
///
/// The baker always writes linear values without touching the color space of the
/// canvas, and a new floating-point canvas is tagged \c cs_lin_rec709. Baked non-color
/// data should therefore be re-tagged before export, so that the exported file is marked
/// as data and the export option \c "force_default_color_space" leaves it untouched.
inline void tag_as_data(
    mi::neuraylib::IImage_api* image_api,
    mi::neuraylib::ICanvas* canvas)
{
    mi::base::Handle<const mi::neuraylib::IColor_space> data_color_space(
        image_api->create_color_space("::color_space::cs_data"));
    canvas->set_color_space(data_color_space.get());
}

/// Creates export options for IMdl_impexp_api::export_canvas() with
/// \c "force_default_color_space" enabled.
///
/// With this option, the exporter converts the pixel data into the default color space
/// of the pixel type chosen for export: \c cs_srgb_rec709 for LDR file formats such as
/// PNG or JPG, and \c cs_lin_rec709 for HDR file formats such as EXR. Canvases tagged
/// \c cs_data (see #tag_as_data()) are exported unchanged. Alpha channels are never
/// converted.
inline mi::IMap* create_default_color_space_export_options(mi::neuraylib::IFactory* factory)
{
    mi::base::Handle<mi::IBoolean> force_default_color_space(
        factory->create<mi::IBoolean>());
    force_default_color_space->set_value(true);

    mi::IMap* export_options = factory->create<mi::IMap>("Map<Interface>");
    export_options->insert("force_default_color_space", force_default_color_space.get());
    return export_options;
}

/// Converts \p canvas into the operating color space, and into \p target_pixel_type.
///
/// \param image_api            The image API.
/// \param source_color_space   The color space the pixel data in \p canvas is encoded
///                             in. May be \c nullptr, in which case the color space
///                             tagged on the canvas itself is used.
/// \param target_pixel_type    The pixel type the caller needs, e.g. \c "Color" for the
///                             GPU examples, which only implement float4 lookups.
/// \param[inout] canvas        Replaced by a converted canvas if anything had to
///                             change; left untouched otherwise.
/// \param texture_name         Optional name used in error messages.
/// \return
///                             -  0: Success (this includes the \c cs_data case, where
///                                   the pixel data is deliberately left alone).
///                             - <0: The error code reported by
///                                   IImage_api::convert_color_space(), or -1 if a
///                                   required pixel type conversion failed.
inline mi::Sint32 convert_to_operating_color_space(
    mi::neuraylib::IImage_api* image_api,
    const mi::neuraylib::IColor_space* source_color_space,
    const char* target_pixel_type,
    mi::base::Handle<const mi::neuraylib::ICanvas>& canvas,
    const char* texture_name = nullptr)
{
    if (!image_api || !canvas || !target_pixel_type)
        return -1;

    // Fall back to the color space tagged on the canvas itself.
    if (source_color_space)
        source_color_space->retain();
    mi::base::Handle<const mi::neuraylib::IColor_space> source(
        source_color_space ? source_color_space : canvas->get_color_space());

    const bool needs_pixel_type_conversion
        = !is_pixel_type_compatible(canvas->get_type(), target_pixel_type);

    // Data textures hold numbers, not colors. Convert the pixel type if the caller
    // needs it, but never touch the values and never re-tag the canvas.
    if (is_data_color_space(image_api, source.get())) {
        if (needs_pixel_type_conversion) {
            mi::base::Handle<mi::neuraylib::ICanvas> converted(
                image_api->convert_pixel_type(canvas.get(), target_pixel_type));
            if (!converted)
                return -1;
            canvas = converted;
        }
        return 0;
    }

    mi::base::Handle<const mi::neuraylib::IColor_space> operating(
        create_operating_color_space(image_api));

    // Nothing to do at all: keep the canvas rather than copying it below.
    if (!needs_pixel_type_conversion
        && image_api->compare_color_spaces(source.get(), operating.get()) == 0)
        return 0;

    // Work on a copy. convert_pixel_type() returns a new canvas even when the pixel type is
    // unchanged, so convert_color_space() never modifies the canvas owned by the image.
    mi::base::Handle<mi::neuraylib::ICanvas> converted(
        image_api->convert_pixel_type(canvas.get(), target_pixel_type));
    if (!converted)
        return -1;

    // Does nothing if the two color spaces describe the same transformation.
    const mi::Sint32 result = image_api->convert_color_space(
        converted.get(), source.get(), operating.get());
    if (result != 0) {
        std::cerr << "Failed to convert texture";
        if (texture_name)
            std::cerr << " '" << texture_name << "'";
        const char* origin = source->get_origin_identifier();
        std::cerr << " from color space '" << (origin ? origin : "<custom>")
                  << "' into the operating color space (error " << result << ")."
                  << std::endl;
        return result;
    }

    canvas = converted;
    return 0;
}

/// Convenience overload for a canvas that is not backed by a texture in the database,
/// e.g. an environment map: uses the color space tagged on the canvas itself.
inline mi::Sint32 convert_to_operating_color_space(
    mi::neuraylib::IImage_api* image_api,
    const char* target_pixel_type,
    mi::base::Handle<const mi::neuraylib::ICanvas>& canvas,
    const char* texture_name = nullptr)
{
    return convert_to_operating_color_space(
        image_api, nullptr, target_pixel_type, canvas, texture_name);
}

/// Convenience overload for a texture in the database: takes the source color space
/// from ITexture::get_effective_color_space(), which already resolves \c cs_metadata
/// and \c cs_legacy against the underlying image.
inline mi::Sint32 convert_to_operating_color_space(
    mi::neuraylib::IImage_api* image_api,
    const mi::neuraylib::ITexture* texture,
    mi::Size frame_id,
    mi::Size uvtile_id,
    const char* target_pixel_type,
    mi::base::Handle<const mi::neuraylib::ICanvas>& canvas,
    const char* texture_name = nullptr)
{
    if (!image_api || !texture)
        return -1;

    mi::base::Handle<const mi::neuraylib::IColor_space> effective(
        texture->get_effective_color_space(frame_id, uvtile_id));
    return convert_to_operating_color_space(
        image_api, effective.get(), target_pixel_type, canvas, texture_name);
}

}}} // namespace mi::examples::color_space

#endif // EXAMPLE_COLOR_SPACE_SHARED_H
