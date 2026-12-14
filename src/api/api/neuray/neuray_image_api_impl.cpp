/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Implementation of IImage_api
 **
 ** Implements the IImage_api interface
 **/

#include "pch.h"

#include "neuray_class_factory.h"
#include "neuray_image_api_impl.h"

#include <mi/base/handle.h>
#include <mi/neuraylib/iarray.h>
#include <mi/neuraylib/icanvas.h>
#include <mi/neuraylib/ipointer.h>

#include <io/image/image/i_image.h>

namespace MI {

namespace NEURAY {

Image_api_impl::Image_api_impl( mi::neuraylib::INeuray* neuray)
  : m_neuray( neuray),
    m_impl( nullptr)
{
}

Image_api_impl::~Image_api_impl()
{
    m_neuray = nullptr;
}

mi::neuraylib::IColor_space* Image_api_impl::create_color_space(
    const mi::Float32_2_struct& red_primary,
    const mi::Float32_2_struct& green_primary,
    const mi::Float32_2_struct& blue_primary,
    const mi::Float32_2_struct& white_point,
    mi::Float32 gamma,
    mi::Float32 linear_bias,
    const mi::Float32_2_struct& adaptation_white_point,
    const char* origin_identifier) const
{
    return m_impl.create_color_space(
        red_primary,
        green_primary,
        blue_primary,
        white_point,
        gamma,
        linear_bias,
        adaptation_white_point,
        origin_identifier);
}

mi::neuraylib::IColor_space* Image_api_impl::create_color_space(
    const char* origin_identifier) const
{
    return m_impl.create_color_space( origin_identifier);
}

mi::neuraylib::IColor_space* Image_api_impl::create_color_space( mi::Float32 gamma) const
{
    return m_impl.create_color_space( gamma);
}

mi::Float32 Image_api_impl::project_to_gamma(
    const mi::neuraylib::IColor_space* color_space) const
{
    return m_impl.project_to_gamma( color_space);
}

mi::neuraylib::IColor_space* Image_api_impl::clone_color_space(
    const mi::neuraylib::IColor_space* source) const
{
    return m_impl.clone_color_space( source);
}

mi::Sint32 Image_api_impl::assign_color_space_from_to(
    const mi::neuraylib::IColor_space* source, mi::neuraylib::IColor_space* target) const
{
    return m_impl.assign_color_space_from_to( source, target);
}

mi::Sint32 Image_api_impl::compare_color_spaces(
    const mi::neuraylib::IColor_space* lhs,
    const mi::neuraylib::IColor_space* rhs,
    mi::Float32 epsilon) const
{
    return m_impl.compare_color_spaces( lhs, rhs, epsilon);
}

const mi::IString* Image_api_impl::dump_color_space(
    const mi::neuraylib::IColor_space* color_space, const char* name, mi::Size depth) const
{
    return m_impl.dump_color_space( color_space, name, depth);
}

mi::neuraylib::ITile* Image_api_impl::create_tile(
    const char* pixel_type,
    mi::Uint32 width,
    mi::Uint32 height) const
{
    return m_impl.create_tile( pixel_type, width, height);
}

mi::neuraylib::ITile* Image_api_impl::clone_tile( const mi::neuraylib::ITile* tile) const
{
    return m_impl.clone_tile( tile);
}

mi::neuraylib::ICanvas* Image_api_impl::create_canvas(
    const char* pixel_type,
    mi::Uint32 width,
    mi::Uint32 height,
    mi::Uint32 layers,
    bool is_cubemap,
    const mi::neuraylib::IColor_space* color_space) const
{
    return m_impl.create_canvas(
        pixel_type, width, height, layers, is_cubemap, color_space);
}

mi::neuraylib::ICanvas* Image_api_impl::clone_canvas( const mi::neuraylib::ICanvas* canvas) const
{
    return m_impl.clone_canvas( canvas);
}

mi::IArray* Image_api_impl::create_mipmap(
    const mi::neuraylib::ICanvas* canvas, mi::Float32 gamma_override) const
{
    // Not implemented by IMAGE::IMage_api_impl due to the dependencies on Array_impl and IPointer.

    std::vector<mi::base::Handle<mi::neuraylib::ICanvas> > mipmaps;
    m_image_module->create_mipmap( mipmaps, canvas, gamma_override);
    if( mipmaps.empty())
        return nullptr;

    std::string type_name = "Pointer<Interface>[" + std::to_string( mipmaps.size()) + "]";
    auto* array = s_class_factory->create_type_instance<mi::IArray>(
        /*transaction*/ nullptr, type_name.c_str());
    for( mi::Size i = 0; i < mipmaps.size(); ++i) {
        mi::base::Handle<mi::IPointer> element( array->get_element<mi::IPointer>( i));
        element->set_pointer( mipmaps[i].get());
    }

    return array;
}

mi::Sint32 Image_api_impl::read_raw_pixels(
    mi::Uint32 width,
    mi::Uint32 height,
    const mi::neuraylib::ICanvas* canvas,
    mi::Uint32 canvas_x,
    mi::Uint32 canvas_y,
    mi::Uint32 canvas_layer,
    void* buffer,
    bool buffer_topdown,
    const char* buffer_pixel_type,
    mi::Uint32 buffer_padding) const
{
    return m_impl.read_raw_pixels(
        width,
        height,
        canvas,
        canvas_x,
        canvas_y,
        canvas_layer,
        buffer,
        buffer_topdown,
        buffer_pixel_type,
        buffer_padding);
}

mi::Sint32 Image_api_impl::write_raw_pixels(
    mi::Uint32 width,
    mi::Uint32 height,
    mi::neuraylib::ICanvas* canvas,
    mi::Uint32 canvas_x,
    mi::Uint32 canvas_y,
    mi::Uint32 canvas_layer,
    const void* buffer,
    bool buffer_topdown,
    const char* buffer_pixel_type,
    mi::Uint32 buffer_padding) const
{
    return m_impl.write_raw_pixels(
        width,
        height,
        canvas,
        canvas_x,
        canvas_y,
        canvas_layer,
        buffer,
        buffer_topdown,
        buffer_pixel_type,
        buffer_padding);
}

mi::neuraylib::IBuffer* Image_api_impl::create_buffer_from_canvas(
    const mi::neuraylib::ICanvas* canvas,
    const char* image_format,
    const char* pixel_type,
    const mi::IMap* export_options) const
{
    return m_impl.create_buffer_from_canvas(
        canvas,
        image_format,
        pixel_type,
        export_options);
}

mi::neuraylib::ICanvas* Image_api_impl::create_canvas_from_buffer(
    const mi::neuraylib::IBuffer* buffer,
    const char* image_format,
    const char* selector) const
{
    return m_impl.create_canvas_from_buffer( buffer, image_format, selector);
}

mi::neuraylib::ICanvas* Image_api_impl::create_canvas_from_reader(
    mi::neuraylib::IReader* reader, const char* image_format, const char* selector) const
{
    return m_impl.create_canvas_from_reader( reader, image_format, selector);
}

bool Image_api_impl::supports_format_for_decoding(
    const char* image_format, mi::neuraylib::IReader* reader) const
{
    return m_impl.supports_format_for_decoding( image_format, reader);
}

bool Image_api_impl::supports_format_for_encoding( const char* image_format) const
{
    return m_impl.supports_format_for_encoding( image_format);
}

mi::neuraylib::ITile* Image_api_impl::convert_pixel_type(
    const mi::neuraylib::ITile* tile, const char* pixel_type) const
{
    return m_impl.convert_pixel_type( tile, pixel_type);
}

mi::neuraylib::ICanvas* Image_api_impl::convert_pixel_type(
    const mi::neuraylib::ICanvas* canvas, const char* pixel_type) const
{
    return m_impl.convert_pixel_type( canvas, pixel_type);
}

mi::Sint32 Image_api_impl::convert_color_space(
    mi::neuraylib::ITile* tile,
    const mi::neuraylib::IColor_space* old_color_space,
    const mi::neuraylib::IColor_space* new_color_space,
    bool adapt_white_point) const
{
    return m_impl.convert_color_space( tile, old_color_space, new_color_space, adapt_white_point);
}

mi::Sint32 Image_api_impl::convert_color_space(
    mi::neuraylib::ICanvas* canvas,
    const mi::neuraylib::IColor_space* old_color_space,
    const mi::neuraylib::IColor_space* new_color_space,
    bool adapt_white_point) const
{
    return m_impl.convert_color_space( canvas, old_color_space, new_color_space, adapt_white_point);
}

mi::Sint32 Image_api_impl::convert_color_space(
    mi::neuraylib::ICanvas* canvas,
    const mi::neuraylib::IColor_space* new_color_space,
    bool adapt_white_point) const
{
    return m_impl.convert_color_space( canvas, new_color_space, adapt_white_point);
}

mi::Sint32 Image_api_impl::convert_color_space(
    mi::Float32* data,
    mi::Size count,
    mi::Size channels,
    mi::Size stride,
    const mi::neuraylib::IColor_space* old_color_space,
    const mi::neuraylib::IColor_space* new_color_space,
    bool adapt_white_point) const
{
    return m_impl.convert_color_space(
        data, count, channels, stride, old_color_space, new_color_space, adapt_white_point);
}

mi::Uint32 Image_api_impl::get_components_per_pixel( const char* pixel_type) const
{
    return m_impl.get_components_per_pixel( pixel_type);
}

mi::Uint32 Image_api_impl::get_bytes_per_component( const char* pixel_type) const
{
    return m_impl.get_bytes_per_component( pixel_type);
}

const char* Image_api_impl::get_pixel_type_for_channel(
    const char* pixel_type, const char* selector) const
{
    return m_impl.get_pixel_type_for_channel( pixel_type, selector);
}

mi::neuraylib::ICanvas* Image_api_impl::extract_channel(
    const mi::neuraylib::ICanvas* canvas, const char* selector) const
{
    return m_impl.extract_channel( canvas, selector);
}

mi::neuraylib::ITile* Image_api_impl::extract_channel(
    const mi::neuraylib::ITile* tile, const char* selector) const
{
   return m_impl.extract_channel( tile, selector);
}

mi::neuraylib::ICanvas_cuda* Image_api_impl::create_canvas_cuda(
    mi::Sint32 cuda_device_id,
    const char* pixel_type,
    mi::Uint32 width,
    mi::Uint32 height,
    mi::Uint32 layers,
    mi::Float32 gamma) const
{
    // Not implemented by IMAGE::IMage_api_impl due to the #ifdef here.

    return nullptr;
}

mi::neuraylib::ICanvas* Image_api_impl::deprecated_create_canvas(
    const char* pixel_type,
    mi::Uint32 width,
    mi::Uint32 height,
    mi::Uint32 layers,
    bool is_cubemap,
    mi::Float32 gamma) const
{
    return m_impl.deprecated_create_canvas(
        pixel_type, width, height, layers, is_cubemap, gamma);
}

void Image_api_impl::deprecated_adjust_gamma(
    mi::neuraylib::ITile* tile, mi::Float32 old_gamma, mi::Float32 new_gamma) const
{
    return m_impl.deprecated_adjust_gamma( tile, old_gamma, new_gamma);
}

void Image_api_impl::deprecated_adjust_gamma(
    mi::neuraylib::ICanvas* canvas, mi::Float32 new_gamma) const
{
    return m_impl.deprecated_adjust_gamma( canvas, new_gamma);
}

mi::Sint32 Image_api_impl::start()
{
    m_image_module.set();
    m_impl.start();
    return 0;
}

mi::Sint32 Image_api_impl::shutdown()
{
    m_impl.shutdown();
    m_image_module.reset();
    return 0;
}

} // namespace NEURAY

} // namespace MI

