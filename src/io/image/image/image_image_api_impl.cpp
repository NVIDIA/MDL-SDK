/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Implementation of IImage_api
 **
 ** Implements the IImage_api interface
 **/

#include "pch.h"

#include "image_image_api_impl.h"

#include <sstream>

#include <mi/base/handle.h>
#include <mi/neuraylib/ibuffer.h>
#include <mi/neuraylib/icanvas.h>
#include <mi/neuraylib/iimage_plugin.h>
#include <mi/neuraylib/imap.h>
#include <mi/neuraylib/istring.h>
#include <mi/neuraylib/version.h>

#include <base/data/idata/i_idata_factory.h>
#include <base/data/idata/idata_simple_impl.h>
#include <base/hal/disk/disk_memory_reader_writer_impl.h>
#include <base/lib/log/i_log_logger.h>
#include <base/lib/log/i_log_utilities.h>
#include <base/util/string_utils/i_string_lexicographic_cast.h>

#include "i_image.h"
#include "i_image_access_canvas.h"
#include "image_color_space_impl.h"

namespace MI {

namespace IMAGE {

namespace {

std::string get_prefix( mi::Size depth)
{
    return std::string( 4 * depth, ' ');
}

} // namespace

Image_api_impl::Image_api_impl( IMAGE::Image_module* image_module)
  : m_image_module( image_module)
{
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
    return IMAGE::create_color_space(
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
    return IMAGE::create_color_space( origin_identifier);
}

mi::neuraylib::IColor_space* Image_api_impl::create_color_space( mi::Float32 gamma) const
{
    return IMAGE::create_color_space( gamma);
}

mi::Float32 Image_api_impl::project_to_gamma(
    const mi::neuraylib::IColor_space* color_space) const
{
    return IMAGE::project_to_gamma( color_space);
}

mi::neuraylib::IColor_space* Image_api_impl::clone_color_space(
    const mi::neuraylib::IColor_space* source) const
{
    return IMAGE::clone_color_space( source);
}

mi::Sint32 Image_api_impl::assign_color_space_from_to(
    const mi::neuraylib::IColor_space* source, mi::neuraylib::IColor_space* target) const
{
    if( !source || !target)
        return -1;

    target->set_red_primary( source->get_red_primary());
    target->set_green_primary( source->get_green_primary());
    target->set_blue_primary( source->get_blue_primary());
    target->set_white_point( source->get_white_point());
    target->set_gamma( source->get_gamma());
    target->set_linear_bias( source->get_linear_bias());
    target->set_adaptation_white_point( source->get_adaptation_white_point());
    target->set_origin_identifier( source->get_origin_identifier());
    return 0;
}

mi::Sint32 Image_api_impl::compare_color_spaces(
    const mi::neuraylib::IColor_space* lhs,
    const mi::neuraylib::IColor_space* rhs,
    mi::Float32 epsilon) const
{
    return IMAGE::compare_color_spaces( lhs, rhs, epsilon);
}

const mi::IString* Image_api_impl::dump_color_space(
    const mi::neuraylib::IColor_space* color_space, const char* name, mi::Size depth) const
{
    if( !color_space)
        return nullptr;

    std::ostringstream s;
    if( name)
        s << "Color_space " << name << " = ";
    s << "{\n";

    std::string prefix = get_prefix( depth + 1);
    mi::Float32_2_struct red_primary = color_space->get_red_primary();
    mi::Float32_2_struct green_primary = color_space->get_green_primary();
    mi::Float32_2_struct blue_primary = color_space->get_blue_primary();
    mi::Float32_2_struct white_point = color_space->get_white_point();
    mi::Float32_2_struct adaptation_white_point = color_space->get_adaptation_white_point();

    s << prefix << "Float32<2> red_primary = ("
      << red_primary.x << ", " << red_primary.y << ");\n";
    s << prefix << "Float32<2> green_primary = ("
      << green_primary.x << ", " << green_primary.y << ");\n";
    s << prefix << "Float32<2> blue_primary = ("
      << blue_primary.x << ", " << blue_primary.y << ");\n";
    s << prefix << "Float32<2> white_point = ("
      << white_point.x << ", " << white_point.y << ");\n";
    s << prefix << "Float32 gamma = " << color_space->get_gamma() << ";\n";
    s << prefix << "Float32 linear_bias = " << color_space->get_linear_bias() << ";\n";
    s << prefix << "Float32<2> adaptation_white_point = ("
      << adaptation_white_point.x << ", " << adaptation_white_point.y << ");\n";
    s << prefix << "String origin_identifier = ";
    if( const char* origin_identifier = color_space->get_origin_identifier())
        s << '"' << origin_identifier << '"';
    else
        s << "(unset)";
    s << ";\n" << get_prefix( depth) << '}';

    return new IDATA::String_impl( s.str().c_str());
}

mi::neuraylib::ITile* Image_api_impl::create_tile(
    const char* pixel_type,
    mi::Uint32 width,
    mi::Uint32 height) const
{
    const IMAGE::Pixel_type pixel_type_enum = IMAGE::convert_pixel_type_string_to_enum( pixel_type);
    if( pixel_type_enum == IMAGE::PT_UNDEF)
        return nullptr;

    return m_image_module->create_tile( pixel_type_enum, width, height);
}

mi::neuraylib::ITile* Image_api_impl::clone_tile( const mi::neuraylib::ITile* tile) const
{
    if( !tile)
        return nullptr;

    return m_image_module->clone_tile( tile);
}

mi::neuraylib::ICanvas* Image_api_impl::create_canvas(
    const char* pixel_type,
    mi::Uint32 width,
    mi::Uint32 height,
    mi::Uint32 layers,
    bool is_cubemap,
    const mi::neuraylib::IColor_space* color_space) const
{
    IMAGE::Pixel_type pixel_type_enum = IMAGE::convert_pixel_type_string_to_enum( pixel_type);
    if( pixel_type_enum == IMAGE::PT_UNDEF)
        return nullptr;

    return m_image_module->create_canvas(
        pixel_type_enum, width, height, layers, is_cubemap, color_space);
}

mi::neuraylib::ICanvas* Image_api_impl::clone_canvas( const mi::neuraylib::ICanvas* canvas) const
{
    if( !canvas)
        return nullptr;

    return m_image_module->clone_canvas( canvas);
}

mi::IArray* Image_api_impl::create_mipmap(
    const mi::neuraylib::ICanvas* canvas, mi::Float32 gamma_override) const
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return nullptr;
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
    if( !canvas || !buffer || !buffer_pixel_type)
        return -1;

    if( width == 0 || height == 0)
        return -2;

    const IMAGE::Pixel_type pixel_type
        = IMAGE::convert_pixel_type_string_to_enum( buffer_pixel_type);
    if( pixel_type == IMAGE::PT_UNDEF)
        return -3;

    IMAGE::Access_canvas access_canvas( canvas);
    const bool success = access_canvas.read_rect(
        static_cast<mi::Uint8*>( buffer),
        buffer_topdown,
        pixel_type,
        canvas_x,
        canvas_y,
        width,
        height,
        buffer_padding,
        canvas_layer);
    return success ? 0 : -4;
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
    if( !canvas || !buffer || !buffer_pixel_type)
        return -1;

    if( width == 0 || height == 0)
        return -2;

    const IMAGE::Pixel_type pixel_type
        = IMAGE::convert_pixel_type_string_to_enum( buffer_pixel_type);
    if( pixel_type == IMAGE::PT_UNDEF)
        return -3;

    IMAGE::Edit_canvas edit_canvas( canvas);
    const bool success = edit_canvas.write_rect(
        static_cast<const mi::Uint8*>( buffer), buffer_topdown,
        pixel_type,
        canvas_x,
        canvas_y,
        width,
        height,
        buffer_padding,
        canvas_layer);
    return success ? 0 : -4;
}

mi::neuraylib::IBuffer* Image_api_impl::create_buffer_from_canvas(
    const mi::neuraylib::ICanvas* canvas,
    const char* image_format,
    const char* pixel_type,
    const mi::IMap* export_options) const
{
    if( !canvas || !image_format || !pixel_type)
        return nullptr;

    return m_image_module->create_buffer_from_canvas(
        canvas, image_format, pixel_type, export_options);
}

mi::neuraylib::ICanvas* Image_api_impl::create_canvas_from_buffer(
    const mi::neuraylib::IBuffer* buffer,
    const char* image_format,
    const char* selector) const
{
    if( !buffer || !image_format)
        return nullptr;

    DISK::Memory_reader_impl reader( buffer);
    return m_image_module->create_canvas(
        IMAGE::Memory_based(), &reader, image_format, selector);
}

mi::neuraylib::ICanvas* Image_api_impl::create_canvas_from_reader(
    mi::neuraylib::IReader* reader, const char* image_format, const char* selector) const
{
    if( !reader || !image_format)
        return nullptr;

    return m_image_module->create_canvas(
        IMAGE::Memory_based(), reader, image_format, selector);
}

bool Image_api_impl::supports_format_for_decoding(
    const char* image_format, mi::neuraylib::IReader* reader) const
{
   const mi::neuraylib::IImage_plugin* plugin =
        m_image_module->find_plugin_for_import( image_format, reader);
    return plugin != nullptr;
}

bool Image_api_impl::supports_format_for_encoding( const char* image_format) const
{
    const mi::neuraylib::IImage_plugin* plugin =
        m_image_module->find_plugin_for_export( image_format);

    return plugin != nullptr;
}

mi::neuraylib::ITile* Image_api_impl::convert_pixel_type(
    const mi::neuraylib::ITile* tile, const char* pixel_type) const
{
    const IMAGE::Pixel_type pixel_type_enum = IMAGE::convert_pixel_type_string_to_enum( pixel_type);
    if( pixel_type_enum == IMAGE::PT_UNDEF)
        return nullptr;

    return m_image_module->convert_tile( tile, pixel_type_enum);
}

mi::neuraylib::ICanvas* Image_api_impl::convert_pixel_type(
    const mi::neuraylib::ICanvas* canvas, const char* pixel_type) const
{
    const IMAGE::Pixel_type pixel_type_enum = IMAGE::convert_pixel_type_string_to_enum( pixel_type);
    if( pixel_type_enum == IMAGE::PT_UNDEF)
        return nullptr;

    return m_image_module->convert_canvas( canvas, pixel_type_enum);
}

mi::Sint32 Image_api_impl::convert_color_space(
    mi::neuraylib::ITile* tile,
    const mi::neuraylib::IColor_space* old_color_space,
    const mi::neuraylib::IColor_space* new_color_space,
    bool adapt_white_point) const
{
    return m_image_module->convert_color_space(
        tile, old_color_space, new_color_space, adapt_white_point);
}

mi::Sint32 Image_api_impl::convert_color_space(
    mi::neuraylib::ICanvas* canvas,
    const mi::neuraylib::IColor_space* old_color_space,
    const mi::neuraylib::IColor_space* new_color_space,
    bool adapt_white_point) const
{
    return m_image_module->convert_color_space(
        canvas, old_color_space, new_color_space, adapt_white_point);
}

mi::Sint32 Image_api_impl::convert_color_space(
    mi::neuraylib::ICanvas* canvas,
    const mi::neuraylib::IColor_space* new_color_space,
    bool adapt_white_point) const
{
    return m_image_module->convert_color_space( canvas, new_color_space, adapt_white_point);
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
    return m_image_module->convert_color_space(
        data, count, channels, stride, old_color_space, new_color_space, adapt_white_point);
}

mi::Uint32 Image_api_impl::get_components_per_pixel( const char* pixel_type) const
{
    const IMAGE::Pixel_type pixel_type_enum = IMAGE::convert_pixel_type_string_to_enum( pixel_type);
    return IMAGE::get_components_per_pixel( pixel_type_enum);
}

mi::Uint32 Image_api_impl::get_bytes_per_component( const char* pixel_type) const
{
    const IMAGE::Pixel_type pixel_type_enum = IMAGE::convert_pixel_type_string_to_enum( pixel_type);
    return IMAGE::get_bytes_per_component( pixel_type_enum);
}

const char* Image_api_impl::get_pixel_type_for_channel(
    const char* pixel_type, const char* selector) const
{
    const IMAGE::Pixel_type pixel_type_enum = IMAGE::convert_pixel_type_string_to_enum( pixel_type);
    const IMAGE::Pixel_type result = IMAGE::get_pixel_type_for_channel( pixel_type_enum, selector);
    return convert_pixel_type_enum_to_string( result);
}

mi::neuraylib::ICanvas* Image_api_impl::extract_channel(
    const mi::neuraylib::ICanvas* canvas, const char* selector) const
{
    return m_image_module->extract_channel( canvas, selector);
}

mi::neuraylib::ITile* Image_api_impl::extract_channel(
    const mi::neuraylib::ITile* tile, const char* selector) const
{
    return m_image_module->extract_channel( tile, selector);
}

mi::neuraylib::ICanvas_cuda* Image_api_impl::create_canvas_cuda(
    mi::Sint32 cuda_device_id,
    const char* pixel_type,
    mi::Uint32 width,
    mi::Uint32 height,
    mi::Uint32 layers,
    mi::Float32 gamma) const
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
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
    const IMAGE::Pixel_type pixel_type_enum = IMAGE::convert_pixel_type_string_to_enum( pixel_type);
    if( pixel_type_enum == IMAGE::PT_UNDEF)
        return nullptr;

    return m_image_module->create_canvas(
        pixel_type_enum, width, height, layers, is_cubemap, gamma);
}

void Image_api_impl::deprecated_adjust_gamma(
    mi::neuraylib::ITile* tile, mi::Float32 old_gamma, mi::Float32 new_gamma) const
{
    m_image_module->adjust_gamma( tile, old_gamma, new_gamma);
}

void Image_api_impl::deprecated_adjust_gamma(
    mi::neuraylib::ICanvas* canvas, mi::Float32 new_gamma) const
{
    m_image_module->adjust_gamma( canvas, new_gamma);
}

mi::Sint32 Image_api_impl::start()
{
    m_image_module_access.set();
    m_image_module = m_image_module_access.operator->();
    return 0;
}

mi::Sint32 Image_api_impl::shutdown()
{
    m_image_module = nullptr;
    m_image_module_access.reset();
    return 0;
}

Logging_configuration_impl::Logging_configuration_impl()
  : m_forwarding_logger( new LOG::Forwarding_logger)
{
}

void Logging_configuration_impl::set_receiving_logger( mi::base::ILogger* logger)
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
}

mi::base::ILogger* Logging_configuration_impl::get_receiving_logger() const
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return nullptr;
}

mi::base::ILogger* Logging_configuration_impl::get_forwarding_logger() const
{
    m_forwarding_logger->retain();
    return m_forwarding_logger.get();
}

mi::Sint32 Logging_configuration_impl::set_log_level( mi::base::Message_severity level)
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return -1;
}

mi::base::Message_severity Logging_configuration_impl::get_log_level() const
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return mi::base::MESSAGE_SEVERITY_INFO;
}

mi::Sint32 Logging_configuration_impl::set_log_level_by_category(
    const char* category, mi::base::Message_severity level)
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return -1;
}

mi::base::Message_severity Logging_configuration_impl::get_log_level_by_category(
    const char* category) const
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return mi::base::MESSAGE_SEVERITY_INFO;
}

void Logging_configuration_impl::set_log_prefix( mi::Uint32 prefix)
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
}

mi::Uint32 Logging_configuration_impl::get_log_prefix() const
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return 0;
}

mi::Sint32 Logging_configuration_impl::set_log_priority( mi::Sint32 priority)
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return -1;
}

mi::Sint32 Logging_configuration_impl::get_log_priority() const
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return 0;
}

mi::Sint32 Logging_configuration_impl::set_log_locally( bool value)
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return -1;
}

bool Logging_configuration_impl::get_log_locally() const
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return false;
}

Plugin_api_impl::Plugin_api_impl( IMAGE::Image_module* image_module)
{
    m_logging_configuration = new Logging_configuration_impl;
    m_image_api = new Image_api_impl( image_module);
}

mi::Uint32 Plugin_api_impl::get_interface_version() const
{
    return MI_NEURAYLIB_API_VERSION;
}

const char* Plugin_api_impl::get_version() const
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return nullptr;
}

mi::base::IInterface* Plugin_api_impl::get_api_component(
    const mi::base::Uuid& uuid) const
{
    if( uuid == mi::neuraylib::ILogging_configuration::IID()) {
        m_logging_configuration->retain();
        return m_logging_configuration.get();
    }

    if( uuid == mi::neuraylib::IImage_api::IID()) {
        m_image_api->retain();
        return m_image_api.get();
    }

    return nullptr;
}

mi::Sint32 Plugin_api_impl::register_api_component(
    const mi::base::Uuid& uuid, mi::base::IInterface* api_component)
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return -1;
}

mi::Sint32 Plugin_api_impl::unregister_api_component( const mi::base::Uuid& uuid)
{
    ASSERT( M_IMAGE, !"not implemented by this implementation");
    return -1;
}

} // namespace IMAGE

} // namespace MI
