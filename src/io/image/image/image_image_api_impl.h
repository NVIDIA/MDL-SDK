/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Implementation of IImage_api
 **
 ** Implements the IImage_api interface
 **/

#ifndef IO_IMAGE_IMAGE_IMAGE_IMAGE_API_IMPL_H
#define IO_IMAGE_IMAGE_IMAGE_IMAGE_API_IMPL_H

#include <mi/base/handle.h>
#include <mi/base/interface_implement.h>
#include <mi/neuraylib/iimage_api.h>
#include <mi/neuraylib/ilogging_configuration.h>
#include <mi/neuraylib/iplugin_api.h>

#include <boost/core/noncopyable.hpp>
#include <base/system/main/access_module.h>

namespace mi { class IArray; namespace neuraylib { class IReader; } }

namespace MI {

namespace IMAGE {

class Image_module;

class Image_api_impl
  : public mi::base::Interface_implement<mi::neuraylib::IImage_api>,
    public boost::noncopyable
{
public:
    /// Constructor.
    ///
    /// Usually, \p image_module is \c nullptr, in which case #start() and #stop() have to be used.
    /// If this class is used by Plugin_api_impl below, then the #start() and #stop() calls would
    /// lead to a cyclic module initialization, therefore it is provided directly as argument in
    /// such cases.
    Image_api_impl( IMAGE::Image_module* image_module);

    // public API methods

    mi::neuraylib::IColor_space* create_color_space(
        const mi::Float32_2_struct& red_primary,
        const mi::Float32_2_struct& green_primary,
        const mi::Float32_2_struct& blue_primary,
        const mi::Float32_2_struct& white_point,
        mi::Float32 gamma,
        mi::Float32 linear_bias,
        const mi::Float32_2_struct& adaptation_white_point,
        const char* origin_identifier) const;

    mi::neuraylib::IColor_space* create_color_space( const char* origin_identifier) const;

    mi::neuraylib::IColor_space* create_color_space( mi::Float32 gamma) const;

    mi::Float32 project_to_gamma( const mi::neuraylib::IColor_space* color_space) const;

    mi::neuraylib::IColor_space* clone_color_space( const mi::neuraylib::IColor_space* source) const;

    mi::Sint32 assign_color_space_from_to(
        const mi::neuraylib::IColor_space* source, mi::neuraylib::IColor_space* target) const;

    mi::Sint32 compare_color_spaces(
        const mi::neuraylib::IColor_space* lhs,
        const mi::neuraylib::IColor_space* rhs,
        mi::Float32 epsilon = 0.0f) const;

    const mi::IString* dump_color_space(
        const mi::neuraylib::IColor_space* color_space, const char* name, mi::Size depth) const;

    mi::neuraylib::ITile* create_tile(
        const char* pixel_type,
        mi::Uint32 width,
        mi::Uint32 height) const;

    mi::neuraylib::ITile* clone_tile( const mi::neuraylib::ITile* tile) const;

    mi::neuraylib::ICanvas* create_canvas(
        const char* pixel_type,
        mi::Uint32 width,
        mi::Uint32 height,
        mi::Uint32 layers,
        bool is_cubemap,
        const mi::neuraylib::IColor_space* color_space) const;

    mi::neuraylib::ICanvas* clone_canvas( const mi::neuraylib::ICanvas* canvas) const;

    mi::IArray* create_mipmap(
        const mi::neuraylib::ICanvas* canvas, mi::Float32 gamma_override) const;

    mi::Sint32 read_raw_pixels(
        mi::Uint32 width,
        mi::Uint32 height,
        const mi::neuraylib::ICanvas* canvas,
        mi::Uint32 canvas_x,
        mi::Uint32 canvas_y,
        mi::Uint32 canvas_layer,
        void* buffer,
        bool buffer_topdown,
        const char* buffer_pixel_type,
        mi::Uint32 buffer_padding) const;

    mi::Sint32 write_raw_pixels(
        mi::Uint32 width,
        mi::Uint32 height,
        mi::neuraylib::ICanvas* canvas,
        mi::Uint32 canvas_x,
        mi::Uint32 canvas_y,
        mi::Uint32 canvas_layer,
        const void* buffer,
        bool buffer_topdown,
        const char* buffer_pixel_type,
        mi::Uint32 buffer_padding) const;

    mi::neuraylib::IBuffer* create_buffer_from_canvas(
        const mi::neuraylib::ICanvas* canvas,
        const char* image_format,
        const char* pixel_type,
        const mi::IMap* export_options) const;

    mi::neuraylib::ICanvas* create_canvas_from_buffer(
        const mi::neuraylib::IBuffer* buffer,
        const char* image_format,
        const char* selector) const;

    mi::neuraylib::ICanvas* create_canvas_from_reader(
        mi::neuraylib::IReader* reader,
        const char* image_format,
        const char* selector) const;

    bool supports_format_for_decoding(
        const char* image_format, mi::neuraylib::IReader* reader) const;

    bool supports_format_for_encoding( const char* image_format) const;

    mi::neuraylib::ITile* convert_pixel_type(
        const mi::neuraylib::ITile* tiles, const char* pixel_type) const;

    mi::neuraylib::ICanvas* convert_pixel_type(
        const mi::neuraylib::ICanvas* canvas, const char* pixel_type) const;

    mi::Sint32 convert_color_space(
        mi::neuraylib::ITile* tile,
        const mi::neuraylib::IColor_space* old_color_space,
        const mi::neuraylib::IColor_space* new_color_space,
        bool adapt_white_point = true) const;

    mi::Sint32 convert_color_space(
        mi::neuraylib::ICanvas* canvas,
        const mi::neuraylib::IColor_space* old_color_space,
        const mi::neuraylib::IColor_space* new_color_space,
        bool adapt_white_point = true) const;

    mi::Sint32 convert_color_space(
        mi::neuraylib::ICanvas* canvas,
        const mi::neuraylib::IColor_space* new_color_space,
        bool adapt_white_point = true) const;

    mi::Sint32 convert_color_space(
        mi::Float32* data,
        mi::Size count,
        mi::Size channels,
        mi::Size stride,
        const mi::neuraylib::IColor_space* old_color_space,
        const mi::neuraylib::IColor_space* new_color_space,
        bool adapt_white_point = true) const;

    mi::Uint32 get_components_per_pixel( const char* pixel_type) const;

    mi::Uint32 get_bytes_per_component( const char* pixel_type) const;

    const char* get_pixel_type_for_channel(
        const char* pixel_type, const char* selector) const;

    mi::neuraylib::ICanvas* extract_channel(
        const mi::neuraylib::ICanvas* canvas, const char* selector) const;

    mi::neuraylib::ITile* extract_channel(
        const mi::neuraylib::ITile* tile, const char* selector) const;

    mi::neuraylib::ICanvas_cuda* create_canvas_cuda(
        mi::Sint32 cuda_device_id,
        const char* pixel_type,
        mi::Uint32 width,
        mi::Uint32 height,
        mi::Uint32 layers,
        mi::Float32 gamma) const;

    mi::neuraylib::ICanvas* deprecated_create_canvas(
        const char* pixel_type,
        mi::Uint32 width,
        mi::Uint32 height,
        mi::Uint32 layers,
        bool is_cubemap,
        mi::Float32 gamma) const;

    void deprecated_adjust_gamma(
        mi::neuraylib::ITile* tile, mi::Float32 old_gamma, mi::Float32 new_gamma) const;

    void deprecated_adjust_gamma(
        mi::neuraylib::ICanvas* canvas, mi::Float32 new_gamma) const;

    // internal methods

    /// Starts this API component.
    ///
    /// The implementation of INeuray::start() calls the #start() method of each API component.
    /// This method performs the API component's specific part of the library start.
    ///
    /// \return            0, in case of success, -1 in case of failure.
    mi::Sint32 start();

    /// Shuts down this API component.
    ///
    /// The implementation of INeuray::shutdown() calls the #shutdown() method of each API
    /// component. This method performs the API component's specific part of the library shutdown.
    ///
    /// \return           0, in case of success, -1 in case of failure
    mi::Sint32 shutdown();

private:

    /// Access to the IMAGE module. Might be invalid (see constructor).
    SYSTEM::Access_module<IMAGE::Image_module> m_image_module_access;

    /// The IMAGE module.
    IMAGE::Image_module* m_image_module;
};

/// A dummy implementation of mi::neuraylib::ILogging_configuration, which is used if the real
/// implementation has not been registered with the PLUG module, e.g., in unit tests.
///
/// The only purpose of this dummy implementation is to provide access to the forwarding logger.
class Logging_configuration_impl
  : public mi::base::Interface_implement<mi::neuraylib::ILogging_configuration>,
    public boost::noncopyable
{
public:
    Logging_configuration_impl();

    // public API methods (implemented)

    mi::base::ILogger* get_forwarding_logger() const;

    // public API methods (not implemented)

    void set_receiving_logger( mi::base::ILogger* logger);

    mi::base::ILogger* get_receiving_logger() const;

    mi::Sint32 set_log_level( mi::base::Message_severity level);

    mi::base::Message_severity get_log_level() const;

    mi::Sint32 set_log_level_by_category( const char* category, mi::base::Message_severity level);

    mi::base::Message_severity get_log_level_by_category( const char* category) const;

    void set_log_prefix( mi::Uint32 prefix);

    mi::Uint32 get_log_prefix() const;

    mi::Sint32 set_log_priority( mi::Sint32 priority);

    mi::Sint32 get_log_priority() const;

    mi::Sint32 set_log_locally( bool value);

    bool get_log_locally() const;

private:
    mi::base::Handle<mi::base::ILogger> m_forwarding_logger;
};

/// A dummy implementation of mi::neuraylib::IPlugin_api, which is used if the real implementation
/// has not been registered with the PLUG module, e.g., in unit tests.
///
/// The only purpose of this dummy implementation is to provide access to Logging_configuration_impl
/// and Image_api_impl.
class Plugin_api_impl
  : public mi::base::Interface_implement<mi::neuraylib::IPlugin_api>,
    public boost::noncopyable
{
public:
    Plugin_api_impl( IMAGE::Image_module* image_module);

    // public API methods

    mi::Uint32 get_interface_version() const;

    const char* get_version() const;

    mi::base::IInterface* get_api_component( const mi::base::Uuid& interface_id) const;

    mi::Sint32 register_api_component(
        const mi::base::Uuid& uuid, mi::base::IInterface* api_component);

    mi::Sint32 unregister_api_component( const mi::base::Uuid& uuid);

private:

    mi::base::Handle<Logging_configuration_impl> m_logging_configuration;
    mi::base::Handle<Image_api_impl> m_image_api;
};

} // namespace IMAGE

} // namespace MI

#endif // IO_IMAGE_IMAGE_IMAGE_IMAGE_API_IMPL_H
