/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef SHADERS_PLUGIN_OPENIMAGEIO_OPENIMAGEIO_IMAGE_PLUGIN_IMPL_H
#define SHADERS_PLUGIN_OPENIMAGEIO_OPENIMAGEIO_IMAGE_PLUGIN_IMPL_H

#include <mi/base/handle.h>
#include <mi/neuraylib/iimage_api.h>
#include <mi/neuraylib/iimage_plugin.h>

#include <string>
#include <vector>

#include <io/image/image/i_image_utilities.h>

namespace MI {

namespace MI_OIIO {

// The plugin has the following limitations:
// - 3d textures and cubemaps are not supported.
// - Higher miplevels are ignored.
// - Per-channel pixel types are not supported.
// - Deep pixels are not supported.
// - Metadata is mostly ignored, in particular the "oiio:ColorSpace" attribute.
class Image_plugin_impl : public mi::neuraylib::IImage_plugin
{
public:
    /// Constructor.
    ///
    /// \param name          Name of the plugin (start with \c "oiio_").
    /// \param oiio_format   Corresponding OIIO format.
    Image_plugin_impl( const char* name, const char* oiio_format);

    virtual ~Image_plugin_impl() { }

    // methods of mi::base::Plugin

    const char* get_name() const override { return m_name.c_str(); }

    const char* get_type() const override { return MI_NEURAY_IMAGE_PLUGIN_TYPE; }

    mi::Sint32 get_version() const override { return 1; }

    const char* get_compiler() const override { return "unknown"; }

    void release() override { delete this; }

    // methods of mi::neuraylib::IImage_plugin

    bool init( mi::neuraylib::IPlugin_api* plugin_api) override;

    bool exit( mi::neuraylib::IPlugin_api* plugin_api) override;

    const char* get_file_extension( mi::Uint32 index) const override;

    const char* get_supported_type( mi::Uint32 index) const override;

    mi::neuraylib::Impexp_priority get_priority() const override;

    bool supports_selectors() const override { return true; }

    bool test( mi::neuraylib::IReader* reader) const override;

    mi::neuraylib::IImage_file* open_for_reading(
        mi::neuraylib::IReader* reader, const char* selector) const override;

    mi::neuraylib::IImage_file* open_for_writing(
        mi::neuraylib::IWriter* writer,
        const char* pixel_type,
        mi::Uint32 resolution_x,
        mi::Uint32 resolution_y,
        mi::Uint32 nr_of_layers,
        mi::Uint32 miplevels,
        bool is_cubemap,
        const mi::neuraylib::IColor_space* color_space,
        const mi::IMap* export_options) const override;

private:

    /// Indicates whether this plugin supports exporting (files and streams) with at least one of
    /// our pixel types
    bool supports_export() const;

    /// The name of this plugin.
    std::string m_name;

    /// The OIIO format handled by this plugin.
    std::string m_oiio_format;

    /// The file extensions supported by this plugin.
    std::vector<std::string> m_extensions;

    /// The pixel types supported by this plugin for export.
    std::vector<IMAGE::Pixel_type> m_pixel_types;

    /// API component IImage_api.
    mi::base::Handle<mi::neuraylib::IImage_api> m_image_api;
};

} // namespace MI_OIIO

} // namespace MI

#endif // SHADERS_PLUGIN_OPENIMAGEIO_OPENIMAGEIO_IMAGE_PLUGIN_IMPL_H
