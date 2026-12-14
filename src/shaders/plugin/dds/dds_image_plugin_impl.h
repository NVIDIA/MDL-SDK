/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef SHADERS_PLUGIN_DDS_DDS_IMAGE_PLUGIN_IMPL_H
#define SHADERS_PLUGIN_DDS_DDS_IMAGE_PLUGIN_IMPL_H

#include <mi/base/handle.h>
#include <mi/neuraylib/iimage_api.h>
#include <mi/neuraylib/iimage_plugin.h>

namespace MI {

namespace DDS {

class Image_plugin_impl : public mi::neuraylib::IImage_plugin
{
public:

    virtual ~Image_plugin_impl() { }

    // methods of mi::base::Plugin

    const char* get_name() const { return "dds"; }

    const char* get_type() const { return MI_NEURAY_IMAGE_PLUGIN_TYPE; }

    mi::Sint32 get_version() const { return 1; }

    const char* get_compiler() const { return "unknown"; }

    void release() { delete this; }

    // methods of mi::neuraylib::IImage_plugin

    bool init( mi::neuraylib::IPlugin_api* plugin_api);

    bool exit( mi::neuraylib::IPlugin_api* plugin_api);

    const char* get_file_extension( mi::Uint32 index) const;

    const char* get_supported_type( mi::Uint32 index) const;

    mi::neuraylib::Impexp_priority get_priority() const;

    bool supports_selectors() const { return false; }

    bool test( mi::neuraylib::IReader* reader) const;

    mi::neuraylib::IImage_file* open_for_writing(
        mi::neuraylib::IWriter* writer,
        const char* pixel_type,
        mi::Uint32 resolution_x,
        mi::Uint32 resolution_y,
        mi::Uint32 nr_of_layers,
        mi::Uint32 miplevels,
        bool is_cubemap,
        const mi::neuraylib::IColor_space* color_space,
        const mi::IMap* export_options) const;

    mi::neuraylib::IImage_file* open_for_reading(
        mi::neuraylib::IReader* reader, const char* selector) const;

private:

    /// API component IImage_api.
    mi::base::Handle<mi::neuraylib::IImage_api> m_image_api;
};

} // namespace DDS

} // namespace MI

#endif // SHADERS_PLUGIN_DDS_DDS_IMAGE_PLUGIN_IMPL_H
