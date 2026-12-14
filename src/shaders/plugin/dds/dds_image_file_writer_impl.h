/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef SHADERS_PLUGIN_DDS_DDS_IMAGE_FILE_WRITER_IMPL_H
#define SHADERS_PLUGIN_DDS_DDS_IMAGE_FILE_WRITER_IMPL_H

#include <mi/base.h>
#include <mi/neuraylib/icolor_space.h>
#include <mi/neuraylib/iimage_api.h>
#include <mi/neuraylib/iimage_plugin.h>

#include "dds_texture.h"

#include <vector>
#include <io/image/image/i_image_utilities.h>

namespace MI {

namespace DDS {

class Image_file_writer_impl : public mi::base::Interface_implement<mi::neuraylib::IImage_file>
{
public:
    /// Constructor.
    Image_file_writer_impl(
        mi::neuraylib::IImage_api* image_api,
        mi::neuraylib::IWriter* writer,
        const char* pixel_type,
        mi::Uint32 resolution_x,
        mi::Uint32 resolution_y,
        mi::Uint32 nr_of_layers,
        mi::Uint32 miplevels,
        bool is_cubemap,
        const mi::neuraylib::IColor_space* color_space);

    /// Destructor.
    ~Image_file_writer_impl();

    // methods of mi::neuraylib::IImage_file

    const char* get_type() const;

    mi::Uint32 get_resolution_x( mi::Uint32 level) const;

    mi::Uint32 get_resolution_y( mi::Uint32 level) const;

    mi::Uint32 get_layers_size( mi::Uint32 level) const;

    mi::Uint32 get_tile_resolution_x( mi::Uint32 level) const;

    mi::Uint32 get_tile_resolution_y( mi::Uint32 level) const;

    mi::Uint32 get_miplevels() const;

    bool get_is_cubemap() const;

    const mi::neuraylib::IColor_space* get_color_space() const;

    mi::Float32 get_legacy_gamma() const;

    /// Does nothing and returns always \false.
    mi::neuraylib::ITile* read(
        mi::Uint32 z,
        mi::Uint32 level) const;

    bool write(
        const mi::neuraylib::ITile* tile,
        mi::Uint32 z,
        mi::Uint32 level);

private:

    /// API component IImage_api.
    mi::base::Handle<mi::neuraylib::IImage_api> m_image_api;

    /// The writer used to export the image.
    mi::neuraylib::IWriter* m_writer;

    /// The width of the image.
    mi::Uint32 m_resolution_x;

    /// The height of the image.
    mi::Uint32 m_resolution_y;

    /// The depth of the image.
    mi::Uint32 m_nr_of_layers;

    /// The number of miplevels of the image.
    mi::Uint32 m_miplevels;

    /// Flag for cubemaps.
    bool m_is_cubemap;

    /// The color space of the image.
    mi::base::Handle<const mi::neuraylib::IColor_space> m_color_space;

    /// The pixel type;
    IMAGE::Pixel_type m_pixel_type;

    /// Buffer for tile data
    std::vector<std::vector<mi::Uint8> > m_level;
};

} // namespace DDS

} // namespace MI

#endif // SHADERS_PLUGIN_DDS_DDS_IMAGE_FILE_WRITER_IMPL_H
