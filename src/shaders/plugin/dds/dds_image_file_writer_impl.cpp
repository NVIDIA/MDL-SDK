/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "pch.h"

#include "dds_image_file_writer_impl.h"

#include "dds_image.h"
#include "dds_utilities.h"

#include <mi/neuraylib/iwriter.h>
#include <mi/neuraylib/itile.h>

#include <algorithm>
#include <cassert>

namespace MI {

namespace DDS {

Image_file_writer_impl::Image_file_writer_impl(
    mi::neuraylib::IImage_api* image_api,
    mi::neuraylib::IWriter* writer,
    const char* pixel_type,
    mi::Uint32 resolution_x,
    mi::Uint32 resolution_y,
    mi::Uint32 nr_of_layers,
    mi::Uint32 miplevels,
    bool is_cubemap,
    const mi::neuraylib::IColor_space* color_space)
  : m_image_api( image_api, mi::base::DUP_INTERFACE),
    m_resolution_x( resolution_x),
    m_resolution_y( resolution_y),
    m_nr_of_layers( nr_of_layers),
    m_miplevels( miplevels),
    m_is_cubemap( is_cubemap),
    m_color_space( color_space, mi::base::DUP_INTERFACE)
{
    assert( !m_is_cubemap || m_nr_of_layers == 6);

    m_writer = writer;
    m_writer->retain();

    m_pixel_type = IMAGE::convert_pixel_type_string_to_enum( pixel_type);

    m_level.resize( m_miplevels);

    for( mi::Size i = 0; i < m_miplevels; ++i) {
        mi::Uint32 width  = std::max( m_resolution_x >> i, 1u);
        mi::Uint32 height = std::max( m_resolution_y >> i, 1u);
        mi::Uint32 depth  = std::max( m_nr_of_layers >> i, 1u);
        mi::Size bytes_per_level
            = mi::Size( width) * height * depth * get_bytes_per_pixel( m_pixel_type);
        m_level[i].resize( bytes_per_level);
    }
}

Image_file_writer_impl::~Image_file_writer_impl()
{
    mi::Uint32 width  = m_resolution_x;
    mi::Uint32 height = m_resolution_y;
    mi::Uint32 depth  = m_nr_of_layers;
    mi::Size bytes_per_level
        = mi::Size( width) * height * depth * get_bytes_per_pixel( m_pixel_type);

    Texture texture;

    for( mi::Size i = 0; i < m_miplevels; ++i) {

        Surface surface( width, height, depth, bytes_per_level, m_level[i].data());
        texture.add_surface( surface);

        width  = std::max( width  / 2, 1u);
        height = std::max( height / 2, 1u);
        depth  = std::max( depth  / 2, 1u);
        bytes_per_level
            = mi::Size( width) * height * depth * get_bytes_per_pixel( m_pixel_type);
    }

    Image image;
    image.create( m_pixel_type, texture, m_is_cubemap);
    if( !image.save( m_writer)) {
        log( mi::base::MESSAGE_SEVERITY_ERROR,
            "The image plugin \"dds\" failed to export an image.");
    }

    m_writer->release();
}

const char* Image_file_writer_impl::get_type() const
{
    return IMAGE::convert_pixel_type_enum_to_string( m_pixel_type);
}

mi::Uint32 Image_file_writer_impl::get_resolution_x( mi::Uint32 level) const
{
    if( level >= m_miplevels)
        return 0;
    return std::max( m_resolution_x >> level, 1u);
}

mi::Uint32 Image_file_writer_impl::get_resolution_y( mi::Uint32 level) const
{
    if( level >= m_miplevels)
        return 0;
    return std::max( m_resolution_y >> level, 1u);
}

mi::Uint32 Image_file_writer_impl::get_layers_size( mi::Uint32 level) const
{
    if( level >= m_miplevels)
        return 0;
    return m_nr_of_layers;
}

mi::Uint32 Image_file_writer_impl::get_tile_resolution_x( mi::Uint32 level) const //-V524 PVS
{
    if( level >= m_miplevels)
        return 0;
    return std::max( m_resolution_x >> level, 1u);
}

mi::Uint32 Image_file_writer_impl::get_tile_resolution_y( mi::Uint32 level) const //-V524 PVS
{
    if( level >= m_miplevels)
        return 0;
    return std::max( m_resolution_y >> level, 1u);
}

mi::Uint32 Image_file_writer_impl::get_miplevels() const
{
    return m_miplevels;
}

bool Image_file_writer_impl::get_is_cubemap() const
{
    return m_is_cubemap;
}

const mi::neuraylib::IColor_space* Image_file_writer_impl::get_color_space() const
{
    m_color_space->retain();
    return m_color_space.get();
}

mi::Float32 Image_file_writer_impl::get_legacy_gamma() const
{
    assert( !"Should not be used");
    return m_image_api->project_to_gamma( m_color_space.get());
}

mi::neuraylib::ITile* Image_file_writer_impl::read(
    mi::Uint32 z, mi::Uint32 level) const
{
    return nullptr;
}

bool Image_file_writer_impl::write(
    const mi::neuraylib::ITile* tile, mi::Uint32 z, mi::Uint32 level)
{
    if( level >= get_miplevels() || z >= get_layers_size( level))
        return false;

#ifndef NDEBUG
    IMAGE::Pixel_type tile_pixel_type
        = IMAGE::convert_pixel_type_string_to_enum( tile->get_type());
    assert( tile_pixel_type == m_pixel_type);
#endif

    mi::Uint32 image_width     = get_resolution_x( level);
    mi::Uint32 image_height    = get_resolution_y( level);
    mi::Size bytes_per_pixel = IMAGE::get_bytes_per_pixel( m_pixel_type);
    mi::Size bytes_per_layer = image_width * (image_height * bytes_per_pixel);

    copy_from_tile_to_dds(
        tile, m_level[level].data() + z * bytes_per_layer, image_width, image_height);

    return true;
}

} // namespace DDS

} // namespace MI
