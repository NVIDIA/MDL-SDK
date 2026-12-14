/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "pch.h"

#include "dds_image_file_reader_impl.h"

#include "dds_decompress.h"
#include "dds_utilities.h"

#include <mi/neuraylib/iimage_api.h>
#include <mi/neuraylib/ireader.h>
#include <mi/neuraylib/itile.h>

#include <io/image/image/i_image_utilities.h>

#include <algorithm>
#include <cassert>
#include <vector>

namespace MI {

namespace DDS {

Image_file_reader_impl::Image_file_reader_impl(
    mi::neuraylib::IImage_api* image_api, mi::neuraylib::IReader* reader)
  : m_image_api( image_api, mi::base::DUP_INTERFACE),
    m_reader( reader, mi::base::DUP_INTERFACE)
{
    Dds_compress_fmt compress_format = DXTC_none; // avoid warning
    m_is_valid = m_image.load_header(
        m_reader.get(),
        m_header,
        m_header_dx10,
        m_is_header_dx10,
        m_pixel_type,
        m_gamma,
        compress_format);

    if(    m_is_valid
        && m_is_header_dx10
        && (m_header_dx10.m_misc_flag & DDS_RESOURCE_MISC_TEXTURECUBE)) {
        log( mi::base::MESSAGE_SEVERITY_ERROR, "Unsupported DDS cubemap with DX10 header");
        m_is_valid = false;
    }
}

const char* Image_file_reader_impl::get_type() const
{
    return IMAGE::convert_pixel_type_enum_to_string( m_pixel_type);
}

mi::Uint32 Image_file_reader_impl::get_resolution_x( mi::Uint32 level) const
{
    if( level >= m_header.m_mipmap_count)
        return 0;
    return std::max( m_header.m_width >> level, 1u);
}

mi::Uint32 Image_file_reader_impl::get_resolution_y( mi::Uint32 level) const
{
    if( level >= m_header.m_mipmap_count)
        return 0;
    return std::max( m_header.m_height >> level, 1u);
}

mi::Uint32 Image_file_reader_impl::get_layers_size( mi::Uint32 level) const
{
    if( level >= m_header.m_mipmap_count)
        return 0;

    return m_header.m_depth;
}

mi::Uint32 Image_file_reader_impl::get_miplevels() const
{
    return m_header.m_mipmap_count;
}

bool Image_file_reader_impl::get_is_cubemap() const
{
    return (m_header.m_caps2 & DDSF_CUBEMAP) && (m_header.m_depth == 6);
}

const mi::neuraylib::IColor_space* Image_file_reader_impl::get_color_space() const
{
    return m_image_api->create_color_space( m_gamma);
}

mi::Float32 Image_file_reader_impl::get_legacy_gamma() const
{
    return m_gamma;
}

mi::neuraylib::ITile* Image_file_reader_impl::read(
    mi::Uint32 z, mi::Uint32 level) const
{
    if( level >= get_miplevels() || z >= get_layers_size( level))
        return nullptr;

    if( !m_image.is_valid()) {
        m_reader->seek_absolute( 0);
        if( !m_image.load( m_reader.get()))
            return nullptr;
    }

    const Surface& surface = m_image.get_surface( level);
    mi::Uint32 image_width  = surface.get_width();
    mi::Uint32 image_height = surface.get_height();

    mi::base::Handle<mi::neuraylib::ITile> tile( m_image_api->create_tile(
        convert_pixel_type_enum_to_string( m_pixel_type), image_width, image_height));
    if( !tile)
        return nullptr;

    // Non compressed images
    if( !m_image.is_compressed()) {

        mi::Size bytes_per_pixel = get_bytes_per_pixel( m_pixel_type);
        mi::Size bytes_per_layer = mi::Size( image_width) * image_height * bytes_per_pixel;
        copy_from_dds_to_tile(
            surface.get_pixels() + z * bytes_per_layer, image_width, image_height, tile.get());

    } else {

        // Compressed images
        mi::Size bytes_per_pixel = get_bytes_per_pixel( m_pixel_type);
        mi::Size bytes_per_layer = mi::Size( image_width) * image_height * bytes_per_pixel;

        Dxt_decompressor decompressor;
        decompressor.set_source_format( m_image.get_compressed_format(), image_width, image_height);
        decompressor.set_target_format( get_components_per_pixel( m_pixel_type), image_width);

        mi::Uint32 block_height = decompressor.get_block_dimension();
        mi::Size bytes_per_scanline = mi::Size( image_width) * bytes_per_pixel;

        mi::Size bytes_per_compressed_layer = surface.get_size() / surface.get_depth();
        const mi::Uint8* src = surface.get_pixels() + z * bytes_per_compressed_layer;
        std::vector<mi::Uint8> buffer2( bytes_per_layer);

        for( mi::Uint32 block = 0; block < decompressor.get_block_count_y(); ++block) {
            decompressor.decompress_blockline( src, block);
            mi::Uint32 src_y = block * block_height;
            if( src_y >= image_height)
                break;

            mi::Uint32 rows = std::min( block_height, image_height - src_y);
            for( mi::Uint32 row = 0; row < rows; ++row) {
                mi::Uint32 dest_y = m_image.is_cubemap()
                    ? src_y + row
                    : image_height - 1 - (src_y + row);
                memcpy(
                    buffer2.data() + mi::Size( dest_y) * bytes_per_scanline,
                    decompressor.get_scanline( row),
                    bytes_per_scanline);
            }
        }

        copy_from_dds_to_tile( buffer2.data(), image_width, image_height, tile.get());
    }

    return tile.extract();
}

bool Image_file_reader_impl::write(
    const mi::neuraylib::ITile* tile, mi::Uint32 z, mi::Uint32 level)
{
    return false;
}

bool Image_file_reader_impl::is_valid() const
{
    return m_is_valid;
}

} // namespace DDS

} // namespace MI
