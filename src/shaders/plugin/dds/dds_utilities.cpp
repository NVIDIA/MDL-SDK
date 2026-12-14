/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "pch.h"

#include "dds_utilities.h"
#include <cstring>

namespace MI {

namespace DDS {

mi::base::Handle<mi::base::ILogger> g_logger;

void log( mi::base::Message_severity severity, const char* message)
{
    if( !g_logger)
        return;

    g_logger->message( severity, "DDS:IMAGE", message);
}

mi::Uint32 get_bytes_per_pixel( const char* pixel_type)
{
    if( strcmp( pixel_type, "Sint8"   ) == 0) return  1;
    if( strcmp( pixel_type, "Float32" ) == 0) return  4;
    if( strcmp( pixel_type, "Rgb"     ) == 0) return  3;
    if( strcmp( pixel_type, "Rgba"    ) == 0) return  4;
    if( strcmp( pixel_type, "Rgba_16" ) == 0) return  8;
    if( strcmp( pixel_type, "Color"   ) == 0) return 16;
    return 0;
}

mi::Uint32 get_components_per_pixel( const char* pixel_type)
{
    if( strcmp( pixel_type, "Sint8"   ) == 0) return  1;
    if( strcmp( pixel_type, "Float32" ) == 0) return  1;
    if( strcmp( pixel_type, "Rgb"     ) == 0) return  3;
    if( strcmp( pixel_type, "Rgba"    ) == 0) return  4;
    if( strcmp( pixel_type, "Rgba_16" ) == 0) return  4;
    if( strcmp( pixel_type, "Color"   ) == 0) return  4;
    return 0;
}

bool copy_from_dds_to_tile(
    const unsigned char* src,
    mi::Uint32 data_width,
    mi::Uint32 data_height,
    mi::neuraylib::ITile* tile)
{
    // Compute the rectangular region that is to be copied
    const mi::Uint32 tile_width  = tile->get_resolution_x();
    const mi::Uint32 tile_height = tile->get_resolution_y();
    const mi::Uint32 x_end = std::min( tile_width,  data_width);
    const mi::Uint32 y_end = std::min( tile_height, data_height);

    const mi::Uint32 bytes_per_pixel = get_bytes_per_pixel( tile->get_type());
    if( bytes_per_pixel == 0)
         return false;

    // Copy pixel data using memcpy() for each scanline.
    const mi::Uint32 bytes_per_scanline = x_end * bytes_per_pixel;
    char* dest = static_cast<char*>( tile->get_data());
    for( mi::Uint32 y = 0; y < y_end; ++y) {
        memcpy( dest, src, bytes_per_scanline);
        src  += data_width * bytes_per_pixel;
        dest += tile_width * bytes_per_pixel;
    }
    return true;
}

bool copy_from_tile_to_dds(
    const mi::neuraylib::ITile* tile,
    unsigned char* dest,
    mi::Uint32 data_width,
    mi::Uint32 data_height)
{
    // Compute the rectangular region that is to be copied
    const mi::Uint32 tile_width  = tile->get_resolution_x();
    const mi::Uint32 tile_height = tile->get_resolution_y();
    const mi::Uint32 x_end = std::min( tile_width,  data_width);
    const mi::Uint32 y_end = std::min( tile_height, data_height);

    const mi::Uint32 bytes_per_pixel = get_bytes_per_pixel( tile->get_type());
    if( bytes_per_pixel == 0)
         return false;

    // Copy pixel data using memcpy() for each scanline.
    const mi::Uint32 bytes_per_scanline = x_end * bytes_per_pixel;
    const char* src = static_cast<const char*>( tile->get_data());
    for( mi::Uint32 y = 0; y < y_end; ++y) {
        memcpy( dest, src, bytes_per_scanline);
        src  += tile_width * bytes_per_pixel;
        dest += data_width * bytes_per_pixel;
    }
    return true;
}

} // namespace DDS

} // namespace MI
