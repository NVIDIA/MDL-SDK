/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef SHADERS_PLUGIN_DDS_DDS_UTILITIES_H
#define SHADERS_PLUGIN_DDS_DDS_UTILITIES_H

#include <mi/base.h>
#include <mi/neuraylib/itile.h>

namespace MI {

namespace DDS {

/// The logger used by #log() below. Do not use it directly, because it might be invalid if the
/// plugin API is not available. Use #log() instead.
extern mi::base::Handle<mi::base::ILogger> g_logger;

/// Logs a message.
///
/// The message is discarded if the plugin API and the logger is not available.
void log( mi::base::Message_severity severity, const char* message);

/// Returns the number of bytes per pixel for a neuray pixel type.
mi::Uint32 get_bytes_per_pixel( const char* pixel_type);

/// Returns the number of components per pixel for a neuray pixel type.
mi::Uint32 get_components_per_pixel( const char* pixel_type);

/// Copies a rectangular region of pixels from DDS data to a neuray API tile.
///
/// This method assumes that the DDS data and the neuray API tile use the same pixel type.
///
/// The size of the rectangle is given by the size of the tile.
///
/// \param src      The DDS data to read the pixels from.
/// \param w        The width of the rectangle in the DDS data.
/// \param h        The height of the rectangle in the DDS data.
/// \param tile     The tile to write the pixels to.
/// \return         \c true in case of success, \c false otherwise.
bool copy_from_dds_to_tile(
    const unsigned char* src, mi::Uint32 w, mi::Uint32 h, mi::neuraylib::ITile* tile);

/// Copies a rectangular region of pixels from a neuray API tile to DDS data.
///
/// This method assumes that the DDS data and the neuray API tile use the same pixel type.
///
/// The size of the rectangle is given by the size of the tile.
///
/// \param tile     The tile to read the pixels from.
/// \param dest     The DDS data to write the pixels to.
/// \param w        The width of the rectangle in the DDS data.
/// \param h        The height of the rectangle in the DDS data.
/// \return         \c true in case of success, \c false otherwise.
bool copy_from_tile_to_dds(
    const mi::neuraylib::ITile* tile, unsigned char* dest, mi::Uint32 w, mi::Uint32 h);

} // namespace DDS

} // namespace MI

#endif // SHADERS_PLUGIN_DDS_DDS_UTILITIES_H
