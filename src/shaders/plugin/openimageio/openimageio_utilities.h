/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef SHADERS_PLUGIN_OPENIMAGEIO_OPENIMAGEIO_UTILITIES_H
#define SHADERS_PLUGIN_OPENIMAGEIO_OPENIMAGEIO_UTILITIES_H

#include <mi/base.h>

#include <OpenImageIO/imageio.h>

#include <io/image/image/i_image_utilities.h>

namespace mi {
namespace neuraylib {
class IColor_space;
class IDebug_configuration;
class IImage_api;
class IReader;
class ITile;
class IWriter;
} // namespace neuraylib
} // namespace mi

namespace MI {

namespace MI_OIIO {

/// Value of the debug option \c oiio_ignore_color_space_metadata_on_import.
extern bool g_ignore_color_space_metadata_on_import;

/// Value of the debug option \c oiio_simplified_color_space_metadata_on_export.
extern bool g_simplified_color_space_metadata_on_export;

/// The logger used by #log() below. Do not use it directly, because it might be invalid if the
/// plugin API is not available. Use #log() instead.
extern mi::base::Handle<mi::base::ILogger> g_logger;

/// Logs a message.
///
/// The message is discarded if the plugin API and the logger is not available.
void log( mi::base::Message_severity severity, const char* message);

/// Returns the OIIO base type for a \em single channel of our pixel type.
OIIO::TypeDesc::BASETYPE get_base_type( IMAGE::Pixel_type pixel_type);

/// Returns the OIIO image spec for our pixel type and resolution.
OIIO::ImageSpec get_image_spec(
    IMAGE::Pixel_type,
    mi::Uint32 resolution_x,
    mi::Uint32 resolution_y,
    mi::Uint32 resolution_z);

/// Returns our pixel type for the given image spec.
IMAGE::Pixel_type get_pixel_type( const OIIO::ImageSpec& spec);

/// Returns the gamma value that should be used for the given image spec.
mi::Float32 get_gamma( const OIIO::ImageSpec& spec, bool support_cs_legacy);

/// Returns the color space identified by the given OIIO color-space name, or \c nullptr if the name
/// is not supported.
mi::neuraylib::IColor_space* get_color_space(
    mi::neuraylib::IImage_api* image_api, const std::string& oiio_name);

/// Returns the color space for the given image spec.
///
/// Uses the "oiio:ColorSpace" attribute if it is supported. Otherwise, falls back to the gamma
/// value returned by #get_gamma() (without support for \c cs_legacy).
mi::neuraylib::IColor_space* get_color_space(
    mi::neuraylib::IImage_api* image_api, const OIIO::ImageSpec& spec);

/// Premultiplies color channels by alpha channel (as expected by OIIO for export by default).
const mi::neuraylib::ITile* associate_alpha(
    mi::neuraylib::IImage_api* image_api, const mi::neuraylib::ITile* tile, mi::Float32 gamma);

/// Un-premultiplies color channels by alpha channel (as delivered by OIIO upon import by default).
mi::neuraylib::ITile* unassociate_alpha(
    mi::neuraylib::IImage_api* image_api, mi::neuraylib::ITile* tile, mi::Float32 gamma);

/// Wraps a reader into an input proxy.
OIIO::Filesystem::IOProxy* create_input_proxy(
    mi::neuraylib::IReader* reader, bool use_buffer, std::vector<char>* buffer);

/// Wraps a writer into an output proxy. Unused (slower than local buffer).
OIIO::Filesystem::IOProxy* create_output_proxy( mi::neuraylib::IWriter* writer);

/// Expands gray-alpha (YA) data row by row into RGBA data.
///
/// All parameters below can be computed from the corresponding ITile interface.
///
/// \param bpc            Bytes per channel. Implementation supports only bpc == 1, 2, or 4.
/// \param resolution_x   Resolution in x-direction.
/// \param resolution_y   Resolution in y-direction.
/// \param data           Data buffer.
void expand_ya_to_rgba(
    int bpc, mi::Uint32 resolution_x, mi::Uint32 resolution_y, mi::Uint8* data);

/// Computes properties that depend on the selector (and the image spec).
///
/// \note The following limitations apply for layer:
///       - Channels of a layer need to be contiguous.
///       - Channels of a layer need be sorted in RGB(A) order, followed by other channels.
///       The limitations should be met for OpenEXR images because:
///       - OpenEXR seems to sort channels by layers (no interleaving).
///       - OpenImageIO sorts channels within a layer (RGB(A), followed by other channels).
///
/// \note The selector needs to match a channel name, or the name of a layer (selector plus dot as
///       a prefix) without further nested layers (no more dots). For multipart images, the selector
///       contains additionally the part name plus a dot as prefix. The restriction of no further
///       nested layers could be lifted if there is only a \em single nested layer (the selector
///       would still be unambiguous then) by checking that the longest common prefix does not
///       contain a dot (and adapting the YA expansion check).
///
/// \param image_api            The image API used to create the color space.
/// \param input                The image input. The method seeks to the returned subimage.
/// \param selector             The selector (can be \c NULL).
/// \param[out] subimage        The index of the subimage.
/// \param[out] resolution_x    The resolution of the subimage in x-direction.
/// \param[out] resolution_y    The resolution of the subimage in y-direction.
/// \param[out] resolution_z    The resolution of the subimage in z-direction.
/// \param[out] pixel_type      The pixel type of the subimage.
/// \param[out] color_space     The color space of the subimage.
/// \param[out] legacy_gamma    The legacy gamma value of the subimage.
/// \param[out] channel_names   The channel names (for layers: after stripping the selector prefix).
/// \param[out] channel_start   The first channel index to import.
/// \param[out] channel_end     The last channel index+1 to import.
/// \return                     Success or failure.
bool compute_properties(
    mi::neuraylib::IImage_api* image_api,
    OIIO::ImageInput* input,
    const char* selector,
    mi::Uint32& subimage,
    mi::Uint32& resolution_x,
    mi::Uint32& resolution_y,
    mi::Uint32& resolution_z,
    IMAGE::Pixel_type& pixel_type,
    mi::base::Handle<const mi::neuraylib::IColor_space>& color_space,
    mi::Float32& legacy_gamma,
    std::vector<std::string>& channel_names,
    mi::Sint32& channel_start,
    mi::Sint32& channel_end);

/// Returns an OIIO color space indentification string for the given gamma value.
///
/// Returns "linear" for 1.0, "sRGB" for 2.2, "GammaX.Y" for other positive values X.Y, and the
/// empty string on errors (zero or negative values).
std::string get_oiio_colorspace( float gamma);

/// Returns an OIIO color-space identification string for the given color space.
///
/// Returns the empty string if the color space cannot be represented by a supported OIIO name.
std::string get_oiio_colorspace(
    mi::neuraylib::IImage_api* image_api, const mi::neuraylib::IColor_space* color_space);

/// Converts the value of the debug option \p key into a boolean value.
///
/// Does not change the value of \p value if there is no option for \p key set, or if the conversion
/// via operator>> fails.
///
/// Returns \c true in case of success (including \p key not existing), \c false otherwise.
bool option_to_flag(
    mi::neuraylib::IDebug_configuration* debug_configuration, const char* key, bool& value);

} // namespace MI_OIIO

} // namespace MI

#endif // SHADERS_PLUGIN_OPENIMAGEIO_OPENIMAGEIO_UTILITIES_H
