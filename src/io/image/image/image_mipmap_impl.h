/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef IO_IMAGE_IMAGE_IMAGE_MIPMAP_IMPL_H
#define IO_IMAGE_IMAGE_IMAGE_MIPMAP_IMPL_H

#include "i_image_mipmap.h"

#include <mi/base/handle.h>
#include <mi/base/interface_implement.h>
#include <mi/base/lock.h>

#include "i_image_utilities.h"

#include <string>
#include <vector>
#include <boost/core/noncopyable.hpp>

namespace mi { namespace neuraylib { class IColor_space; class IReader; } }

namespace MI {

namespace IMAGE {

/// A simple implementation of the IMipmap interface.
///
/// The canvas is either file-based (constructed from a file name), or container-based (constructed
/// from a reader and container file/member name), or memory-based (constructed from parameters like
/// pixel type, width, height, etc., or from a given canvas or reader). File-based or
/// container-based mipmaps load the tile data of the base level lazily when needed. Memory-based
/// mipmaps create all tiles for the base level right in the constructor.
///
/// Construction for higher-level mipmaps is done lazily, but when a certain level is requested
/// all tiles of it are computed (and hence all tiles from the previous level are needed).
///
/// File-based or container-based mipmaps could flush unused tiles if memory gets tight (not yet
/// implemented).
class Mipmap_impl
  : public mi::base::Interface_implement<IMipmap>,
    public boost::noncopyable
{
public:
    /// Default constructor.
    ///
    /// Creates a dummy mipmap (1x1 pink pixel)
    Mipmap_impl();

    /// Constructor.
    ///
    /// Creates a memory-based mipmap with given pixel type, width, height, layers, and color space
    /// of the base level.
    ///
    /// \param pixel_type         The desired pixel type.
    /// \param width              The desired width.
    /// \param height             The desired height.
    /// \param layers             The desired number of layers (depth).
    /// \param is_cubemap         Flag that indicates whether this mipmap represents a cubemap.
    /// \param color_space        The desired color space. A null pointer selects the default color
    ///                           space for the pixel type.
    Mipmap_impl(
        Pixel_type pixel_type,
        mi::Uint32 width,
        mi::Uint32 height,
        mi::Uint32 layers,
        bool is_cubemap,
        const mi::neuraylib::IColor_space* color_space);

    /// Constructor.
    ///
    /// Creates a file-based mipmap that represents the given file on disk.
    ///
    /// \param filename           The file that shall be represented by this mipmap.
    /// \param selector           The selector, or \c nullptr.
    /// \param only_first_level   Indicates whether only the first (or all) miplevels should be
    ///                           read from the file.
    /// \param errors[out]        An optional pointer to an #mi::Sint32 to which an error code will
    ///                           be written. The error codes have the following meaning:
    ///                           -   0: Success.
    ///                           -  -3: No image plugin found to handle the file.
    ///                           -  -5: Failure to open the file.
    ///                           -  -7: The image plugin failed to import the file.
    ///                           - -10: Failure to apply the given selector.
    Mipmap_impl(
        File_based,
        const std::string& filename,
        const char* selector,
        bool only_first_level,
        mi::Sint32* errors = nullptr);

    /// Constructor.
    ///
    /// Creates an container-based mipmap obtained from a reader.
    ///
    /// \param reader             The reader to be used to obtain the mipmap. Needs to support
    ///                           absolute access.
    /// \param container_filename The resolved filename of the container itself.
    /// \param member_filename    The relative filename of the mipmap in the container.
    /// \param selector           The selector, or \c nullptr.
    /// \param only_first_level   Indicates whether only the first (or all) miplevels should be
    ///                           read from the reader.
    /// \param errors[out]        An optional pointer to an #mi::Sint32 to which an error code will
    ///                           be written. The error codes have the following meaning:
    ///                           -   0: Success.
    ///                           -  -1: Invalid reader.
    ///                           -  -3: No image plugin found to handle the data.
    ///                           -  -6: The reader does not support absolute access.
    ///                           -  -7: The image plugin failed to import the data.
    ///                           - -10: Failure to apply the given selector.
    Mipmap_impl(
        Container_based,
        mi::neuraylib::IReader* reader,
        const std::string& container_filename,
        const std::string& member_filename,
        const char* selector,
        bool only_first_level,
        mi::Sint32* errors = nullptr);

    /// Constructor.
    ///
    /// Creates a memory-based mipmap obtained from a reader.
    ///
    /// \param reader             The reader to be used to obtain the mipmap. Needs to support
    ///                           absolute access.
    /// \param image_format       The image format of the buffer.
    /// \param selector           The selector, or \c nullptr.
    /// \param mdl_file_path      The resolved MDL file path (to be used for log messages only),
    ///                           or \c nullptr in other contexts.
    /// \param only_first_level   Indicates whether only the first (or all) miplevels should be
    ///                           read from the reader.
    /// \param errors[out]        An optional pointer to an #mi::Sint32 to which an error code will
    ///                           be written. The error codes have the following meaning:
    ///                           -   0: Success.
    ///                           -  -1: Invalid reader.
    ///                           -  -3: No image plugin found to handle the data.
    ///                           -  -6: The reader does not support absolute access.
    ///                           -  -7: The image plugin failed to import the data.
    ///                           - -10: Failure to apply the given selector.
    Mipmap_impl(
        Memory_based,
        mi::neuraylib::IReader* reader,
        const char* image_format,
        const char* selector,
        const char* mdl_file_path,
        bool only_first_level,
        mi::Sint32* errors = nullptr);

    /// Constructor.
    ///
    /// Creates a memory-based mipmap with given canvases, starting from the base level.
    ///
    /// Note that the canvases are not copied, but shared. See Image_module::clone_canvas() if
    /// sharing is not desired.
    ///
    /// \param canvases       The array of canvases to create the mipmap from, starting with the
    ///                       base level.
    /// \param is_cubemap     Flag that indicates whether this mipmap represents a cubemap.
    /// \param legacy_gamma   The legacy gamma value of the base image.
    Mipmap_impl(
        std::vector<mi::base::Handle<mi::neuraylib::ICanvas> >& canvases,
        bool is_cubemap,
        mi::Float32 legacy_gamma);

    // methods of mi::neuraylib::IMipmap

    mi::Uint32 get_nlevels() const;

    const mi::neuraylib::ICanvas* get_level( mi::Uint32 level) const;

    mi::neuraylib::ICanvas* get_level( mi::Uint32 level);

    bool get_is_cubemap() const { return m_is_cubemap; }

    mi::Float32 get_legacy_gamma() const { return m_legacy_gamma; }

    mi::Size get_size() const;

private:

    /// The number of miplevels of this mipmap.
    ///
    /// The number of miplevels is determined from the width and height of the base level. The last
    /// miplevel has width and height 1.
    mi::Uint32 m_nr_of_levels;

    /// The number of miplevels in the file (or provided during construction).
    ///
    /// Up to this level, miplevels will be loaded from file (or were provided during construction).
    /// Higher miplevels will be computed.
    mi::Uint32 m_nr_of_provided_levels;

    /// The lock that protects m_levels and m_last_created_level;
    mutable mi::base::Lock m_lock;

    /// The last miplevel that was already created.
    ///
    /// \note Any access needs to be protected by m_lock.
    mutable mi::Uint32 m_last_created_level;

    /// The array of miplevels.
    ///
    /// m_levels[0] is the base level, m_levels[m_nr_of_levels-1] is the last miplevel. Note that
    /// the actual construction of the miplevels is done lazily when necessary.
    ///
    /// \note Any access needs to be protected by m_lock.
    mutable std::vector<mi::base::Handle<mi::neuraylib::ICanvas> > m_levels;

    /// Flag for cubemaps.
    bool m_is_cubemap;

    /// Legacy gamma value of the base image.
    mi::Float32 m_legacy_gamma;
};

} // namespace IMAGE

} // namespace MI

#endif // MI_IO_IMAGE_IMAGE_IMAGE_MIPMAP_IMPL_H
