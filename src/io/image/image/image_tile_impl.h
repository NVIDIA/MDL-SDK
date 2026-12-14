/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef IO_IMAGE_IMAGE_IMAGE_TILE_IMPL_H
#define IO_IMAGE_IMAGE_IMAGE_TILE_IMPL_H

#include <mi/neuraylib/itile.h>
#include <mi/base/interface_implement.h>

#include "i_image_utilities.h"

#include <boost/core/noncopyable.hpp>

#include <vector>


namespace MI {

namespace IMAGE {

mi::neuraylib::ITile* create_tile( Pixel_type pixel_type, mi::Uint32 width, mi::Uint32 height);

mi::neuraylib::ITile* copy_tile( const mi::neuraylib::ITile* other);

/// IMAGE::ITile is an interface derived from mi::neuraylib::ITile.
///
/// It adds one single method to compute the memory usage of the tile. Always use the public
/// interface, unless you really need this special method.
class ITile : public
    mi::base::Interface_declare<0x61d64832,0x4b8b,0x4c39,0xbd,0x79,0x4f,0x46,0x9a,0x50,0x56,0x03,
                                mi::neuraylib::ITile>
{
public:
    /// Returns the memory used by this element in bytes, including all substructures.
    ///
    /// Used to implement DB::Element_base::get_size() for DBIMAGE::Image.
    virtual mi::Size get_size() const = 0;
};

/// A simple implementation of the ITile interface.
///
class Tile_impl : public mi::base::Interface_implement<ITile>
{
public:
    /// Constructor.
    ///
    /// Creates a tile of the given dimensions and type.
    Tile_impl( mi::Uint32 width, mi::Uint32 height, Pixel_type pixel_type);

    /// Constructor.
    ///
    /// Creates a copy of another tile.
    Tile_impl( const mi::neuraylib::ITile* other);

    // methods of mi::neuraylib::ITile

    void set_pixel( mi::Uint32 x_offset, mi::Uint32 y_offset, const mi::Float32* floats);

    void get_pixel( mi::Uint32 x_offset, mi::Uint32 y_offset, mi::Float32* floats) const;

    const char* get_type() const;

    mi::Uint32 get_resolution_x() const { return m_width; }

    mi::Uint32 get_resolution_y() const { return m_height; }

    const void* get_data() const { return m_data.data(); }

    void* get_data() { return m_data.data(); }

    // own methods

    /// Returns the memory used by this element in bytes, including all substructures.
    ///
    /// Used to implement DB::Element_base::get_size() for DBIMAGE::Image.
    mi::Size get_size() const;

    /// Reallocates this tile if necessary.
    void reset( mi::Uint32 width, mi::Uint32 height, Pixel_type pixel_type);

private:
    /// Width of the tile
    mi::Uint32 m_width;
    /// Height of the tile
    mi::Uint32 m_height;
    /// Pixel type
    Pixel_type m_type;
    /// The data of this tile
    std::vector<char> m_data;

    template <Pixel_type PT>
    void set_pixel( mi::Uint32 x_offset, mi::Uint32 y_offset, const mi::Float32* floats);

    template <Pixel_type PT>
    void get_pixel( mi::Uint32 x_offset, mi::Uint32 y_offset, mi::Float32* floats) const;

    template <Pixel_type PT>
    auto* get_position( mi::Uint32 x_offset, mi::Uint32 y_offset);

    template <Pixel_type PT>
    auto* get_position( mi::Uint32 x_offset, mi::Uint32 y_offset) const;
};

} // namespace IMAGE

} // namespace MI

#endif // MI_IO_IMAGE_IMAGE_IMAGE_TILE_IMPL_H
