/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef IO_IMAGE_DDS_DDS_SURFACE_H
#define IO_IMAGE_DDS_DDS_SURFACE_H

#include <mi/base/types.h>

#include <cassert>
#include <cstring>
#include <vector>

namespace MI {

namespace DDS {

/// A surface (in DDS terms) in comparable to a canvas/miplevel in neuray terms.
class Surface
{
public:

    /// Creates an invalid surface (exists only because required(?) for std::vector).
    Surface() : m_width( 0), m_height( 0), m_depth( 0) { assert( false); }

    /// Creates a surface with given pixel data.
    ///
    /// \param w            width of the surface
    /// \param h            height of the surface
    /// \param d            depth of the surface
    /// \param pixel_size   size of the pixel data
    /// \param pixels       the pixel data of the surface (will be copied if not \c nullptr)
    Surface(
        mi::Uint32 w,
        mi::Uint32 h,
        mi::Uint32 d,
        mi::Size pixel_size,
        const mi::Uint8* pixels)
    {
        assert( w > 0);
        assert( h > 0);
        assert( d > 0);
        assert( pixel_size > 0);

        m_width  = w;
        m_height = h;
        m_depth  = d;
        m_pixels.resize( pixel_size);
        if( pixels)
            memcpy( m_pixels.data(), pixels, pixel_size);
    }

    /// Destroys the surface.
    ///
    /// The surface is in the same state as after default construction.
    void clear()
    {
        m_width  = 0;
        m_height = 0;
        m_depth  = 0;
        m_pixels.clear();
    }

    /// Returns the pixels (read-only).
    const mi::Uint8* get_pixels() const { return m_pixels.data(); }

    /// Returns the pixels (mutable).
    mi::Uint8* get_pixels() { return m_pixels.data(); }

    /// Returns the width of the surface.
    mi::Uint32 get_width() const { return m_width; }

    /// Returns the height of the surface.
    mi::Uint32 get_height() const { return m_height; }

    /// Returns the depth of the surface.
    mi::Uint32 get_depth() const { return m_depth; }

    /// Returns the size of the pixel data of the surface (possibly compressed).
    mi::Size get_size() const { return m_pixels.size(); }

    /// Returns the number of elements of the surface (i.e. width * height * depth).
    mi::Size get_num_elements() const { return mi::Size( m_width) * m_height * m_depth; }

private:
    /// Width of the surface
    mi::Uint32 m_width;
    /// Height of the surface
    mi::Uint32 m_height;
    /// Depth of the surface
    mi::Uint32 m_depth;
    /// The pixels of the surface
    std::vector<mi::Uint8> m_pixels;
};

} // namespace DDS

} // namespace MI

#endif // IO_IMAGE_DDS_DDS_SURFACE_H
