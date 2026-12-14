/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef IO_IMAGE_DDS_DDS_TEXTURE_H
#define IO_IMAGE_DDS_DDS_TEXTURE_H

#include "dds_surface.h"

#include <mi/base/types.h>

#include <cassert>
#include <vector>

namespace MI {

namespace DDS {

/// A texture (in DDS terms) in comparable to a mipmap in neuray terms.
class Texture
{
public:
    /// Creates an (invalid) texture with no surfaces.
    ///
    /// A texture becomes valid by adding at least one surface.
    Texture() { }

    /// Destroys the texture.
    ///
    /// The texture is in the same state as after default construction.
    void clear() { m_surfaces.clear(); }

    /// Returns a surface (const).
    ///
    /// \param level   The requested surface.
    /// \return        The surface of level \p level.
    const Surface& get_surface( mi::Size level) const
    {
        assert( level < m_surfaces.size());
        return m_surfaces[level];
    }

    /// Returns a surface (mutable).
    ///
    /// \param level   The requested surface.
    /// \return        The surface of level \p level.
    Surface& get_surface( mi::Size level)
    {
        assert( level < m_surfaces.size());
        return m_surfaces[level];
    }

    /// Adds a surface.
    ///
    /// \param surface   Adds a copy of this surface as last miplevel.
    void add_surface( const Surface& surface) { m_surfaces.push_back( surface); }

    /// Returns the number of surfaces.
    mi::Size get_num_surfaces() const { return m_surfaces.size(); }

private:

    /// The surfaces of this mipmap.
    std::vector<Surface> m_surfaces;
};

} // namespace DDS

} // namespace MI

#endif
