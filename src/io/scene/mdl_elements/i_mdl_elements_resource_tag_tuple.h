/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef IO_SCENE_MDL_ELEMENTS_I_MDL_ELEMENTS_RESOURCE_TAG_TUPLE_H
#define IO_SCENE_MDL_ELEMENTS_I_MDL_ELEMENTS_RESOURCE_TAG_TUPLE_H

#include <string>
#include <vector>

#include <mi/mdl/mdl_generated_code.h>
#include <base/data/db/i_db_tag.h>
#include <base/data/serial/i_serializer.h>
#include <io/scene/texture/i_texture_color_space.h>

#include "i_mdl_elements_type.h"

namespace MI {

namespace SERIAL { class Serializer; class Deserializer; }

namespace MDL {

/// An entry in the resource vector, mapping accessible resources to a tag.
class Resource_tag_tuple
{
public:
    /// Default constructor.
    Resource_tag_tuple()
      : m_kind( IType::TK_TEXTURE),
        m_core_kind( mi::mdl::Resource_tag_tuple::RK_BAD),
        m_tex_shape( IType_texture::TS_2D)
    { }

    /// Constructor from mi::mdl::Resource_tag_tuple.
    explicit Resource_tag_tuple( const mi::mdl::Resource_tag_tuple& t);

    /// Constructor from mi::mdl::Resource_tag_tuple with an explicit internal type kind.
    Resource_tag_tuple( IType::Kind kind, const mi::mdl::Resource_tag_tuple& t);

    IType::Kind                       m_kind;            ///< The internal type kind.
    mi::mdl::Resource_tag_tuple::Kind m_core_kind;       ///< The core resource kind.
    std::string                       m_mdl_file_path;   ///< The MDL file path.
    IType_texture::Shape              m_tex_shape;       ///< The texture shape.
    /// The texture color space. Only applicable if \c m_core_kind is \c RK_TEXTURE.
    TEXTURE::Color_space              m_tex_color_space;
    std::string                       m_tex_selector;    ///< The texture selector.
    DB::Tag                           m_tag;             ///< The assigned tag.
};

inline void write( SERIAL::Serializer* serializer, const Resource_tag_tuple& r)
{
   SERIAL::write_enum( serializer, r.m_kind);
   SERIAL::write_enum( serializer, r.m_core_kind);
   SERIAL::write( serializer, r.m_mdl_file_path);
   SERIAL::write_enum( serializer, r.m_tex_shape);
   TEXTURE::write( serializer, r.m_tex_color_space);
   SERIAL::write( serializer, r.m_tex_selector);
   SERIAL::write( serializer, r.m_tag);
}

inline void read( SERIAL::Deserializer* deserializer, Resource_tag_tuple* r)
{
   SERIAL::read_enum( deserializer, &r->m_kind);
   SERIAL::read_enum( deserializer, &r->m_core_kind);
   SERIAL::read( deserializer, &r->m_mdl_file_path);
   SERIAL::read_enum( deserializer, &r->m_tex_shape);
   TEXTURE::read( deserializer, &r->m_tex_color_space);
   SERIAL::read( deserializer, &r->m_tex_selector);
   SERIAL::read( deserializer, &r->m_tag);
}

// See base/lib/mem/i_mem_consumption.h
inline bool has_dynamic_memory_consumption( const Resource_tag_tuple&) { return true; }
inline size_t dynamic_memory_consumption( const Resource_tag_tuple& r)
{
    return dynamic_memory_consumption( r.m_mdl_file_path)
         + dynamic_memory_consumption( r.m_tex_selector)
         + dynamic_memory_consumption( r.m_tex_color_space);
}

} // namespace MDL

} // namespace MI

#endif // IO_SCENE_MDL_ELEMENTS_I_MDL_ELEMENTS_RESOURCE_TAG_TUPLE_H
