/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the ITexture implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_TEXTURE_IMPL_H
#define API_API_NEURAY_NEURAY_TEXTURE_IMPL_H

#include <mi/neuraylib/itexture.h>

#include <string>

#include <base/data/idata/i_idata_string_cache.h>

#include "neuray_db_element_impl.h"
#include "neuray_attribute_set_impl.h"

namespace MI {

namespace TEXTURE { class Texture; }

namespace NEURAY {

class Texture_impl
  : public Attribute_set_impl<Db_element_impl<mi::neuraylib::ITexture, TEXTURE::Texture> >
{
public:

    static DB::Element_base* create_db_element(
        mi::neuraylib::ITransaction* transaction,
        mi::Uint32 argc,
        const mi::base::IInterface* argv[]);

    static mi::base::IInterface* create_api_class(
        mi::neuraylib::ITransaction* transaction,
        mi::Uint32 argc,
        const mi::base::IInterface* argv[]);

    // public API methods

    mi::neuraylib::Element_type get_element_type() const;

    mi::Sint32 set_image( const char* name);

    const char* get_image() const;

    mi::Sint32 set_volume( const char* name);

    const char* get_volume() const;

    mi::Sint32 set_color_space( const mi::neuraylib::IColor_space* color_space);

    const mi::neuraylib::IColor_space* get_color_space() const;

    const mi::neuraylib::IColor_space* get_effective_color_space(
        mi::Size frame_id, mi::Size uvtile_id) const;

    const char* get_selector() const;

    void set_compression( mi::neuraylib::Texture_compression compression);

    mi::neuraylib::Texture_compression get_compression() const;

    void deprecated_set_gamma( Float32 gamma);

    Float32 deprecated_get_gamma() const;

    Float32 deprecated_get_effective_gamma( mi::Size frame_id, mi::Size uvtile_id) const;

private:

    mutable IDATA::String_cache m_string_cache;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_TEXTURE_IMPL_H
