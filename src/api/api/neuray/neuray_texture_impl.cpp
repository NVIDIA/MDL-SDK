/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Source for the ITexture implementation.
 **/

#include "pch.h"

#include "neuray_texture_impl.h"
#include "neuray_transaction_impl.h"

#include <mi/base/handle.h>
#include <mi/neuraylib/iimage.h>

#include <io/scene/dbimage/i_dbimage.h>
#include <io/scene/texture/i_texture.h>
#include <io/scene/scene/i_scene_journal_types.h>


namespace MI {

namespace NEURAY {

mi_static_assert(
    (int) mi::neuraylib::TEXTURE_NO_COMPRESSION     == (int) TEXTURE::TEXTURE_NO_COMPRESSION);
mi_static_assert(
    (int) mi::neuraylib::TEXTURE_MEDIUM_COMPRESSION == (int) TEXTURE::TEXTURE_MEDIUM_COMPRESSION);
mi_static_assert(
    (int) mi::neuraylib::TEXTURE_HIGH_COMPRESSION   == (int) TEXTURE::TEXTURE_HIGH_COMPRESSION);

DB::Element_base* Texture_impl::create_db_element(
    mi::neuraylib::ITransaction* transaction,
    mi::Uint32 argc,
    const mi::base::IInterface* argv[])
{
    if( !transaction)
        return nullptr;
    if( argc != 0)
        return nullptr;
    return new TEXTURE::Texture;
}

mi::base::IInterface* Texture_impl::create_api_class(
    mi::neuraylib::ITransaction* transaction,
    mi::Uint32 argc,
    const mi::base::IInterface* argv[])
{
    if( !transaction)
        return nullptr;
    if( argc != 0)
        return nullptr;
    return (new Texture_impl())->cast_to_major();
}

mi::neuraylib::Element_type Texture_impl::get_element_type() const
{
    return mi::neuraylib::ELEMENT_TYPE_TEXTURE;
}

mi::Sint32 Texture_impl::set_image( const char* name)
{
    if( !name)
        return -1;

    DB::Transaction* db_transaction = get_db_transaction();
    DB::Tag tag = db_transaction->name_to_tag( name);
    if( !tag)
        return -2;

    if( !can_reference_tag( tag))
        return -3;

    if( db_transaction->get_class_id( tag) != DBIMAGE::ID_IMAGE)
        return -4;

    get_db_element()->set_image( tag);
    add_journal_flag( SCENE::JOURNAL_CHANGE_SHADER_ATTRIBUTE);
    return 0;
}

const char* Texture_impl::get_image() const
{
    DB::Tag tag = get_db_element()->get_image();
    return get_db_transaction()->tag_to_name( tag);
}

mi::Sint32 Texture_impl::set_volume( const char* name)
{
    if( !name)
        return -1;

    DB::Transaction* db_transaction = get_db_transaction();
    const DB::Tag tag = db_transaction->name_to_tag( name);
    if( !tag)
        return -2;

    if( !can_reference_tag( tag))
        return -3;


    get_db_element()->set_volume_data( tag);
    add_journal_flag( SCENE::JOURNAL_CHANGE_SHADER_ATTRIBUTE);
    return 0;
}

const char* Texture_impl::get_volume() const
{
    const DB::Tag tag = get_db_element()->get_volume_data();
    return get_db_transaction()->tag_to_name( tag);
}

mi::Sint32 Texture_impl::set_color_space( const mi::neuraylib::IColor_space* color_space)
{
    if( !color_space)
        return -1;

    get_db_element()->set_color_space(
        TEXTURE::Color_space::create_from_interface( color_space).value());
    add_journal_flag( SCENE::JOURNAL_CHANGE_FIELD);
    add_journal_flag( SCENE::JOURNAL_CHANGE_SHADER_ATTRIBUTE);
    return 0;
}

const mi::neuraylib::IColor_space* Texture_impl::get_color_space() const
{
    return get_db_element()->get_color_space().create_interface();
}

const mi::neuraylib::IColor_space* Texture_impl::get_effective_color_space(
    mi::Size frame_id, mi::Size uvtile_id) const
{
    return get_db_element()->get_effective_color_space(
        get_db_transaction(), frame_id, uvtile_id).create_interface();
}

const char* Texture_impl::get_selector() const
{
    DB::Transaction* db_transaction = get_db_transaction();
    std::string result = get_db_element()->get_selector( db_transaction);
    return !result.empty() ? m_string_cache.add( result) : nullptr;
}

void Texture_impl::set_compression( mi::neuraylib::Texture_compression compression)
{
    get_db_element()->set_compression( static_cast<TEXTURE::Texture_compression>( compression));
    add_journal_flag( SCENE::JOURNAL_CHANGE_FIELD);
    add_journal_flag( SCENE::JOURNAL_CHANGE_SHADER_ATTRIBUTE);
}

mi::neuraylib::Texture_compression Texture_impl::get_compression() const
{
    return static_cast<mi::neuraylib::Texture_compression>( get_db_element()->get_compression());
}

void Texture_impl::deprecated_set_gamma( Float32 gamma)
{
    get_db_element()->set_color_space( TEXTURE::Color_space::create_from_gamma( gamma));
    add_journal_flag( SCENE::JOURNAL_CHANGE_FIELD);
    add_journal_flag( SCENE::JOURNAL_CHANGE_SHADER_ATTRIBUTE);
}

Float32 Texture_impl::deprecated_get_gamma() const
{
    return get_db_element()->get_color_space().project_to_gamma();
}

Float32 Texture_impl::deprecated_get_effective_gamma( mi::Size frame_id, mi::Size uvtile_id) const
{
    return get_db_element()->get_effective_color_space(
        get_db_transaction(), frame_id, uvtile_id).project_to_gamma();
}

} // namespace NEURAY

} // namespace MI

