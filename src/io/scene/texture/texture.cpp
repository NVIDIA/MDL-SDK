/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief Handles the DB element Texture.

#include "pch.h"

#include "i_texture.h"

#include <mi/base/handle.h>
#include <mi/mdl/mdl_generated_code.h>
#include <mi/neuraylib/icanvas.h>
#include <mi/neuraylib/ireader.h>

#include <base/data/db/i_db_access.h>
#include <base/data/db/i_db_transaction.h>
#include <base/data/serial/i_serializer.h>
#include <base/lib/log/i_log_stream.h>
#include <base/system/main/access_module.h>
#include <io/image/image/i_image.h>
#include <io/image/image/image_color_space_impl.h>
#include <io/scene/dbimage/i_dbimage.h>
#include <io/image/image/i_image_mipmap.h>
#include <io/scene/scene/i_scene_journal_types.h>
#include <io/scene/mdl_elements/mdl_elements_detail.h>
#include <io/scene/mdl_elements/i_mdl_elements_value.h> // Resource_mode


namespace MI {

namespace TEXTURE {

namespace {

Color_space create_color_space( const IMAGE::Color_space_definition& definition)
{
    Color_space result;
    result.origin_identifier.clear();
    result.red_primary            = definition.primaries.red;
    result.green_primary          = definition.primaries.green;
    result.blue_primary           = definition.primaries.blue;
    result.white_point            = definition.white_point;
    result.gamma                  = definition.gamma;
    result.linear_bias            = definition.linear_bias;
    result.adaptation_white_point = definition.adaptation_white_point;
    if( definition.origin_identifier)
        result.origin_identifier = definition.origin_identifier;
    return result;
}

Color_space create_color_space( const char* origin_identifier)
{
    const IMAGE::Color_space_definition* definition
        = IMAGE::get_color_space_definition( origin_identifier);
    MI_ASSERT( definition);
    return create_color_space( *definition);
}

} // anonymous namespace

Color_space Color_space::create_lin_rec709()
{
    return TEXTURE::create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LIN_REC709);
}

Color_space Color_space::create_srgb_rec709()
{
    return TEXTURE::create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_SRGB_REC709);
}

Color_space Color_space::create_g22_rec709()
{
    return TEXTURE::create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_G22_REC709);
}

Color_space Color_space::create_data()
{
    return TEXTURE::create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_DATA);
}

Color_space Color_space::create_metadata()
{
    return TEXTURE::create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_METADATA);
}

Color_space Color_space::create_legacy()
{
    return TEXTURE::create_color_space( IMAGE::COLOR_SPACE_ORIGIN_IDENTIFIER_LEGACY);
}

Color_space Color_space::create_from_gamma( mi::Float32 gamma)
{
    return TEXTURE::create_color_space( IMAGE::get_color_space_definition( gamma));
}

mi::neuraylib::IColor_space* Color_space::create_interface() const
{
    return IMAGE::create_color_space(
        red_primary,
        green_primary,
        blue_primary,
        white_point,
        gamma,
        linear_bias,
        adaptation_white_point,
        origin_identifier.empty() ? nullptr : origin_identifier.c_str());
}

mi::Float32 Color_space::project_to_gamma() const
{
    return IMAGE::project_to_gamma( gamma, linear_bias);
}

Texture::Texture()
  : m_color_space( Color_space::create_metadata()),
    m_compression{ TEXTURE_NO_COMPRESSION}
{
}

void Texture::set_image( DB::Tag image)
{
    m_image = image;
    m_volume_data = DB::Tag();
}

DB::Tag Texture::get_image() const
{
    return m_image;
}

void Texture::set_volume_data( DB::Tag vol)
{
    m_volume_data = vol;
    m_image = DB::Tag();
}

DB::Tag Texture::get_volume_data() const
{
    return m_volume_data;
}

void Texture::set_color_space( const Color_space& color_space)
{
    m_color_space = color_space;
}

const Color_space& Texture::get_color_space() const
{
    return m_color_space;
}

Color_space Texture::get_effective_color_space(
    DB::Transaction* transaction, mi::Size frame_id, mi::Size uvtile_id) const
{
    if( !m_image)
        return m_color_space;

    if( !m_color_space.is_legacy() && !m_color_space.is_metadata())
        return m_color_space;

    DB::Access<DBIMAGE::Image> image( m_image, transaction);
    if( !image)
        return m_color_space;

    if( m_color_space.is_legacy())
        return Color_space::create_from_gamma(
            image->get_legacy_gamma( transaction, frame_id, uvtile_id));

    mi::base::Handle<const IMAGE::IMipmap> mipmap(
        image->get_mipmap( transaction, frame_id, uvtile_id));
    if( !mipmap)
        return m_color_space;

    mi::base::Handle<const mi::neuraylib::ICanvas> canvas( mipmap->get_level( 0));
    mi::base::Handle<const mi::neuraylib::IColor_space> color_space(
        canvas->get_color_space());
    return Color_space::create_from_interface( color_space.get()).value_or( m_color_space);
}

void Texture::set_compression( Texture_compression compression)
{
    m_compression = compression;
}

Texture_compression Texture::get_compression() const
{
    return m_compression;
}


std::string Texture::get_selector( DB::Transaction* transaction) const
{
    if( m_image && transaction->get_class_id( m_image) == DBIMAGE::ID_IMAGE) {
        DB::Access<DBIMAGE::Image> image( m_image, transaction);
        return image->get_selector();
    } else
        return {};
}

const SERIAL::Serializable* Texture::serialize( SERIAL::Serializer* serializer) const
{
    Scene_element_base::serialize( serializer);

    serializer->write( m_image);
    serializer->write( m_volume_data);
    TEXTURE::write( serializer, m_color_space);
    serializer->write( static_cast<Uint>( m_compression));
    return this + 1;
}

SERIAL::Serializable *Texture::deserialize( SERIAL::Deserializer* deserializer)
{
    Scene_element_base::deserialize( deserializer);

    deserializer->read( &m_image);
    deserializer->read( &m_volume_data);
    TEXTURE::read( deserializer, &m_color_space);
    Uint value;
    deserializer->read( &value);
    m_compression = static_cast<Texture_compression>( value);
    return this + 1;
}

void Texture::dump() const
{
    LOG::MESSAGE::Info log{M_SCENE, LOG::Mod_log::C_DATABASE};

    if( m_volume_data)
        log << "Volume: tag " << m_volume_data.get_uint() << std::endl;
    else
        log << "Image: tag " << m_image.get_uint() << std::endl;
    log << "Color_space: " << m_color_space.dump() << "\n"
           "Compression: " << m_compression << std::endl;
}

size_t Texture::get_size() const
{
    return sizeof( *this)
        + SCENE::Scene_element<Texture, ID_TEXTURE>::get_size()
            - sizeof( SCENE::Scene_element<Texture, ID_TEXTURE>)
        + dynamic_memory_consumption( m_color_space);
}

DB::Journal_type Texture::get_journal_flags() const
{
    return DB::Journal_type(
        SCENE::JOURNAL_CHANGE_FIELD.get_type() |
        SCENE::JOURNAL_CHANGE_SHADER_ATTRIBUTE.get_type());
}

Uint Texture::bundle( DB::Tag* results, Uint size) const
{
    if( (!m_image && !m_volume_data) || size == 0)
        return 0;

    *results = m_image ? m_image : m_volume_data;
    return 1;
}

void Texture::get_scene_element_references( DB::Tag_set* result) const
{
    if( m_image)
        result->insert( m_image);
    if( m_volume_data)
        result->insert( m_volume_data);
}

DB::Tag load_mdl_texture(
    DB::Transaction* transaction,
    DBIMAGE::Image_set* image_set,
    MDL::Resource_mode mode,
    const mi::base::Uuid& impl_hash,
    bool shared_proxy,
    const Color_space& color_space,
    mi::Sint32& result)
{
    ASSERT( M_BSDF_MEASUREMENT, mode != MDL::NOT_RESOLVED);

    if( !image_set) {
        result = -1;
        return {};
    }

    mi::Size n = image_set->get_length();
    if( n == 0) {
        result = -1;
        return {};
    }

    for( mi::Size f = 0; f < n; ++f)
        if( image_set->get_frame_length( f) == 0) {
            result = -1;
            return {};
        }

    std::string identifier;
    bool is_animated_or_uvtile = image_set->is_animated() || image_set->is_uvtile();
    const std::string& resolved_filename = image_set->get_resolved_filename( 0, 0);
    const std::string& mdl_file_path = image_set->get_mdl_file_path();
    if( !resolved_filename.empty() && !is_animated_or_uvtile) {
        identifier = resolved_filename;
    } else if( image_set->is_mdl_container() && !is_animated_or_uvtile) {
        identifier = image_set->get_container_filename() + std::string( "_")
            + image_set->get_container_membername( 0, 0);
    } else if( !mdl_file_path.empty()) {
        identifier = "mfp_" + mdl_file_path;
    } else {
        identifier = "without_name";
        // Never share the proxy for memory-based resources.
        shared_proxy = false;
    }

    std::string color_space_name = color_space.get_db_name_component();
    const char* selector = image_set->get_selector();
    if( !selector)
        selector = "";

    // Avoid false sharing between different resource modes.
    bool not_loaded = mode == MDL::NOT_LOADED;
    const mi::base::Uuid invalid_hash{0,0,0,0};
    const mi::base::Uuid& effective_impl_hash = not_loaded ? invalid_hash : impl_hash;
    const char* mode_suffix = not_loaded ? "_nl" : "";

    std::string db_texture_name = shared_proxy ? "MI_default_" : "";
    db_texture_name += "texture_" + identifier
        + "_" + color_space_name
        + "_" + selector
        + mode_suffix;
    if( !shared_proxy)
        db_texture_name
            = MDL::DETAIL::generate_unique_db_name( transaction, db_texture_name.c_str());

    DB::Tag texture_tag = transaction->name_to_tag( db_texture_name.c_str());
    if( texture_tag) {
        result = 0;
        return texture_tag;
    }

    const DB::Privacy_level privacy_level = transaction->get_scope()->get_level();

    std::string db_image_name = shared_proxy ? "MI_default_" : "";
    db_image_name += "image_" + identifier
        + "_" + selector
        + mode_suffix;
    if( !shared_proxy)
        db_image_name = MDL::DETAIL::generate_unique_db_name( transaction, db_image_name.c_str());

    DB::Tag image_tag = transaction->name_to_tag( db_image_name.c_str());
    if( !image_tag) {
        auto image = std::make_unique<DBIMAGE::Image>();
        result = image->reset_image_set( transaction, image_set, mode, effective_impl_hash);
        if( result != 0)
            return {};
        image_tag = transaction->store_for_reference_counting(
            image.release(), db_image_name.c_str(), privacy_level);
    }

    auto texture = std::make_unique<TEXTURE::Texture>();
    texture->set_image( image_tag);
    texture->set_color_space( color_space);
    texture_tag = transaction->store_for_reference_counting(
        texture.release(), db_texture_name.c_str(), privacy_level);

    result = 0;
    return texture_tag;
}

} // namespace TEXTURE

} // namespace MI

