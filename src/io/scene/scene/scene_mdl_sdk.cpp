/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief Stubs for the MDL SDK library.

#include "pch.h"

#include <io/scene/scene/i_scene_mdl_sdk.h>
#include <io/scene/scene/i_scene_scene_element_base.h>

#include <base/data/dblight/dblight_database.h>
#include <base/data/serial/serial.h>
#include <base/system/main/module_registration.h>
#include <io/scene/bsdf_measurement/i_bsdf_measurement.h>
#include <io/scene/dbimage/i_dbimage.h>
#include <io/scene/lightprofile/i_lightprofile.h>
#include <io/scene/mdl_elements/i_mdl_elements_annotation_definition_proxy.h>
#include <io/scene/mdl_elements/i_mdl_elements_compiled_material.h>
#include <io/scene/mdl_elements/i_mdl_elements_function_call.h>
#include <io/scene/mdl_elements/i_mdl_elements_function_definition.h>
#include <io/scene/mdl_elements/i_mdl_elements_module.h>
#include <io/scene/texture/i_texture.h>

namespace MI {

namespace SCENE {

static SYSTEM::Module_registration<Scene_module> s_module( M_SCENE, "SCENE");

SYSTEM::Module_registration_entry* Scene_module::get_instance()
{
    return s_module.init_module( s_module.get_name());
}

std::string get_class_name( SERIAL::Class_id id)
{
    return "";
}

std::string Scene_element_base::get_class_name() const
{
    return SCENE::get_class_name( this->get_class_id());
}

void Scene_element_base::swap( Scene_element_base& other)
{
    std::swap( m_attributes, other.m_attributes);
}

size_t Scene_element_base::get_size() const
{
    return sizeof( *this)
        + DB::Element_base::get_size() - sizeof( DB::Element_base)
        + m_attributes.get_size() - sizeof( ATTR::Attribute_set);
}

const SERIAL::Serializable* Scene_element_base::serialize( SERIAL::Serializer* serializer) const
{
    m_attributes.serialize( serializer);
    return this + 1;
}

SERIAL::Serializable* Scene_element_base::deserialize( SERIAL::Deserializer* deserializer)
{
    m_attributes.deserialize( deserializer);
    return this + 1;
}

void Scene_element_base::get_references( DB::Tag_set* result) const
{
    get_attributes()->get_references( result);
    get_scene_element_references( result);
}

void Scene_module::register_db_elements( DB::Database* db)
{
    auto* db_impl = static_cast<DBLIGHT::Database_impl*>( db);
    SERIAL::Deserialization_manager* manager = db_impl->get_deserialization_manager();

#define REGISTER_CLASS(c) manager->register_class( c::id, c::factory)

    REGISTER_CLASS( BSDFM::Bsdf_measurement);
    REGISTER_CLASS( BSDFM::Bsdf_measurement_impl);
    REGISTER_CLASS( DBIMAGE::Image);
    REGISTER_CLASS( DBIMAGE::Image_impl);
    REGISTER_CLASS( LIGHTPROFILE::Lightprofile);
    REGISTER_CLASS( LIGHTPROFILE::Lightprofile_impl);
    REGISTER_CLASS( MDL::Mdl_annotation_definition_proxy);
    REGISTER_CLASS( MDL::Mdl_compiled_material);
    REGISTER_CLASS( MDL::Mdl_function_call);
    REGISTER_CLASS( MDL::Mdl_function_definition);
    REGISTER_CLASS( MDL::Mdl_module);
    REGISTER_CLASS( TEXTURE::Texture);

#undef REGISTER_CLASS

}

} // namespace SCENE

} // namespace MI
