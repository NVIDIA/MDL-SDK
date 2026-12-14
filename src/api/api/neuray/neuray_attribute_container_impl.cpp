/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Source for the IAttribute_container implementation.
 **/

#include "pch.h"

#include "neuray_attribute_container_impl.h"

#include <base/data/serial/i_serializer.h>

namespace MI {

namespace NEURAY {

DB::Element_base* Attribute_container_impl::create_db_element(
    mi::neuraylib::ITransaction* transaction,
    mi::Uint32 argc,
    const mi::base::IInterface* argv[])
{
    if( !transaction)
        return nullptr;
    if( argc != 0)
        return nullptr;
    return new Attribute_container;
}

mi::base::IInterface* Attribute_container_impl::create_api_class(
    mi::neuraylib::ITransaction* transaction,
    mi::Uint32 argc,
    const mi::base::IInterface* argv[])
{
    if( !transaction)
        return nullptr;
    if( argc != 0)
        return nullptr;
    return (new Attribute_container_impl())->cast_to_major();
}

mi::IData* Attribute_container_impl::create_attribute( const char* name, const char* type_name)
{
    ATTR::Attribute_set* attribute_set = this->get_db_element()->get_attributes();
    return Attribute_set_impl_helper::create_attribute(
        attribute_set, this, name, type_name, /*skip_type_check*/ true);
}

mi::neuraylib::Element_type Attribute_container_impl::get_element_type() const
{
    return mi::neuraylib::ELEMENT_TYPE_ATTRIBUTE_CONTAINER;
}

size_t Attribute_container::get_size() const
{
    return sizeof(*this)
        + SCENE::Scene_element<Attribute_container, ID_ATTRIBUTE_CONTAINER>::get_size()
            - sizeof(SCENE::Scene_element<Attribute_container, ID_ATTRIBUTE_CONTAINER>);
}

const SERIAL::Serializable* Attribute_container::serialize( SERIAL::Serializer* serializer) const
{
    Scene_element_base::serialize( serializer);
    return this + 1;
}

SERIAL::Serializable* Attribute_container::deserialize( SERIAL::Deserializer* deserializer)
{
    Scene_element_base::deserialize( deserializer);
    return this + 1;
}

void Attribute_container::get_scene_element_references( DB::Tag_set* result) const
{
}

std::string Attribute_container::get_class_name() const
{
    return "Attribute_container";
}

} // namespace NEURAY

} // namespace MI
