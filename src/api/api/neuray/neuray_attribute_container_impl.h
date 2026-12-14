/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the IAttribute_container implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_ATTRIBUTE_CONTAINER_IMPL_H
#define API_API_NEURAY_NEURAY_ATTRIBUTE_CONTAINER_IMPL_H

#include <mi/neuraylib/iattribute_container.h>

#include "neuray_db_element_impl.h"
#include "neuray_attribute_set_impl.h"

#include <io/scene/scene/i_scene_scene_element.h>

namespace MI {

namespace NEURAY {

class Attribute_container;

class Attribute_container_impl
  : public Attribute_set_impl<Db_element_impl<mi::neuraylib::IAttribute_container,
                                              Attribute_container> >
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

    // IAttribute_set methods

    /// Override implementation in Attribute_set_impl to skip the type check.
    mi::IData* create_attribute( const char* name, const char* type_name);

    // IScene_element methods

    mi::neuraylib::Element_type get_element_type() const;
};

constexpr SERIAL::Class_id ID_ATTRIBUTE_CONTAINER = 0x5F415443; // '_ATC'

class Attribute_container : public SCENE::Scene_element<Attribute_container, ID_ATTRIBUTE_CONTAINER>
{
public:
    size_t get_size() const;

    /// Calls SCENE::Scene_element::serialize().
    const SERIAL::Serializable* serialize( SERIAL::Serializer *serializer) const;

    /// Calls SCENE::Scene_element::deserialize().
    SERIAL::Serializable* deserialize( SERIAL::Deserializer* deserializer);

    /// Leaves \p result unchanged.
    void get_scene_element_references( DB::Tag_set* result) const;

    /// Returns "Attribute_container".
    std::string get_class_name() const;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_ATTRIBUTE_CONTAINER_IMPL_H
