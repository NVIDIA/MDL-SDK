/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef IO_SCENE_MDL_ELEMENTS_I_MDL_ELEMENTS_ANNOTATION_DEFINITION_PROXY_H
#define IO_SCENE_MDL_ELEMENTS_I_MDL_ELEMENTS_ANNOTATION_DEFINITION_PROXY_H

#include <string>

#include <io/scene/scene/i_scene_scene_element.h>

namespace MI {

namespace MDL {

/// The class ID for the #Mdl_annotation_definition_proxy class.
static const SERIAL::Class_id ID_MDL_ANNOTATION_DEFINITION_PROXY = 0x5f4d6164; // '_Mad'

class Mdl_annotation_definition_proxy
  : public SCENE::Scene_element<Mdl_annotation_definition_proxy,
                                ID_MDL_ANNOTATION_DEFINITION_PROXY>
{
public:

    /// Default constructor.
    ///
    /// Does not create a valid instance, to be used by the deserializer only.
    Mdl_annotation_definition_proxy() = default;

    /// Constructor.
    ///
    /// \param module_name   The MDL module name.
    Mdl_annotation_definition_proxy( const char* module_name);

    /// Copy constructor.
    Mdl_annotation_definition_proxy( const Mdl_annotation_definition_proxy&) = default;

    Mdl_annotation_definition_proxy& operator=( const Mdl_annotation_definition_proxy&) = delete;

    // own methods

    const char* get_db_module_name() const { return m_module_db_name.c_str(); }

    // methods of SERIAL::Serializable

    const SERIAL::Serializable* serialize( SERIAL::Serializer* serializer) const;

    SERIAL::Serializable* deserialize( SERIAL::Deserializer* deserializer);

    void dump() const;

    // methods of DB::Element_base

    size_t get_size() const;

    DB::Journal_type get_journal_flags() const;

    Uint bundle( DB::Tag* results, Uint size) const { return 0; }

    // methods of SCENE::Scene_element_base

    void get_scene_element_references( DB::Tag_set* result) const { }

private:

    std::string m_module_db_name;                ///< The DB name of the module.
};

} // namespace MDL

} // namespace MI

#endif // IO_SCENE_MDL_ELEMENTS_I_MDL_ELEMENTS_ANNOTATION_DEFINITION_PROXY_H
