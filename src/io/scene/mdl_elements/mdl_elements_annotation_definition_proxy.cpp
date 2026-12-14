/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "pch.h"

#include "i_mdl_elements_annotation_definition_proxy.h"
#include "i_mdl_elements_utilities.h"


#include <base/lib/log/i_log_logger.h>
#include <base/data/serial/i_serializer.h>
#include <io/scene/scene/i_scene_journal_types.h>

namespace MI {

namespace MDL {

Mdl_annotation_definition_proxy::Mdl_annotation_definition_proxy( const char* module_name)
  : m_module_db_name( get_db_name( module_name))
{
}

const SERIAL::Serializable* Mdl_annotation_definition_proxy::serialize(
    SERIAL::Serializer* serializer) const
{
    Scene_element_base::serialize( serializer);

    SERIAL::write( serializer, m_module_db_name);

    return this + 1;
}

SERIAL::Serializable* Mdl_annotation_definition_proxy::deserialize(
    SERIAL::Deserializer* deserializer)
{
    Scene_element_base::deserialize( deserializer);

    SERIAL::read( deserializer, &m_module_db_name);

    return this + 1;
}

void Mdl_annotation_definition_proxy::dump() const
{
    std::ostringstream s;
    s << "Module DB name: \"" << m_module_db_name << '\"' << std::endl;
    LOG::mod_log->info( M_SCENE, LOG::Mod_log::C_DATABASE, "%s", s.str().c_str());
}

size_t Mdl_annotation_definition_proxy::get_size() const
{
    return sizeof( *this)
        + SCENE::Scene_element<Mdl_annotation_definition_proxy,
                               ID_MDL_ANNOTATION_DEFINITION_PROXY>::get_size()
            - sizeof( SCENE::Scene_element<Mdl_annotation_definition_proxy,
                                           ID_MDL_ANNOTATION_DEFINITION_PROXY>)
        + dynamic_memory_consumption( m_module_db_name);
}

DB::Journal_type Mdl_annotation_definition_proxy::get_journal_flags() const
{
    return SCENE::JOURNAL_CHANGE_NOTHING;
}

} // namespace MDL

} // namespace MI
