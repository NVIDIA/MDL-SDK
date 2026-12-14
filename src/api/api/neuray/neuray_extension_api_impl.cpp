/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Source for the IExtension_api implementation.
 **/

#include "pch.h"

#include "neuray_class_factory.h"
#include "neuray_class_registration.h"
#include "neuray_extension_api_impl.h"


#include <mi/neuraylib/ineuray.h>


namespace MI {

namespace NEURAY {

static const char* valid_decl_characters
    = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_";

Extension_api_impl::Extension_api_impl(
    mi::neuraylib::INeuray* neuray, Class_factory* class_factory)
  : m_neuray( neuray),
    m_class_factory( class_factory)
{
}

Extension_api_impl::~Extension_api_impl()
{
    if( m_class_factory) {
        m_class_factory->unregister_structure_decls();
        m_class_factory->unregister_enum_decls();
    }

    m_neuray = nullptr;
    m_class_factory = nullptr;
}

mi::Sint32 Extension_api_impl::start()
{
    return 0;
}

mi::Sint32 Extension_api_impl::shutdown()
{
    return 0;
}

mi::Sint32 Extension_api_impl::register_structure_decl(
    const char* structure_name, const mi::IStructure_decl* decl)
{
    if( !structure_name || !decl)
        return -2;

    const std::string structure_name_str( structure_name);
    if( structure_name_str.empty() || (structure_name_str[0] == '_'))
        return -4;
    if( structure_name_str.find_first_not_of( valid_decl_characters) != std::string::npos)
        return -4;

    return m_class_factory->register_structure_decl( structure_name, decl);
}

mi::Sint32 Extension_api_impl::unregister_structure_decl( const char* structure_name)
{
    if( !structure_name)
        return -2;

    const std::string structure_name_str( structure_name);
    if( structure_name_str.empty() || (structure_name_str[0] == '_'))
        return -4;
    if( structure_name_str.find_first_not_of( valid_decl_characters) != std::string::npos)
        return -4;
    if( Class_registration::is_predefined_structure_declaration( structure_name))
        return -6;

    return m_class_factory->unregister_structure_decl( structure_name);
}

mi::Sint32 Extension_api_impl::register_enum_decl(
    const char* enum_name, const mi::IEnum_decl* decl)
{
    if( !enum_name || !decl)
        return -2;

    const std::string enum_name_str( enum_name);
    if( enum_name_str.empty() || (enum_name_str[0] == '_'))
        return -4;
    if( enum_name_str.find_first_not_of( valid_decl_characters) != std::string::npos)
        return -4;

    return m_class_factory->register_enum_decl( enum_name, decl);
}

mi::Sint32 Extension_api_impl::unregister_enum_decl( const char* enum_name)
{
    if( !enum_name)
        return -2;

    const std::string enum_name_str( enum_name);
    if( enum_name_str.empty() || (enum_name_str[0] == '_'))
        return -4;
    if( enum_name_str.find_first_not_of( valid_decl_characters) != std::string::npos)
        return -4;

    return m_class_factory->unregister_enum_decl( enum_name);
}

mi::Sint32 Extension_api_impl::register_class(
    const char* class_name, mi::base::Uuid uuid, mi::neuraylib::IUser_class_factory* factory)
{
    (void) class_name;
    (void) uuid;
    (void) factory;
    return -1;
}

mi::Sint32 Extension_api_impl::unregister_class(
    const char* class_name, mi::base::Uuid uuid)
{
    (void) class_name;
    (void) uuid;
    return -1;
}

mi::Sint32 Extension_api_impl::register_importer( mi::neuraylib::IImporter* importer)
{
    return -1;
}

mi::Sint32 Extension_api_impl::register_exporter( mi::neuraylib::IExporter* exporter)
{
    return -1;
}

mi::Sint32 Extension_api_impl::unregister_importer( mi::neuraylib::IImporter* importer)
{
    return -1;
}

mi::Sint32 Extension_api_impl::unregister_exporter( mi::neuraylib::IExporter* exporter)
{
    return -1;
}

} // namespace NEURAY

} // namespace MI

