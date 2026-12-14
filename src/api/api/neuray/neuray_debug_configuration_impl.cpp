/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Implementation of IDebug_configuration
 **
 ** Implements the IDebug_configuration interface
 **/

#include "pch.h"

#include <base/lib/config/config.h>
#include <base/lib/log/i_log_module.h>

#include "neuray_debug_configuration_impl.h"
#include "neuray_string_impl.h"

namespace MI {

namespace NEURAY {

Debug_configuration_impl::Debug_configuration_impl()
{
    m_config_module.set();
}

Debug_configuration_impl::~Debug_configuration_impl()
{
    m_config_module.reset();
}

mi::Sint32 Debug_configuration_impl::set_option( const char* option)
{
    if( !option)
        return 0;

    return m_config_module->override( option) ? 0 : -1;
}

const mi::IString* Debug_configuration_impl::get_option( const char* key) const
{
    if( !key)
        return nullptr;
    std::string value = m_config_module->get_config_value_as_string( key);
    if( value.empty())
        return nullptr;
    mi::IString* istring = new String_impl();
    istring->set_c_str( value.c_str());
    return istring;
}

mi::Sint32 Debug_configuration_impl::start()
{
    // Since neuraylib does not parse the command line via m_config_module.read_commandline(),
    // we have to tell the CONFIG module manually that it is completely initialized now.
    m_config_module->set_initialization_complete( true);
    // The LOG module has already been started (before the CONFIG module was available).
    // The following call ensures that it obtains its config variables from the CONFIG module.
    m_log_module.set();
    m_log_module->configure();

    return 0;
}

mi::Sint32 Debug_configuration_impl::shutdown()
{
    m_log_module.reset();
    return 0;
}

} // namespace NEURAY

} // namespace MI
