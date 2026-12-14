/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Implementation of IDebug_configuration
 **
 ** Implements the IDebug_configuration interface
 **/

#ifndef API_API_NEURAY_NEURAY_DEBUG_CONFIGURATION_IMPL_H
#define API_API_NEURAY_NEURAY_DEBUG_CONFIGURATION_IMPL_H

#include <mi/base/interface_implement.h>
#include <mi/neuraylib/idebug_configuration.h>

#include <vector>
#include <string>
#include <boost/core/noncopyable.hpp>
#include <base/system/main/access_module.h>

namespace MI {

namespace CONFIG { class Config_module; }
namespace LOG { class Log_module; }

namespace NEURAY {

/// This API component is shared between Neuray_impl and Cluster_impl. It must not use
/// Access_module<DATA::Data_module> or DATA::mod_data directly.
class Debug_configuration_impl
  : public mi::base::Interface_implement<mi::neuraylib::IDebug_configuration>,
    public boost::noncopyable
{
public:
    /// Constructs a Debug_configuration_impl
    Debug_configuration_impl();

    /// Destructs a Debug_configuration_impl
    ~Debug_configuration_impl();

    // public API methods

    mi::Sint32 set_option( const char* option);

    const mi::IString* get_option( const char* key) const;

    // internal methods
    
    /// Starts this API component.
    /// 
    /// The implementation of INeuray::start() calls the #start() method of each API component.
    /// This method performs the API component's specific part of the library start.
    ///
    /// \return            0, in case of success, -1 in case of failure.
    mi::Sint32 start();

    /// Shuts down this API component.
    ///
    /// The implementation of INeuray::shutdown() calls the #shutdown() method of each API
    /// component. This method performs the API component's specific part of the library shutdown.
    ///
    /// \return           0, in case of success, -1 in case of failure
    mi::Sint32 shutdown();

private:
    SYSTEM::Access_module<CONFIG::Config_module> m_config_module;
    SYSTEM::Access_module<LOG::Log_module>       m_log_module;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_DEBUG_CONFIGURATION_IMPL_H
