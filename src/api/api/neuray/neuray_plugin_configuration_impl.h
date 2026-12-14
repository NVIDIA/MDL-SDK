/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Implementation of IPlugin_configuration
 **
 ** Implements the IPlugin_configuration interface
 **/

#ifndef API_API_NEURAY_NEURAY_PLUGIN_CONFIGURATION_IMPL_H
#define API_API_NEURAY_NEURAY_PLUGIN_CONFIGURATION_IMPL_H

#include <mi/base/interface_implement.h>
#include <mi/neuraylib/iplugin_configuration.h>
#include <mi/neuraylib/ineuray.h>

#include <boost/core/noncopyable.hpp>
#include <base/system/main/access_module.h>

namespace MI {

namespace LOG  { class Log_module; }
namespace PLUG { class Plug_module; }

namespace NEURAY {

class Plugin_configuration_impl
  : public mi::base::Interface_implement<mi::neuraylib::IPlugin_configuration>,
    public boost::noncopyable
{
public:
    /// Constructor of Plugin_configuration_impl
    ///
    /// \param neuray_impl      The neuray instance which contains this Plugin_configuration_impl
    Plugin_configuration_impl( mi::neuraylib::INeuray* neuray);

    /// Destructor of Plugin_configuration_impl
    ~Plugin_configuration_impl();

    // public API methods

    mi::Sint32 load_plugin_library( const char* path);

    mi::Sint32 load_plugins_from_directory( const char* path);

    mi::Size get_plugin_length() const;

    mi::base::IPlugin_descriptor* get_plugin_descriptor( mi::Size index) const;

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
    mi::neuraylib::INeuray* m_neuray;                               ///< neuray interface
    mutable SYSTEM::Access_module<PLUG::Plug_module> m_plug_module; ///< PLUG module
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_PLUGIN_CONFIGURATION_IMPL_H
