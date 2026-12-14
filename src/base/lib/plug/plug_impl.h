/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef BASE_LIB_PLUG_PLUG_IMPL_H
#define BASE_LIB_PLUG_PLUG_IMPL_H

#include "i_plug.h"

#include <string>
#include <vector>
#include <memory>

#include <mi/base/handle.h>
#include <mi/base/interface_implement.h>
#include <mi/base/lock.h>
#include <mi/base/plugin.h>

#include <base/system/main/access_module.h>
#include <base/hal/link/i_link.h>

namespace MI {

namespace PLUG {

/// Implementation of #mi::base::IPlugin_descriptor.
class Plugin_descriptor_impl
  : public mi::base::Interface_implement<mi::base::IPlugin_descriptor>,
    public STLEXT::Non_copyable
{
public:
        using Plugin_ptr = std::unique_ptr<mi::base::Plugin,void (*)(mi::base::Plugin*)>;

    /// Constructor
    ///
    /// \param library     The library this plugin belongs to.
    /// \param plugin      The plugin. Takes over ownership. Must not be \c NULL.
    /// \param path        The plugin library path.
    Plugin_descriptor_impl(
        const mi::base::Handle<LINK::ILibrary>& library,
        Plugin_ptr&& plugin,
        const std::string& path)
      : m_library( library), m_plugin( std::move(plugin)), m_path( path) { }

    // public API methods

    mi::base::Plugin* get_plugin() const { return m_plugin.get(); }

    const char* get_plugin_library_path() const { return m_path.c_str(); }

private:
    mi::base::Handle<LINK::ILibrary>    m_library;
    Plugin_ptr                                                  m_plugin;
    std::string                         m_path;
};

/// Implementation of the Plug_module interface
class Plug_module_impl : public Plug_module
{
public:

    // interface methods

    bool load_library( const char* path);

    size_t get_plugin_count();

    mi::base::IPlugin_descriptor* get_plugin( size_t index);

    mi::base::IPlugin_descriptor* get_plugin( const char* name);

    void set_plugin_api( mi::neuraylib::IPlugin_api* plugin_api);

    mi::neuraylib::IPlugin_api* get_plugin_api() const;


    // methods of SYSTEM::IModule

    bool init();

    void exit();

private:
    /// Lock for #m_plugins.
    mi::base::Lock m_lock;

    /// The loaded plugins. Needs #m_lock.
    std::vector<mi::base::Handle<mi::base::IPlugin_descriptor> > m_plugins;

    /// The LINK module.
    SYSTEM::Access_module<LINK::Link_module> m_link_module;

    /// The plugin API of the Iray/DiCE API.
    mi::base::Handle<mi::neuraylib::IPlugin_api> m_plugin_api;

};

} // namespace PLUG

} // namespace MI

#endif // BASE_LIB_PLUG_PLUG_IMPL_H

