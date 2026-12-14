/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief The config module implementation.

#ifndef BASE_LIB_CONFIG_CONFIG_IMPL_H
#define BASE_LIB_CONFIG_CONFIG_IMPL_H

#include "config.h"
#include <base/util/registry/config_registry_impl.h>

#include <mi/base/lock.h>

namespace MI {
namespace CONFIG {

/// Implementation of the Config_module.
class Config_module_impl : public Config_module
{
  public:
    /// Initialize the module.
    bool init();
    /// Shut down this module.
    void exit();

    /// Constructor.
    Config_module_impl();
    /// Destructor.
    ~Config_module_impl();

    /// For command-line overrides. Variables set with this will be ignored in the config file
    /// (except that the file's help text is extracted). The string is parsed just like a
    /// config file line.
    /// \param opt option to parse
    /// \return succes, ie false on failure
    virtual bool override(
        const char* opt);
    /// Retrieve the value of a given config entry key as a string.
    virtual std::string get_config_value_as_string(
        const std::string& key) const;

    /// Update the host's config parameter with the current registered value.
    /// \param mod module ID of caller
    /// \param name name of variable
    /// \param help meaning of var, for http/comments
    /// \param [out] value module values to be updated
    /// \return true when a value for \p name was already registered, false else
    virtual bool update(
        const char* name,
        const char* help,
        std::string& value);

    /// Is now the initialization of the config module complete?
    /// \return true when initialization is complete
    virtual bool is_initialization_complete() const;

    /// Set initialization status that can be obtained by is_initialization_complete().
    /// Usually read_commandline() takes care of this setting, but not all
    /// products parse the command line, e.g., neuraylib.
    virtual void set_initialization_complete(
        bool flag);

    /// Retrieve the configuration.
    Config_registry& get_configuration();
    /// Retrieve the configuration.
    const Config_registry& get_configuration() const;

    /// Retrieve the product version.
    std::string get_product_version() const;
    /// Retrieve the product name.
    std::string get_product_name() const;

  private:
    mutable mi::base::Lock m_lock;                  ///< for thread-safe access.

    /// \todo This variable should be dealt with in a mt-safe manner.
    bool m_read_commandline_already_called;         ///< was the member fct already called?
    Config_registry_impl m_configuration;           ///< collected config variables - NOT THREADSAFE
};

}
}

#endif
