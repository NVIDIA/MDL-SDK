/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief The configuration registry implementation.

#ifndef BASE_UTIL_CONFIG_CONFIG_REGISTRY_IMPL_H
#define BASE_UTIL_CONFIG_CONFIG_REGISTRY_IMPL_H

#include "i_config_registry.h"

#include <map>
#include <string>

namespace MI {
namespace CONFIG {

/// The configuration registry impl.
class Config_registry_impl : public Config_registry
{
  public:
    /// Destructor.
    ~Config_registry_impl();

    /// Registering a value.
    /// \param name name of the value
    /// \param value the value
    /// \return success of registration
    virtual bool add_value(
        const std::string& name,
        const std::any& value);
    /// Registering a value into a list of values of the same type.
    /// \param name name of the value
    /// \param value the value
    /// \return success of registration
    virtual bool add_value_multiple(
        const std::string& name,
        const std::any& value);
    /// Update, ie overwrite the existing value with the given one.
    /// \param name name of the value
    /// \param value the value
    virtual void overwrite_value(
        const std::string& name,
        const std::any& value);

    /// Retrieving a value.
    /// \param name name of the value
    /// \return its value or the empty type iff not registered
    std::any get_value(
        const std::string& name) const;

    /// Retrieve the start of the registry.
    virtual Const_iter begin() const { return m_values.begin(); }
    /// Retrieve the end of the registry.
    virtual Const_iter end() const { return m_values.end(); }

  private:
    std::map<std::string, std::any> m_values;   ///< the stored registered values
};

}
}

#endif
