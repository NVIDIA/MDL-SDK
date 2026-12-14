/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Implementation of IMdl_i18n_configuration
 **
 ** Implements the IMdl_i18n_configuration interface
 **/

#ifndef API_API_NEURAY_NEURAY_MDL_I18N_CONFIGURATION_IMPL_H
#define API_API_NEURAY_NEURAY_MDL_I18N_CONFIGURATION_IMPL_H

#include <mi/base/interface_implement.h>
#include <mi/neuraylib/imdl_i18n_configuration.h>
#include <base/system/main/access_module.h>
#include <mi/neuraylib/ineuray.h>
#include <boost/core/noncopyable.hpp>
#include <string>

namespace MI {

namespace MDL
{
    namespace I18N
    {
        class Mdl_translator_module;
    }
}

namespace NEURAY {

class Neuray_impl;

class Mdl_i18n_configuration_impl
  : public mi::base::Interface_implement<mi::neuraylib::IMdl_i18n_configuration>,
    public boost::noncopyable
{
public:
    Mdl_i18n_configuration_impl(mi::neuraylib::INeuray* neuray_impl);
    ~Mdl_i18n_configuration_impl();

    // public API methods

    mi::Sint32 set_locale(const char* locale);

    const char* get_locale() const;

    const char* get_system_locale() const;

    const char* get_system_keyword() const;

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

    static const std::string system_keyword;

private:
    mi::neuraylib::INeuray* m_neuray_impl;
    std::string m_locale;
    std::string m_system_locale;
    SYSTEM::Access_module<MDL::I18N::Mdl_translator_module> m_i18n_module;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_MDL_I18N_CONFIGURATION_IMPL_H
