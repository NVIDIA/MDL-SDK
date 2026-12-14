/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the IMdl_compatibility_api implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_MDL_COMPATIBILITY_API_IMPL_H
#define API_API_NEURAY_NEURAY_MDL_COMPATIBILITY_API_IMPL_H

#include <mi/base/interface_implement.h>
#include <mi/neuraylib/imdl_compatibility_api.h>

#include <base/system/main/access_module.h>

namespace mi {
    
namespace neuraylib {
class INeuray;
}  // neuraylib
}  // mi

namespace MI {

namespace MDLC { class Mdlc_module; }

namespace NEURAY {

class Mdl_compatibility_api_impl final
  : public mi::base::Interface_implement<mi::neuraylib::IMdl_compatibility_api>
{
public:
    /// Constructor of Mdl_compatibility_api_impl.
    ///
    /// \param neuray      The neuray instance which contains this Mdl_compatibility_api_impl
    Mdl_compatibility_api_impl(mi::neuraylib::INeuray* neuray);

    /// Destructor of Mdl_compatibility_api_impl.
    virtual ~Mdl_compatibility_api_impl();

    // public API methods

    mi::Sint32 compare_modules(
        const char*                         module_name,
        const char*                         repl_file_name,
        const  mi::IArray*                  search_paths,
        mi::neuraylib::IMdl_execution_context*  context) const final;

     mi::Sint32 compare_archives(
        const char*                         archive_fname1,
        const char*                         archive_fname2,
        const  mi::IArray*                  search_paths,
        mi::neuraylib::IMdl_execution_context*  context) const final;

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
    // non copyable
    Mdl_compatibility_api_impl(Mdl_compatibility_api_impl const &) = delete;
    Mdl_compatibility_api_impl &operator=(Mdl_compatibility_api_impl const &) = delete;

    mi::neuraylib::INeuray *m_neuray;

    SYSTEM::Access_module<MDLC::Mdlc_module> m_mdlc_module;
};

} // namespace NEURAY
} // namespace MI

#endif // API_API_NEURAY_NEURAY_MDL_COMPATIBILITY_API_IMPL_H
