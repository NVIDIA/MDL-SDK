/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the IMdl_evaluator_api implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_MDL_EVALUATOR_API_IMPL_H
#define API_API_NEURAY_NEURAY_MDL_EVALUATOR_API_IMPL_H

#include <mi/base/interface_implement.h>
#include <mi/neuraylib/imdl_evaluator_api.h>

#include <base/system/main/access_module.h>

namespace mi {
namespace neuraylib {
class INeuray;
class IFunction_call;
class IMaterial_instance;
class ITransaction;
class IValue_bool;
class IValue_factory;
}  // neuraylib
}  // mi

namespace MI {

namespace MDLC { class Mdlc_module; }

namespace NEURAY {

class Mdl_evaluator_api_impl final
  : public mi::base::Interface_implement<mi::neuraylib::IMdl_evaluator_api>
{
public:
    /// Constructor of Mdl_evaluator_api_impl.
    ///
    /// \param neuray      The neuray instance which contains this Mdl_evaluator_api_impl
    Mdl_evaluator_api_impl(mi::neuraylib::INeuray* neuray);

    /// Destructor of Mdl_evaluator_api_impl.
    virtual ~Mdl_evaluator_api_impl();

    // public API methods

    const mi::neuraylib::IValue_bool*is_function_parameter_enabled(
        mi::neuraylib::ITransaction* trans,
        mi::neuraylib::IValue_factory* fact,
        const mi::neuraylib::IFunction_call* call,
        mi::Size index,
        mi::Sint32* errors) const final;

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
    Mdl_evaluator_api_impl(Mdl_evaluator_api_impl const &) = delete;
    Mdl_evaluator_api_impl &operator=(Mdl_evaluator_api_impl const &) = delete;

    mi::neuraylib::INeuray *m_neuray;

    SYSTEM::Access_module<MDLC::Mdlc_module> m_mdlc_module;
};

} // namespace NEURAY
} // namespace MI

#endif // API_API_NEURAY_NEURAY_MDL_EVALUATOR_API_IMPL_H
