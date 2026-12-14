/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief basic interface of any module
///
/// Every module must inherit from this interface.

#ifndef BASE_SYSTEM_MAIN_IMODULE_H
#define BASE_SYSTEM_MAIN_IMODULE_H

namespace MI {
namespace SYSTEM {

/// The interface each module interface has to inherit from. The only reason for having an abstract
/// base class for all modules is that it enables for runtime checking, i.e. whether the intended
/// access type coincides with the actual underlying type. Please note that every implementation
/// has to implement two further functions,
/// \code
///   bool init()
///   void exit()
/// \endcode
/// Failing to provide those will result in compilation errors when the registration
/// code wants to access those (aka static polymorphism).
/// \sa Module_registration::do_init(), Module_registration::do_exit()
class IModule
{
  public:
    /// Virtual destructor.
    virtual ~IModule() {}
};

}
}

#endif
