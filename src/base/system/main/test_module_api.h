/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief  common module class for all regression tests

#ifndef BASE_SYSTEM_MAIN_TEST_MODULE_API_H
#define BASE_SYSTEM_MAIN_TEST_MODULE_API_H

#include "access_module.h"
#include <iosfwd>
#include <iostream>

namespace MI
{
namespace SYSTEM
{
class Module_registration_entry;
}
}

struct Test_module : public MI::SYSTEM::IModule
{
    virtual void run() = 0;

    static unsigned int n_impl1_runs;
    // Allow link time detection.
    static MI::SYSTEM::Module_registration_entry* get_instance();
};

namespace MI { namespace SYSTEM {

inline std::ostream & operator<< (std::ostream & os, MI::SYSTEM::Module_state st)
{
    using namespace MI::SYSTEM;
    switch (st)
    {
    case MODULE_STATUS_UNINITIALIZED:   return os << "uninitialized";
    case MODULE_STATUS_STARTING:        return os << "initialization starting";
    case MODULE_STATUS_INITIALIZED:     return os << "initialized";
    case MODULE_STATUS_EXITED:          return os << "exited";
    case MODULE_STATUS_FAILED:          return os << "failed";
    default:                            return os << "unknown module state '" << static_cast<int>(st) << "'";
    }
};

}}

#endif
