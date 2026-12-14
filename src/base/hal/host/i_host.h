/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// Abstract host class

#ifndef BASE_HAL_HOST_I_HOST_H
#define BASE_HAL_HOST_I_HOST_H

#include <base/system/main/i_module.h>

namespace MI {

namespace SYSTEM { class Module_registration_entry; }

namespace HOST {

/// Interface for the host module
class Host_module : public SYSTEM::IModule
{
  public:
    /// Returns the number of CPUs (or 1 in case of failure)
    virtual int get_number_of_cpus() = 0;

    /// Returns the number of siblings per CPU.
    ///
    /// A sibling is a virtual CPU in a hyperthreaded CPU.
    virtual int get_sibs_per_cpu() = 0;

    /// Returns the size of the physical memory in MiB (or 0 in case of failure).
    virtual int get_memory_size() = 0;

    /// Returns the cpuid register info for mode 1 (e.g. processor info and feature bits).
    virtual void get_cpuid(int cpuid_info[4]) = 0;

    /// Checks whether this machine supports AVX
    virtual bool has_avx() const = 0;

    /// Required functionality for implementing a SYSTEM::IModule.
    //@{

    /// Retrieve the name.
    /// \return the module's name
    static const char* get_name() { return "HOST"; }

    /// Allow link time detection.
    /// \return the static module's pointer
    static SYSTEM::Module_registration_entry* get_instance();
    //@}
};

} // namespace HOST

} // namespace MI

#endif
