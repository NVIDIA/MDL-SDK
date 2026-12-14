/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// Host module impl.

#include "pch.h"

#include "i_host.h"

#include <cstdlib>
#include <base/system/main/module_registration.h>

namespace MI {

namespace HOST {



// The next three method are implemented in host.cpp

/// Returns the number of logical cpus (or 1 in case of failure).
int number_of_cpus();
/// Returns the number of CPUs per socket (siblings).
int sibs_per_cpu();
/// Returns the size of the physical memory in MiB (or 0 in case of failure).
int memory_size();
/// checks for AVX support based on cpuid info
bool has_avx_support(const int[4]);

#ifdef MI_ARCH_X86
/// Encapsulates cpuid for all compilers
void cpuid(int op, int* eax, int* ebx, int* ecx, int* edx);
#endif

// The implementation of the abstract interface Host_module
class Host_module_impl : public Host_module
{
public:
    bool init();

    void exit() { };

    int get_number_of_cpus() { return m_ncpus; }

    int get_sibs_per_cpu() { return m_nsibs; }

    int get_memory_size() { return m_memory_size; } // in MiB

    void get_cpuid(int cpuid_info[4])
    {
        cpuid_info[0] = m_cpuid_info[0];
        cpuid_info[1] = m_cpuid_info[1];
        cpuid_info[2] = m_cpuid_info[2];
        cpuid_info[3] = m_cpuid_info[3];
    }

    bool has_avx() const { return m_has_avx; }

private:
    int m_ncpus;
    int m_nsibs;
    int m_memory_size;
    bool m_has_avx = false;

    int m_cpuid_info[4];
};

static SYSTEM::Module_registration<Host_module_impl> s_module(M_HOST, "HOST");

bool Host_module_impl::init()
{
    m_ncpus = number_of_cpus();
    m_nsibs = sibs_per_cpu();
    m_memory_size = memory_size();
#ifdef MI_ARCH_X86
    cpuid(1,m_cpuid_info,m_cpuid_info+1,m_cpuid_info+2,m_cpuid_info+3);
#else
    m_cpuid_info[0] = 0;
    m_cpuid_info[1] = 0;
    m_cpuid_info[2] = 0;
    m_cpuid_info[3] = 0;
#endif

    m_has_avx = has_avx_support(m_cpuid_info);

    return true;
}

Module_registration_entry* Host_module::get_instance()
{
    return s_module.init_module(s_module.get_name());
}

} // namespace HOST

} // namespace MI
