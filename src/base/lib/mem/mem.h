/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef BASE_LIB_MEM_MEM_H
#define BASE_LIB_MEM_MEM_H

/// \file
/// \brief The memory module header.

#include <base/system/main/i_module.h>

namespace MI {
namespace SYSTEM { class Module_registration_entry; }
namespace MEM {

/// The module interface.
class Mem_module : public SYSTEM::IModule
{
public:
    /// Constructor.
    Mem_module() { }

    /// Destructor.
    ~Mem_module() { }

    // methods of IModule
    
    static const char* get_name() { return "MEM"; }

    static SYSTEM::Module_registration_entry* get_instance();

    bool init();

    void exit();
};

} // namespace MEM
} // namespace MI


#endif // BASE_LIB_MEM_MEM_H
