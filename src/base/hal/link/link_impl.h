/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief

#ifndef BASE_HAL_LINK_LINK_IMPL_H
#define BASE_HAL_LINK_LINK_IMPL_H

#include "i_link.h"

#include <set>
#include <mi/base/interface_implement.h>

namespace MI {

namespace LINK {

/// Implementation of the Link_module interface
class Link_module_impl : public Link_module
{
public:
    ILibrary* load_library( const char* path);

    // methods of SYSTEM::IModule

    bool init() { return true; }

    void exit() { }
};

/// Implementation of the Library interface
class Library_impl : public mi::base::Interface_implement<ILibrary>
{
public:
    /// Constructor
    Library_impl( void* handle);

    // interface methods

    ~Library_impl();

    void* get_symbol( const char* symbol_name);

    std::string get_filename( const char* symbol_name);

private:
    /// The OS-specific handle to the dynamic library.
    void* m_handle;
};

} // namespace LINK

} // namespace MI

#endif // BASE_HAL_LINK_LINK_IMPL_H
