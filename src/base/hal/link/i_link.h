/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief LINK module
///
/// This module provides capabilities to load and unload dynamic libraries and to retrieve symbols
/// from them.

#ifndef BASE_HAL_LINK_I_LINK_H
#define BASE_HAL_LINK_I_LINK_H

#include <mi/base/interface_declare.h>
#include <base/system/main/i_module.h>

#include <string>

namespace MI {

namespace SYSTEM { class Module_registration_entry; }

namespace LINK {

class ILibrary;

/// The LINK module.
class Link_module : public SYSTEM::IModule
{
public:
    /// Loads a dynamic library.
    ///
    /// \param path   Path of the dynamic library
    /// \return       The loaded dynamic library, or \c NULL in case of failure.
    virtual ILibrary* load_library( const char* path) = 0;

    // methods of SYSTEM::IModule

    static const char* get_name() { return "LINK"; }

    static SYSTEM::Module_registration_entry* get_instance();
};

/// Represents dynamic libraries.
///
/// The destructor unloads the dynamic library (in implementations of this interface).
class ILibrary : public
    mi::base::Interface_declare<0xa1653043,0x65d7,0x47c5,0x93,0xa7,0x3c,0xdf,0xaf,0xcf,0x3a,0x1c>
{
public:
    /// Returns the address of a symbol from the dynamic library, or \c NULL in case of failure.
    virtual void* get_symbol( const char* symbol_name) = 0;

    /// Returns the filename of the dynamic library.
    ///
    /// \param symbol_name   A symbol from this dynamic library, e.g., "mi_plugin_factory". Needed
    ///                      for technical reasons on some platforms.
    /// \return              The filename of the dynamic library, or the empty string in case of
    ///                      failure. Usually this path is absolute. It might not be absolute on
    ///                      Linux if the filename passed to dlopen() contained a slash.
    virtual std::string get_filename( const char* symbol_name) = 0;
};

} // namespace LINK

} // namespace MI

#endif // BASE_HAL_LINK_I_LINK_H
