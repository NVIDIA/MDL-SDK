/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file
/// \brief Factory for the MDL SDK library.

#include "pch.h"

#include <mi/neuraylib/factory.h>

#include <api/api/mdl/mdl_neuray_impl.h>
#include <api/api/neuray/neuray_version_impl.h>

extern "C"
MI_DLL_EXPORT
mi::neuraylib::INeuray* mi_neuray_factory_deprecated(
    mi::neuraylib::IAllocator* allocator, mi::Uint32 version)
{
    if( version != MI_NEURAYLIB_API_VERSION)
        return nullptr;

    // Reject user-supplied allocators which are not supported.
    if( allocator)
        return nullptr;

    if( ++MI::MDL::Neuray_impl::s_instance_count != 1) {
        --MI::MDL::Neuray_impl::s_instance_count;
         return nullptr;
    }

    return new MI::MDL::Neuray_impl();
}

extern "C"
MI_DLL_EXPORT
mi::base::IInterface* mi_factory( const mi::base::Uuid& iid)
{
    switch( uuid_hash32( iid))
    {
        case mi::neuraylib::INeuray::IID::hash32:
            if( ++MI::MDL::Neuray_impl::s_instance_count != 1) {
                --MI::MDL::Neuray_impl::s_instance_count;
                return nullptr;
            }
            return new MI::MDL::Neuray_impl();
        case mi::neuraylib::IVersion::IID::hash32:
            return new MI::NEURAY::Version_impl();
        default:
            break;
    }
    return nullptr;
}
