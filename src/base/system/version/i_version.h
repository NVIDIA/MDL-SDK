/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief build number, platform and build date information.
///
/// - #get_platform_version     return product version number
/// - #get_platform_date        return product compile date
/// - #get_platform_os          return product compile platform
///
/// Keeping this in a single place reduces the amount of
/// recompilation needed when the version number changes.  
/// Examples: version "168026.3627", date "23 Aug 2006", 
/// platform "linux-x86-64-gcc4".

#ifndef BASE_SYSTEM_VERSION_I_VERSION_H
#define BASE_SYSTEM_VERSION_I_VERSION_H

namespace MI {
namespace VERSION {
    const char *get_platform_version();
    const char *get_platform_date();
    const char *get_platform_os();
} // namespace VERSION
} // namespace MI

#endif  // BASE_SYSTEM_VERSION_I_VERSION_H
