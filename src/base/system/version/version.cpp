/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/// \file 
/// \brief Build number, platform and build date information.
///
/// Keeping this in a single place requires less recompilation if
/// version.h changes (ie all the time) Make version and date
/// available with "strings programname | grep =@@=".

#include "pch.h"
#include "version.h"
#include <base/system/version/i_version.h>

namespace MI {
namespace VERSION {

// MI_PLATFORM comes from, DEFS+= in the Makefile, the rest from version.h

static const char *g_version  = &("==@@== " MI_VERSION_STRING)[7];
static const char *g_date     = &("==@@== " MI_DATE_STRING)[7];
static const char *g_platform = &("==@@== " MI_PLATFORM)[7];

const char *get_platform_version()
{
    return g_version;
}

const char *get_platform_date()
{
    return g_date;
}

const char *get_platform_os()
{
    return g_platform;
}

}
}
