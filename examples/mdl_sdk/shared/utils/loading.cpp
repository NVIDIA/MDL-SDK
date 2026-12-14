/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// examples/mdl_sdk/shared/utils/loading.cpp
//
// Methods to load/unload the SDK library and to load plugins.
//
// Be carefule with additional dependencies. This file is also used standalone without linking
// the entire shared project.

#include "utils/loading.h"

namespace mi { namespace examples { namespace mdl {

mi::base::Handle<mi::base::ILogger> g_logger;

#ifdef MI_PLATFORM_WINDOWS
HMODULE g_dso_handle = nullptr;
#else
void* g_dso_handle = nullptr;
#endif

}}}
