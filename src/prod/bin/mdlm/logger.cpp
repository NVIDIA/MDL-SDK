/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "logger.h"
using namespace mdlm;

void Logger::message(
    mi::base::Message_severity level,
    const char* module_category,
    const mi::base::Message_details&,
    const char* message)
{
    if (int(level) < m_level)
        fprintf(stderr, "%s\n", message);
}
