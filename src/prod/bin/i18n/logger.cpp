/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "logger.h"
using namespace i18n;

void Logger::message(
    mi::base::Message_severity,
    const char* module_category,
    const mi::base::Message_details&,
    const char* message)
{
    fprintf(stderr, "%s\n", message);
}
