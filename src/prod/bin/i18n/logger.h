/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file logger.h
/// \brief Logger class implementation to re-direct log output.

#pragma once

#include <mi/mdl_sdk.h>

namespace i18n
{
    /// Custom logger to re-direct log output.
    ///
    class Logger : public mi::base::Interface_implement<mi::base::ILogger>
    {
    public:
        /// Callback function logging a message.
        void message(
            mi::base::Message_severity level,
            const char* module_category,
            const mi::base::Message_details&,
            const char* message);
    };

} // namespace i18n
