/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/// \file
/// \brief

#ifndef BASE_LIB_LOG_LOG_TARGETS_H
#define BASE_LIB_LOG_LOG_TARGETS_H

#include "i_log_target.h"

namespace MI {

namespace LOG {

/// Logs to stderr. Supports coloring.
class Log_target_stderr : public ILog_target
{
public:
    /// Constructor
    Log_target_stderr();

    // methods of ILog_target

    bool message(
        const char* mod, ILogger::Category, ILogger::Severity, const mi::base::Message_details& det,
        const char* pfx, const char* msg);

    // own methods

    /// Enables or disables coloring
    void configure_coloring( bool coloring);

private:
    bool m_coloring; ///< Is coloring enabled?
};

/// Logs to a debugger (Visual Studio only).
class Log_target_debugger : public ILog_target
{
public:
    /// Constructor
    Log_target_debugger();

    // methods of ILog_target

    bool message(
        const char* mod, ILogger::Category, ILogger::Severity, const mi::base::Message_details& det,
        const char* pfx, const char* msg);

private:
    bool m_debugger_present; ///< Is a debugger present?
};

} // namespace LOG

} // namespace MI

#endif // BASE_LIB_LOG_LOG_TARGETS_H
