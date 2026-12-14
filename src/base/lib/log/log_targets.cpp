/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/// \file
/// \brief

#include "pch.h"

#include "log_targets.h"

#include <base/hal/hal/hal.h>
#ifdef WIN_NT
#include <mi/base/miwindows.h> // for ::OutputDebugString()
#endif

namespace MI {
namespace LOG {
namespace {

/// The colors used for the various severities.
HAL::Color color_by_severity(const ILogger::Severity sev)
{
    MI_ASSERT((sev & (sev - 1)) == 0);
    switch (sev) {
        case ILogger::S_FATAL:    return HAL::C_MAGENTA;
        case ILogger::S_ERROR:    return HAL::C_RED;
        case ILogger::S_WARNING:  return HAL::C_GREEN;
        case ILogger::S_STAT:     return HAL::C_YELLOW;
        case ILogger::S_VSTAT:    return HAL::C_YELLOW;
        case ILogger::S_PROGRESS: return HAL::C_DEFAULT;
        case ILogger::S_INFO:     return HAL::C_DEFAULT;
        case ILogger::S_DEBUG:    return HAL::C_CYAN;
        case ILogger::S_VDEBUG:   return HAL::C_BLUE;
        case ILogger::S_ASSERT:   return HAL::C_MAGENTA;
        default: break;
    }
    return HAL::C_DEFAULT;
}

}


Log_target_stderr::Log_target_stderr()
  : m_coloring( false)
{
}

void Log_target_stderr::configure_coloring( bool coloring)
{
    m_coloring = coloring;
}

bool Log_target_stderr::message(
    const char* mod, ILogger::Category, ILogger::Severity sev, const mi::base::Message_details& det,
    const char* pfx, const char* msg)
{
    if( m_coloring)
        HAL::set_console_color( color_by_severity(sev));

    HAL::fprintf_stderr_utf8( pfx);
    HAL::fprintf_stderr_utf8( msg);

    if( m_coloring)
        HAL::set_console_color( HAL::C_DEFAULT);

    putc( '\n', stderr);

#ifdef WIN_NT
    fflush( stderr);
#endif

    return true;
}

Log_target_debugger::Log_target_debugger()
{
#ifdef WIN_NT
    m_debugger_present = (::IsDebuggerPresent() != FALSE);
#else
    m_debugger_present = false;
#endif
}

bool  Log_target_debugger::message(
    const char* mod, ILogger::Category, ILogger::Severity, const mi::base::Message_details&,
    const char* pfx, const char* msg)
{
    if( m_debugger_present) {
#ifdef WIN_NT
        ::OutputDebugString( pfx);
        ::OutputDebugString( msg);
        ::OutputDebugString( "\n");
#endif
    }
    return m_debugger_present;
}

} // namespace LOG

} // namespace MI
