/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include "mdltlc_message.h"

/// Constructor.
Message::Message(mi::mdl::Memory_arena *arena,
                 Severity severity,
                 const char *filename,
                 int line,
                 int column,
                 const char *message,
                 const char *source_line,
                 const char *source_underline)
    : m_severity(severity)
    , m_filename(mi::mdl::Arena_strdup(*arena, filename))
    , m_line(line)
    , m_column(column)
    , m_message(mi::mdl::Arena_strdup(*arena, message))
    , m_source_line(source_line ? mi::mdl::Arena_strdup(*arena, source_line) : nullptr)
    , m_source_underline(source_underline ? mi::mdl::Arena_strdup(*arena, source_underline) : nullptr)
{
}

/// Return a string representation of the message's severity.
const char *Message::get_severity_str() const {
    switch (m_severity) {
    case SEV_INFO:    return "info";
    case SEV_HINT:    return "hint";
    case SEV_WARNING: return "warning";
    case SEV_ERROR:   return "error";
    }
    return "error";
}
