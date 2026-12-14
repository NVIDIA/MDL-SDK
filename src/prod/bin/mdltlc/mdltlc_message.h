/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDLTLC_MESSAGE_H
#define MDLTLC_MESSAGE_H 1

#include <mi/mdl/mdl_mdl.h>

#include <mdl/compiler/compilercore/compilercore_memory_arena.h>

/// Representation of compiler messages (hints, infos, warnings and
/// errors).
class Message {
  public:
    enum Severity {
        SEV_HINT,
        SEV_INFO,
        SEV_WARNING,
        SEV_ERROR,
    };

  private:
    const Severity m_severity;
    const char *m_filename;
    const int m_line;
    const int m_column;
    const char *m_message;
    const char *m_source_line;
    const char *m_source_underline;

  public:

    /// Constructor.
    Message(mi::mdl::Memory_arena *arena,
            Severity severity,
            const char *filename,
            int line,
            int column,
            const char *message,
            const char *source_line = nullptr,
            const char *source_underline = nullptr);

    /// Return the message's severity;
    Severity get_severity() const { return m_severity; }

    /// Return a string representation of the message's severity.
    const char *get_severity_str() const;

    /// Return the message's file name;
    const char *get_filename() const { return m_filename; }

    /// Return the message's line number;
    int get_line() const { return m_line; }

    /// Return the message's column number;
    int get_column() const { return m_column; }

    /// Return the message's message;
    const char *get_message() const { return m_message; }

    /// Return true if the message has a source excerpt.
    bool has_source_excerpt() const { return m_source_line != nullptr; }

    /// Return the source line for this message, if any.
    const char *get_source_line() const { return m_source_line; }

    /// Return the underline for this message's source line, if any.
    const char *get_source_underline() const { return m_source_underline; }
};

typedef mi::mdl::vector<Message*>::Type Message_list;

#endif
