/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_COMMENT_H
#define MDL_COMPILERCORE_COMMENT_H 1

#include <cstddef>

namespace mi {
namespace mdl {

/// A comment of an MDL source text, as seen by the scanner.
///
/// Comments are not part of the AST. They are kept beside it and clients attach them to
/// declarations by position.
///
/// Two ways to locate a comment are provided:
/// - a byte range [begin_offset, end_offset) into the source text, where end_offset is
///   EXCLUSIVE, and
/// - line/column numbers (both 1-based, columns count characters, not bytes), where the end
///   column is INCLUSIVE, i.e. the column of the last character of the comment. This is the same
///   convention as for the positions of the AST nodes.
///
/// Both include the comment delimiters. A line comment ends before its terminating newline; if the
/// source uses CR LF line ends, the CR is part of the line comment.
///
/// A comment also has its text, delimiters included. The core does not keep the source text of a
/// module, so the text is part of the comment. The comment does NOT own it: the text is stored
/// by whoever created the comment. For a comment that the scanner hands to an IComment_handler
/// this is the buffer of the scanner, valid only during the call. A handler that keeps the
/// comment must copy the text and use with_text().
class Comment {
public:
    /// The kind of a comment.
    enum Kind {
        CK_LINE,  ///< A line comment, starting with "//".
        CK_BLOCK  ///< A block comment, "/* ... */". Block comments nest in MDL.
    };

    /// Constructor.
    ///
    /// \param kind          the kind of the comment
    /// \param begin_offset  byte offset of the first character
    /// \param end_offset    byte offset behind the last character
    /// \param begin_line    line of the first character
    /// \param begin_column  column of the first character
    /// \param end_line      line of the last character
    /// \param end_column    column of the last character
    /// \param text          the text of the comment, delimiters included, NOT copied, must be
    ///                      end_offset - begin_offset bytes long and need not be zero terminated
    /// \param text_length   the length of the text in bytes
    Comment(
        Kind        kind,
        int         begin_offset,
        int         end_offset,
        int         begin_line,
        int         begin_column,
        int         end_line,
        int         end_column,
        char const *text,
        size_t      text_length)
    : m_kind(kind)
    , m_begin_offset(begin_offset)
    , m_end_offset(end_offset)
    , m_begin_line(begin_line)
    , m_begin_column(begin_column)
    , m_end_line(end_line)
    , m_end_column(end_column)
    , m_text(text)
    , m_text_length(text_length)
    {
    }

    // Comments are stored in vectors, so they must be copyable.
    Comment(Comment const &other) = default;
    Comment &operator=(Comment const &other) = default;

    /// Get the kind of the comment.
    Kind get_kind() const { return m_kind; }

    /// Get the byte offset of the first character.
    int get_begin_offset() const { return m_begin_offset; }

    /// Get the byte offset behind the last character.
    int get_end_offset() const { return m_end_offset; }

    /// Get the line of the first character.
    int get_begin_line() const { return m_begin_line; }

    /// Get the column of the first character.
    int get_begin_column() const { return m_begin_column; }

    /// Get the line of the last character.
    int get_end_line() const { return m_end_line; }

    /// Get the column of the last character.
    int get_end_column() const { return m_end_column; }

    /// Get the text of the comment, delimiters included. It is NOT zero terminated unless the
    /// creator of the comment says so, use get_text_length().
    char const *get_text() const { return m_text; }

    /// Get the length of the text in bytes.
    size_t get_text_length() const { return m_text_length; }

    /// Get a copy of this comment that has its text at another place.
    ///
    /// \param text  the new storage of the text, must hold the same text, NOT copied
    Comment with_text(char const *text) const
    {
        return Comment(
            m_kind,
            m_begin_offset,
            m_end_offset,
            m_begin_line,
            m_begin_column,
            m_end_line,
            m_end_column,
            text,
            m_text_length);
    }

private:
    Kind m_kind;
    int  m_begin_offset;
    int  m_end_offset;
    int  m_begin_line;
    int  m_begin_column;
    int  m_end_line;
    int  m_end_column;

    char const *m_text;
    size_t      m_text_length;
};

/// Interface of a client that wants to know about every comment the scanner skips.
class IComment_handler {
public:
    /// Called by the scanner for every completed comment, in source order.
    ///
    /// \param comment  the comment, its text is only valid during the call
    virtual void handle_comment(Comment const &comment) = 0;
};

}  // mdl
}  // mi

#endif
