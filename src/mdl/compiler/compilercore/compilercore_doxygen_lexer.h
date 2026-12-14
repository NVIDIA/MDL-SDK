/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *
 * Portions of this file are derived from the comment lexer of the LLVM Project
 * (clang/include/clang/AST/CommentLexer.h and clang/lib/AST/CommentLexer.cpp),
 * under the Apache License v2.0 with LLVM Exceptions, see https://llvm.org/LICENSE.txt
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_DOXYGEN_LEXER_H
#define MDL_COMPILERCORE_DOXYGEN_LEXER_H 1

#include <cstddef>

#include "compilercore_allocator.h"
#include "compilercore_array_ref.h"
#include "compilercore_assert.h"
#include "compilercore_cc_conf.h"
#include "compilercore_comment.h"
#include "compilercore_comment_nodes.h"

namespace mi {
namespace mdl {

class Messages_impl;

namespace doc {

/// The kinds of comments, as seen by Doxygen.
enum Doxygen_comment_kind {
    /// Not a Doxygen comment, for example "// text", "/* text */", "//// banner" or "/*** banner".
    DCK_ORDINARY,

    /// A Doxygen comment that documents the entity after it: "///", "//!", "/**", "/*!".
    DCK_DOCUMENTATION,

    /// A Doxygen comment that documents the entity before it: "///<", "//!<", "/**<", "/*!<".
    DCK_TRAILING
};

/// The result of looking at the first characters of a comment: its kind in Doxygen, and how many
/// of its leading bytes are comment delimiter and Doxygen marker.
class Doxygen_marker {
public:
    /// Constructor.
    ///
    /// \param kind    the kind of the comment
    /// \param length  the number of leading bytes of the comment that are not text
    Doxygen_marker(
        Doxygen_comment_kind kind,
        size_t               length)
    : m_kind(kind)
    , m_length(length)
    {
    }

    /// Get the kind of the comment.
    Doxygen_comment_kind get_kind() const { return m_kind; }

    /// Get the number of leading bytes of the comment that are not text: "//" for an ordinary line
    /// comment, "///<" for a trailing Doxygen line comment, "/**" for a Doxygen block comment.
    size_t get_length() const { return m_length; }

private:
    Doxygen_comment_kind m_kind;
    size_t               m_length;
};

/// Look at the first characters of a comment and decide if it is a Doxygen comment.
///
/// A banner like "////////" or "/*****" is NOT a Doxygen comment, in contrast to Clang. The
/// comment "/**/" is not either.
///
/// \param comment  the comment, including its text
Doxygen_marker find_doxygen_marker(Comment const &comment);

/// The kinds of tokens of a Doxygen comment.
enum Doxygen_token_kind {
    /// The end of the comments.
    DTK_EOF,

    /// A line break inside a comment, between two comments, or after a block comment.
    DTK_NEWLINE,

    /// Text. An escaped character like "\@" is a text token of the unescaped character.
    DTK_TEXT,

    /// A command that is in the table of Doxygen commands, except for the beginning of verbatim
    /// commands: a command with arguments (\brief) or an inline command (\c), or the end of a
    /// verbatim block that has no beginning.
    DTK_COMMAND,

    /// A command that is not in the table of Doxygen commands and has no similar one.
    DTK_UNKNOWN_COMMAND,

    /// The command that starts a verbatim block: \\code
    DTK_VERBATIM_BLOCK_BEGIN,

    /// A line of a verbatim block, without line break and without leading "*" of a block comment.
    DTK_VERBATIM_BLOCK_LINE,

    /// The command that ends a verbatim block: \\endcode
    DTK_VERBATIM_BLOCK_END,

    /// The command of a verbatim line command: \\ingroup
    DTK_VERBATIM_LINE_NAME,

    /// The rest of the line after a verbatim line command, with its leading white space.
    DTK_VERBATIM_LINE_TEXT
};

/// A token of a Doxygen comment.
///
/// A token refers to the text of the comment it was read from: the text of a token is NOT copied
/// and is valid only as long as the comments are.
class Doxygen_token {
public:
    /// Constructor for a token without any value: DTK_EOF and DTK_NEWLINE.
    ///
    /// \param kind   the kind of the token
    /// \param range  the range of the token, empty or invalid for tokens that have no characters
    Doxygen_token(
        Doxygen_token_kind kind,
        Source_range const &range)
    : m_kind(kind)
    , m_range(range)
    , m_marker(CM_BACKSLASH)
    , m_text(nullptr, 0)
    , m_command(nullptr)
    {
        MDL_ASSERT(kind == DTK_EOF || kind == DTK_NEWLINE);
    }

    /// Constructor for a token that has a text: DTK_TEXT, DTK_VERBATIM_BLOCK_LINE and
    /// DTK_VERBATIM_LINE_TEXT.
    ///
    /// \param kind   the kind of the token
    /// \param range  the range of the token
    /// \param text   the text of the token
    Doxygen_token(
        Doxygen_token_kind kind,
        Source_range const &range,
        Text_ref const     &text)
    : m_kind(kind)
    , m_range(range)
    , m_marker(CM_BACKSLASH)
    , m_text(text)
    , m_command(nullptr)
    {
        MDL_ASSERT(
            kind == DTK_TEXT || kind == DTK_VERBATIM_BLOCK_LINE || kind == DTK_VERBATIM_LINE_TEXT);
    }

    /// Constructor for a token that is a command: DTK_COMMAND, DTK_VERBATIM_BLOCK_BEGIN,
    /// DTK_VERBATIM_BLOCK_END and DTK_VERBATIM_LINE_NAME.
    ///
    /// \param kind     the kind of the token
    /// \param range    the range of the token, including the marker
    /// \param marker   the syntax used to write the command
    /// \param command  the command, in the table of commands
    Doxygen_token(
        Doxygen_token_kind kind,
        Source_range const &range,
        Command_marker     marker,
        Command_info const *command)
    : m_kind(kind)
    , m_range(range)
    , m_marker(marker)
    , m_text(nullptr, 0)
    , m_command(command)
    {
        MDL_ASSERT(
            (kind == DTK_COMMAND || kind == DTK_VERBATIM_BLOCK_BEGIN ||
             kind == DTK_VERBATIM_BLOCK_END || kind == DTK_VERBATIM_LINE_NAME) &&
            command != nullptr);
    }

    /// Constructor for a DTK_UNKNOWN_COMMAND token.
    ///
    /// \param kind    the kind of the token, must be DTK_UNKNOWN_COMMAND
    /// \param range   the range of the token, including the marker
    /// \param marker  the syntax used to write the command
    /// \param name    the name of the command without the marker
    Doxygen_token(
        Doxygen_token_kind kind,
        Source_range const &range,
        Command_marker     marker,
        Text_ref const     &name)
    : m_kind(kind)
    , m_range(range)
    , m_marker(marker)
    , m_text(name)
    , m_command(nullptr)
    {
        MDL_ASSERT(kind == DTK_UNKNOWN_COMMAND);
    }

    /// Get the kind of the token.
    Doxygen_token_kind get_kind() const { return m_kind; }

    /// Get the range of the token.
    Source_range const &get_range() const { return m_range; }

    /// Get the syntax that was used to write a command, only for command tokens.
    Command_marker get_marker() const { return m_marker; }

    /// Get the text, only for DTK_TEXT, DTK_VERBATIM_BLOCK_LINE, DTK_VERBATIM_LINE_TEXT and the
    /// name of a DTK_UNKNOWN_COMMAND.
    Text_ref const &get_text() const { return m_text; }

    /// Get the command, only for DTK_COMMAND and the verbatim command tokens.
    Command_info const *get_command() const { return m_command; }

private:
    Doxygen_token_kind  m_kind;
    Source_range        m_range;
    Command_marker      m_marker;
    Text_ref            m_text;
    Command_info const *m_command;
};

/// Lexer of Doxygen comments.
///
/// The lexer is ported from the comment lexer of Clang. It reads a run of comments that belong
/// together, for example the lines of a block of "///" comments, and delivers tokens. Like Clang's
/// lexer it removes the comment delimiters, the Doxygen markers ("///", "//!", "/**", "/*!" and the
/// "<" of trailing comments) and the leading "*" of the lines of a block comment.
///
/// The lexer does not know HTML: "<b>" and "&amp;" are plain text.
///
/// Problems that are found while lexing are reported as messages of message class 'D' (see
/// Doc_comment_error): a command that is not known to Doxygen is reported as warning, with a
/// suggestion if it is one edit away from a known command. In that case the suggestion is used.
///
/// Newlines: a line break inside a comment and the white space between two comments is a
/// DTK_NEWLINE. A block comment is also followed by an additional DTK_NEWLINE, so that two block
/// comments are two paragraphs. After the last comment there is always a DTK_NEWLINE before
/// DTK_EOF.
class Doxygen_lexer {
public:
    /// Constructor.
    ///
    /// \param alloc     the allocator, needed to format messages
    /// \param comments  the comments to read, in source order; the comments and their texts must
    ///                  stay valid as long as the lexer and the tokens that it returned
    /// \param messages  receives the problems that were found; positions are inside the file of
    ///                  the comments, file name id 0 is the file of the comments
    Doxygen_lexer(
        IAllocator                *alloc,
        Array_ref<Comment> const  &comments,
        Messages_impl             &messages);

    /// Get the next token. After the end of the comments it returns DTK_EOF again and again.
    Doxygen_token lex();

private:
    // non copyable
    Doxygen_lexer(Doxygen_lexer const &) MDL_DELETED_FUNCTION;
    Doxygen_lexer &operator=(Doxygen_lexer const &) MDL_DELETED_FUNCTION;

private:
    /// Where the lexer is relative to the comments.
    enum Comment_state {
        CS_BEFORE_COMMENT,        ///< before the next comment, or at the end of all comments
        CS_INSIDE_LINE_COMMENT,   ///< inside a "//" comment
        CS_INSIDE_BLOCK_COMMENT,  ///< inside a "/* */" comment
        CS_BETWEEN_COMMENTS       ///< after a comment, before the next one
    };

    /// What the lexer reads inside a comment.
    enum Lexer_state {
        LS_NORMAL,                    ///< normal comment text
        LS_VERBATIM_BLOCK_FIRST_LINE, ///< the first line of a verbatim block, after its command
        LS_VERBATIM_BLOCK_BODY,       ///< the other lines of a verbatim block
        LS_VERBATIM_LINE_TEXT         ///< the text of a verbatim line command
    };

    /// Start reading a comment.
    ///
    /// \param comment  the comment
    void start_comment(Comment const &comment);

    /// Get the range of the characters [begin, end) of the current comment. The characters must be
    /// requested in the order of the text.
    ///
    /// \param begin  the first character of the range, at the begin of a character
    /// \param end    behind the last character of the range, may be begin
    Source_range make_range(
        char const *begin,
        char const *end);

    /// Move the cursor, which knows the line and column of a character, forward.
    ///
    /// \param ptr  a character at or behind the cursor
    void move_cursor_to(char const *ptr);

    /// Get the range of an empty token behind the current comment.
    Source_range make_range_behind_comment() const;

    /// Make a token of the text characters [begin, end) and continue behind it.
    ///
    /// \param begin  the first character of the text
    /// \param end    behind the last character of the text
    Doxygen_token make_text_token(
        char const *begin,
        char const *end);

    /// Skip the leading white space and "*" of a line of a block comment.
    void skip_line_starting_decorations();

    /// Skip over text that is not a command.
    char const *skip_text_token() const;

    /// Lex a token inside a comment.
    Doxygen_token lex_comment_text();

    /// Lex a command or the escaped character after a backslash or at sign.
    Doxygen_token lex_command();

    /// Lex the start of a verbatim block.
    ///
    /// \param range        the range of the command in the text, the caller has made it
    /// \param command_end  behind the name of the command
    /// \param marker       the syntax that was used to write the command
    /// \param command      the command, a verbatim block command
    Doxygen_token setup_and_lex_verbatim_block(
        Source_range const &range,
        char const         *command_end,
        Command_marker     marker,
        Command_info const *command);

    /// Lex the first line of a verbatim block, or any line that can contain the end command.
    Doxygen_token lex_verbatim_block_first_line();

    /// Lex a line of a verbatim block.
    Doxygen_token lex_verbatim_block_body();

    /// Lex the start of a verbatim line command.
    ///
    /// \param range        the range of the command in the text, the caller has made it
    /// \param command_end  behind the name of the command
    /// \param marker       the syntax that was used to write the command
    /// \param command      the command, a verbatim line command
    Doxygen_token setup_and_lex_verbatim_line(
        Source_range const &range,
        char const         *command_end,
        Command_marker     marker,
        Command_info const *command);

    /// Lex the text of a verbatim line command.
    Doxygen_token lex_verbatim_line_text();

    /// Find the command that ends the current verbatim block in [begin, end).
    ///
    /// \param begin  the first character to look at
    /// \param end    behind the last character to look at
    ///
    /// \return the begin of the end command or nullptr if there is none
    char const *find_verbatim_block_end(
        char const *begin,
        char const *end) const;

    /// Report a command that is not known to Doxygen.
    ///
    /// \param range       the range of the command, including its marker
    /// \param marker      the syntax that was used to write the command
    /// \param name        the name of the command
    /// \param suggestion  the similar command or nullptr if there is none
    void report_unknown_command(
        Source_range const &range,
        Command_marker     marker,
        Text_ref const     &name,
        Command_info const *suggestion);

private:
    /// The allocator.
    IAllocator *m_alloc;

    /// The comments to read.
    Array_ref<Comment> m_comments;

    /// The messages.
    Messages_impl &m_messages;

    /// The index of the next comment to start.
    size_t m_next_comment_index;

    /// Where the lexer is relative to the comments.
    Comment_state m_comment_state;

    /// What the lexer reads inside the current comment.
    Lexer_state m_state;

    /// The comment that is read, nullptr before the first one.
    Comment const *m_comment;

    /// The first character of the text of the current comment.
    char const *m_text_begin;

    /// Behind the last character of the text of the current comment.
    char const *m_text_end;

    /// Behind the last character of the current comment that is lexed. This is the end of the line
    /// of a line comment and the "*" of the "*/" of a block comment.
    char const *m_end;

    /// True if the current comment is a block comment that has its "*/".
    bool m_is_block_terminated;

    /// The next character that is lexed.
    char const *m_ptr;

    /// While in a verbatim block: the marker character that the end command must have.
    char m_verbatim_marker_char;

    /// While in a verbatim block: the command that ends the block.
    Command_info const *m_verbatim_end_command;

    /// The position of the character at m_cursor_ptr.
    char const *m_cursor_ptr;
    int         m_cursor_line;
    int         m_cursor_column;
};

}  // doc
}  // mdl
}  // mi

#endif
