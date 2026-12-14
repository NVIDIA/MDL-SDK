/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *
 * Portions of this file are derived from the comment lexer of the LLVM Project
 * (clang/include/clang/AST/CommentLexer.h and clang/lib/AST/CommentLexer.cpp),
 * under the Apache License v2.0 with LLVM Exceptions, see https://llvm.org/LICENSE.txt
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *****************************************************************************/

#include "pch.h"

#include <cstring>

#include "compilercore_doxygen_lexer.h"
#include "compilercore_doxygen_commands.h"
#include "compilercore_errors.h"
#include "compilercore_messages.h"

namespace mi {
namespace mdl {
namespace doc {

namespace {

/// Check if a character is white space that does not end a line.
bool is_horizontal_whitespace(char c)
{
    return c == ' ' || c == '\t' || c == '\f' || c == '\v';
}

/// Check if a character ends a line.
bool is_vertical_whitespace(char c)
{
    return c == '\n' || c == '\r';
}

/// Check if a character is a letter.
bool is_letter(char c)
{
    return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
}

/// Check if a character can be the first character of a command name.
bool is_command_name_start_character(char c)
{
    return is_letter(c);
}

/// Check if a character can be a character of a command name.
bool is_command_name_character(char c)
{
    return is_letter(c) || (c >= '0' && c <= '9') || c == '_';
}

/// Check if a byte is a continuation byte of a character that is encoded in UTF-8.
bool is_continuation_byte(char c)
{
    return (static_cast<unsigned char>(c) & 0xC0) == 0x80;
}

/// Check if a character that was read ends a line.
///
/// The rule is the one of the scanner: a line feed ends a line, and so does a carriage return that
/// is not followed by a line feed.
///
/// \param c         the character
/// \param next      the character after c
/// \param text_end  behind the last character of the text
bool ends_line(char c, char const *next, char const *text_end)
{
    if (c == '\n') {
        return true;
    }
    return c == '\r' && !(next < text_end && *next == '\n');
}

/// Get the first character in [begin, end) that ends a line.
///
/// \return that character or end
char const *find_newline(char const *begin, char const *end)
{
    for (; begin != end; ++begin) {
        if (is_vertical_whitespace(*begin)) {
            return begin;
        }
    }
    return end;
}

/// Skip a line break, which is "\n", "\r" or "\r\n".
///
/// \param begin  the line break, or end
/// \param end    behind the last character that can be skipped
char const *skip_newline(char const *begin, char const *end)
{
    if (begin == end) {
        return begin;
    }

    if (*begin == '\n') {
        return begin + 1;
    }

    MDL_ASSERT(*begin == '\r');
    ++begin;
    if (begin != end && *begin == '\n') {
        ++begin;
    }
    return begin;
}

/// Skip the characters of a command name.
char const *skip_command_name(char const *begin, char const *end)
{
    for (; begin != end; ++begin) {
        if (!is_command_name_character(*begin)) {
            return begin;
        }
    }
    return end;
}

/// Check if [begin, end) is empty or has only white space.
bool is_whitespace_only(char const *begin, char const *end)
{
    for (; begin != end; ++begin) {
        if (!is_horizontal_whitespace(*begin) && !is_vertical_whitespace(*begin)) {
            return false;
        }
    }
    return true;
}

/// Check if a character ends a text token, because something else can start here.
bool ends_text(char c)
{
    return c == '\n' || c == '\r' || c == '\\' || c == '@' || c == '"';
}

/// Check if a character after a backslash or an at sign is escaped, like in "\\" or "\@", which
/// then means the character itself.
bool is_escapable(char c)
{
    switch (c) {
    case '\\':
    case '@':
    case '&':
    case '$':
    case '#':
    case '<':
    case '>':
    case '%':
    case '"':
    case '.':
    case ':':
        return true;
    default:
        return false;
    }
}

/// Check if a character after the command "f" makes a command of the LaTeX formula commands
/// \f$ \f( \f) \f[ \f] \f{ \f}.
bool is_formula_character(char c)
{
    return c == '$' || c == '(' || c == ')' || c == '[' || c == ']' || c == '{' || c == '}';
}

/// Get the position behind the text of a block comment, which is the "*" of its "*/".
///
/// \param length  the length of the text of the comment
/// \param text    the text of the comment
size_t get_block_text_end(char const *text, size_t length)
{
    if (length >= 4 && text[length - 2] == '*' && text[length - 1] == '/') {
        return length - 2;
    }
    // not terminated
    return length;
}

}  // anonymous

// Look at the first characters of a comment and decide if it is a Doxygen comment.
Doxygen_marker find_doxygen_marker(Comment const &comment)
{
    char const   *text   = comment.get_text();
    size_t const length  = comment.get_text_length();

    if (length < 2) {
        return Doxygen_marker(DCK_ORDINARY, 0);
    }

    // the length of the comment delimiter and the Doxygen marker, if there is one
    size_t marker_length = 0;
    // the position of the end of the text, the characters after that are not text
    size_t text_end = length;

    if (comment.get_kind() == Comment::CK_LINE) {
        if (length >= 3) {
            if (text[2] == '/') {
                // "///" but not "////"
                if (length < 4 || text[3] != '/') {
                    marker_length = 3;
                }
            } else if (text[2] == '!') {
                marker_length = 3;
            }
        }
    } else {
        text_end = get_block_text_end(text, length);

        if (length >= 3 && text[2] == '*') {
            // "/**" but neither "/***" nor "/**/"
            if (length < 4 || (text[3] != '*' && text[3] != '/')) {
                marker_length = 3;
            }
        } else if (length >= 3 && text[2] == '!') {
            marker_length = 3;
        }
    }

    if (marker_length == 0) {
        return Doxygen_marker(DCK_ORDINARY, 2);
    }

    // the "<" makes it a trailing comment
    if (marker_length < text_end && text[marker_length] == '<') {
        return Doxygen_marker(DCK_TRAILING, marker_length + 1);
    }
    return Doxygen_marker(DCK_DOCUMENTATION, marker_length);
}

// Constructor.
Doxygen_lexer::Doxygen_lexer(
    IAllocator               *alloc,
    Array_ref<Comment> const &comments,
    Messages_impl            &messages)
: m_alloc(alloc)
, m_comments(comments)
, m_messages(messages)
, m_next_comment_index(0)
, m_comment_state(CS_BEFORE_COMMENT)
, m_state(LS_NORMAL)
, m_comment(nullptr)
, m_text_begin(nullptr)
, m_text_end(nullptr)
, m_end(nullptr)
, m_is_block_terminated(false)
, m_ptr(nullptr)
, m_verbatim_marker_char('\\')
, m_verbatim_end_command(nullptr)
, m_cursor_ptr(nullptr)
, m_cursor_line(0)
, m_cursor_column(0)
{
}

// Start reading a comment.
void Doxygen_lexer::start_comment(Comment const &comment)
{
    Doxygen_marker const marker = find_doxygen_marker(comment);

    m_comment    = &comment;
    m_text_begin = comment.get_text();
    m_text_end   = m_text_begin + comment.get_text_length();

    if (comment.get_kind() == Comment::CK_LINE) {
        m_comment_state       = CS_INSIDE_LINE_COMMENT;
        m_is_block_terminated = false;

        // the carriage return of a line break with carriage return and line feed is no text
        m_end = m_text_end;
        if (m_end != m_text_begin && m_end[-1] == '\r') {
            --m_end;
        }

        // a verbatim block goes on over the line comments, anything else ends with the line
        switch (m_state) {
        case LS_VERBATIM_BLOCK_FIRST_LINE:
        case LS_VERBATIM_BLOCK_BODY:
            break;
        case LS_NORMAL:
        case LS_VERBATIM_LINE_TEXT:
            m_state = LS_NORMAL;
            break;
        }
    } else {
        m_comment_state = CS_INSIDE_BLOCK_COMMENT;
        m_state         = LS_NORMAL;

        size_t const length = comment.get_text_length();
        size_t const end    = get_block_text_end(m_text_begin, length);

        m_is_block_terminated = end != length;
        m_end                 = m_text_begin + end;
    }

    // skip the delimiter and marker, but never read behind the text
    m_ptr = m_text_begin + marker.get_length();
    if (m_ptr > m_end) {
        m_ptr = m_end;
    }

    m_cursor_ptr    = m_text_begin;
    m_cursor_line   = comment.get_begin_line();
    m_cursor_column = comment.get_begin_column();
}

// Get the range of the characters [begin, end) of the current comment.
Source_range Doxygen_lexer::make_range(char const *begin, char const *end)
{
    MDL_ASSERT(m_comment != nullptr);
    MDL_ASSERT(m_text_begin <= begin && begin <= end && end <= m_text_end);

    int const begin_offset = m_comment->get_begin_offset() + static_cast<int>(begin - m_text_begin);

    move_cursor_to(begin);
    int const begin_line   = m_cursor_line;
    int const begin_column = m_cursor_column;

    if (begin == end) {
        // an empty range ends where it begins
        return Source_range(
            begin_offset, begin_offset, begin_line, begin_column, begin_line, begin_column);
    }

    // the end is the position of the last character, which is the first byte of it
    char const *last = end - 1;
    while (last > begin && is_continuation_byte(*last)) {
        --last;
    }
    move_cursor_to(last);

    return Source_range(
        begin_offset,
        begin_offset + static_cast<int>(end - begin),
        begin_line,
        begin_column,
        m_cursor_line,
        m_cursor_column);
}

// Move the cursor forward.
void Doxygen_lexer::move_cursor_to(char const *ptr)
{
    MDL_ASSERT(m_cursor_ptr <= ptr && ptr <= m_text_end);

    while (m_cursor_ptr < ptr) {
        char const current = *m_cursor_ptr;
        ++m_cursor_ptr;

        if (ends_line(current, m_cursor_ptr, m_text_end)) {
            ++m_cursor_line;
            m_cursor_column = 1;
        } else if (!is_continuation_byte(current)) {
            // columns count characters, not bytes
            ++m_cursor_column;
        }
    }
}

// Get the range of an empty token behind the current comment.
Source_range Doxygen_lexer::make_range_behind_comment() const
{
    if (m_comment == nullptr) {
        return Source_range::invalid();
    }

    int const offset = m_comment->get_end_offset();
    int const line   = m_comment->get_end_line();
    int const column = m_comment->get_end_column() + 1;
    return Source_range(offset, offset, line, column, line, column);
}

// Make a token of the text characters [begin, end) and continue behind it.
Doxygen_token Doxygen_lexer::make_text_token(char const *begin, char const *end)
{
    Source_range const range = make_range(begin, end);
    m_ptr = end;
    return Doxygen_token(DTK_TEXT, range, Text_ref(begin, static_cast<size_t>(end - begin)));
}

// Skip the leading white space and "*" of a line of a block comment.
void Doxygen_lexer::skip_line_starting_decorations()
{
    MDL_ASSERT(m_comment_state == CS_INSIDE_BLOCK_COMMENT);

    if (m_ptr == m_end) {
        return;
    }

    char const *ptr = m_ptr;
    while (is_horizontal_whitespace(*ptr)) {
        ++ptr;
        if (ptr == m_end) {
            // a "*" here is the one of "*/"
            return;
        }
    }
    if (*ptr == '*') {
        m_ptr = ptr + 1;
    }
}

// Skip over text that is not a command.
char const *Doxygen_lexer::skip_text_token() const
{
    char const *ptr = m_ptr;
    MDL_ASSERT(ptr < m_end);

    while (true) {
        char const *stop = ptr;
        while (stop != m_end && !ends_text(*stop)) {
            ++stop;
        }
        if (stop == m_end || *stop != '"') {
            return stop;
        }

        // Doxygen does not recognize any commands in a one-line double quotation. If there is no
        // closing quotation mark, pretend it never began.
        ptr = stop + 1;

        char const *closing = ptr;
        while (closing != m_end && !is_vertical_whitespace(*closing) && *closing != '"') {
            ++closing;
        }
        if (closing != m_end && *closing == '"') {
            ptr = closing + 1;
        }
    }
}

// Get the next token.
Doxygen_token Doxygen_lexer::lex()
{
    while (true) {
        switch (m_comment_state) {
        case CS_BEFORE_COMMENT:
            if (m_next_comment_index == m_comments.size()) {
                return Doxygen_token(DTK_EOF, make_range_behind_comment());
            }
            start_comment(m_comments[m_next_comment_index]);
            ++m_next_comment_index;
            break;

        case CS_BETWEEN_COMMENTS:
            // Consecutive comments are separated by a line break. There are two of them between
            // two block comments: one is created after the block comment, see below.
            m_comment_state = CS_BEFORE_COMMENT;
            return Doxygen_token(DTK_NEWLINE, make_range_behind_comment());

        case CS_INSIDE_LINE_COMMENT:
            if (m_ptr != m_end) {
                return lex_comment_text();
            }
            // there is no line break after a line comment, it is not part of it
            m_comment_state = CS_BETWEEN_COMMENTS;
            break;

        case CS_INSIDE_BLOCK_COMMENT:
            if (m_ptr != m_end) {
                return lex_comment_text();
            }
            if (m_is_block_terminated) {
                // skip the "*/"
                m_ptr = m_end + 2;
            }
            // create a line break just after a block comment, there may be none in the source
            m_comment_state = CS_BETWEEN_COMMENTS;
            return Doxygen_token(DTK_NEWLINE, make_range_behind_comment());
        }
    }
}

// Lex a token inside a comment.
Doxygen_token Doxygen_lexer::lex_comment_text()
{
    MDL_ASSERT(m_comment_state == CS_INSIDE_LINE_COMMENT ||
        m_comment_state == CS_INSIDE_BLOCK_COMMENT);
    MDL_ASSERT(m_ptr < m_end);

    switch (m_state) {
    case LS_NORMAL:
        break;
    case LS_VERBATIM_BLOCK_FIRST_LINE:
        return lex_verbatim_block_first_line();
    case LS_VERBATIM_BLOCK_BODY:
        return lex_verbatim_block_body();
    case LS_VERBATIM_LINE_TEXT:
        return lex_verbatim_line_text();
    }

    char const *begin = m_ptr;
    switch (*begin) {
    case '\\':
    case '@':
        return lex_command();

    case '\n':
    case '\r':
        {
            char const *end = skip_newline(begin, m_end);
            Source_range const range = make_range(begin, end);
            m_ptr = end;

            if (m_comment_state == CS_INSIDE_BLOCK_COMMENT) {
                skip_line_starting_decorations();
            }
            return Doxygen_token(DTK_NEWLINE, range);
        }

    default:
        return make_text_token(begin, skip_text_token());
    }
}

// Lex a command or the escaped character after a backslash or at sign.
Doxygen_token Doxygen_lexer::lex_command()
{
    char const *begin = m_ptr;
    MDL_ASSERT(*begin == '\\' || *begin == '@');

    // Commands that start with a backslash and commands that start with an at sign have equivalent
    // semantics, but the tree keeps the syntax that was used.
    Command_marker const marker = (*begin == '@') ? CM_AT : CM_BACKSLASH;

    char const *ptr = begin + 1;
    if (ptr == m_end) {
        // a marker at the end is text
        return make_text_token(begin, ptr);
    }

    char const c = *ptr;
    if (is_escapable(c)) {
        // This is one of the escape sequences \\ \@ \& \$ and so on, the text is the character.
        ++ptr;
        if (c == ':' && ptr != m_end && *ptr == ':') {
            // This is the \:: escape sequence.
            ++ptr;
        }
        Source_range const range = make_range(begin, ptr);
        m_ptr = ptr;
        return Doxygen_token(
            DTK_TEXT, range, Text_ref(begin + 1, static_cast<size_t>(ptr - (begin + 1))));
    }

    // do not make commands without a name
    if (!is_command_name_start_character(c)) {
        return make_text_token(begin, ptr);
    }

    ptr = skip_command_name(ptr, m_end);
    size_t length = static_cast<size_t>(ptr - (begin + 1));

    // Hardcoded support for the LaTeX formula commands \f$ \f( \f) \f[ \f] \f{ \f} as a single
    // command.
    if (length == 1 && ptr[-1] == 'f' && ptr != m_end && is_formula_character(*ptr)) {
        ++ptr;
        ++length;
    }

    Text_ref const name(begin + 1, length);

    // The range of the command is made once: the characters must be requested in the order of the
    // text, and a command with a suggestion goes on as if it was written correctly.
    Source_range const range = make_range(begin, ptr);

    Command_info const *command = find_doxygen_command(name);
    if (command == nullptr) {
        Command_info const *suggestion = find_similar_doxygen_command(m_alloc, name);

        report_unknown_command(range, marker, name, suggestion);
        if (suggestion == nullptr) {
            m_ptr = ptr;
            return Doxygen_token(DTK_UNKNOWN_COMMAND, range, marker, name);
        }
        // go on as if the command was written correctly
        command = suggestion;
    }

    if (command->is_verbatim_block_command()) {
        return setup_and_lex_verbatim_block(range, ptr, marker, command);
    }
    if (command->is_verbatim_line_command()) {
        return setup_and_lex_verbatim_line(range, ptr, marker, command);
    }

    m_ptr = ptr;
    return Doxygen_token(DTK_COMMAND, range, marker, command);
}

// Lex the start of a verbatim block.
Doxygen_token Doxygen_lexer::setup_and_lex_verbatim_block(
    Source_range const &range,
    char const         *command_end,
    Command_marker     marker,
    Command_info const *command)
{
    MDL_ASSERT(command->is_verbatim_block_command());

    char const *begin = m_ptr;

    m_verbatim_marker_char = *begin;

    char const *end_name = command->get_end_name();
    m_verbatim_end_command = find_doxygen_command(Text_ref(end_name, strlen(end_name)));
    MDL_ASSERT(m_verbatim_end_command != nullptr && "verbatim block without end command");

    m_ptr = command_end;

    // If there is a line break after the opening command, skip it, so that there is no line of
    // the block with empty text.
    if (m_ptr != m_end && is_vertical_whitespace(*m_ptr)) {
        m_ptr   = skip_newline(m_ptr, m_end);
        m_state = LS_VERBATIM_BLOCK_BODY;
    } else {
        m_state = LS_VERBATIM_BLOCK_FIRST_LINE;
    }
    return Doxygen_token(DTK_VERBATIM_BLOCK_BEGIN, range, marker, command);
}

// Find the command that ends the current verbatim block in [begin, end).
char const *Doxygen_lexer::find_verbatim_block_end(char const *begin, char const *end) const
{
    char const *name        = m_verbatim_end_command->get_name();
    size_t const name_length = strlen(name);

    for (; begin != end; ++begin) {
        // the end command needs the same marker as the opening command
        if (*begin == m_verbatim_marker_char &&
            static_cast<size_t>(end - begin) > name_length &&
            strncmp(begin + 1, name, name_length) == 0) {
            return begin;
        }
    }
    return nullptr;
}

// Lex the first line of a verbatim block, or any line that can contain the end command.
Doxygen_token Doxygen_lexer::lex_verbatim_block_first_line()
{
    while (true) {
        MDL_ASSERT(m_ptr < m_end);

        // extract the current line and look for the end command in it
        char const *newline     = find_newline(m_ptr, m_end);
        char const *end_command = find_verbatim_block_end(m_ptr, newline);

        char const *text_end;
        char const *next_line;
        if (end_command == nullptr) {
            // the current line is completely verbatim
            text_end  = newline;
            next_line = skip_newline(newline, m_end);
        } else if (end_command == m_ptr) {
            // the current line starts with the end command
            size_t const name_length = strlen(m_verbatim_end_command->get_name());
            char const   *end        = m_ptr + 1 + name_length;

            Command_marker const marker = (*m_ptr == '@') ? CM_AT : CM_BACKSLASH;
            Source_range const   range  = make_range(m_ptr, end);
            m_ptr   = end;
            m_state = LS_NORMAL;
            return Doxygen_token(DTK_VERBATIM_BLOCK_END, range, marker, m_verbatim_end_command);
        } else {
            // there is some text, followed by the end command, extract the text first
            text_end  = end_command;
            next_line = end_command;

            // if there is only white space before the end command, skip it
            if (is_whitespace_only(m_ptr, text_end)) {
                m_ptr = text_end;
                continue;
            }
        }

        Source_range const range = make_range(m_ptr, text_end);
        Text_ref const     text(m_ptr, static_cast<size_t>(text_end - m_ptr));

        m_ptr   = next_line;
        m_state = LS_VERBATIM_BLOCK_BODY;
        return Doxygen_token(DTK_VERBATIM_BLOCK_LINE, range, text);
    }
}

// Lex a line of a verbatim block.
Doxygen_token Doxygen_lexer::lex_verbatim_block_body()
{
    MDL_ASSERT(m_state == LS_VERBATIM_BLOCK_BODY);

    if (m_comment_state == CS_INSIDE_BLOCK_COMMENT) {
        skip_line_starting_decorations();
    }

    if (m_ptr == m_end) {
        // the last line, before the end of the comment
        Source_range const range = make_range(m_ptr, m_ptr);
        return Doxygen_token(DTK_VERBATIM_BLOCK_LINE, range, Text_ref(m_ptr, 0));
    }

    return lex_verbatim_block_first_line();
}

// Lex the start of a verbatim line command.
Doxygen_token Doxygen_lexer::setup_and_lex_verbatim_line(
    Source_range const &range,
    char const         *command_end,
    Command_marker     marker,
    Command_info const *command)
{
    MDL_ASSERT(command->is_verbatim_line_command());

    m_ptr   = command_end;
    m_state = LS_VERBATIM_LINE_TEXT;
    return Doxygen_token(DTK_VERBATIM_LINE_NAME, range, marker, command);
}

// Lex the text of a verbatim line command.
Doxygen_token Doxygen_lexer::lex_verbatim_line_text()
{
    MDL_ASSERT(m_state == LS_VERBATIM_LINE_TEXT);

    // extract the current line
    char const *newline = find_newline(m_ptr, m_end);

    Source_range const range = make_range(m_ptr, newline);
    Text_ref const     text(m_ptr, static_cast<size_t>(newline - m_ptr));

    m_ptr   = newline;
    m_state = LS_NORMAL;
    return Doxygen_token(DTK_VERBATIM_LINE_TEXT, range, text);
}

// Report a command that is not known to Doxygen.
void Doxygen_lexer::report_unknown_command(
    Source_range const &range,
    Command_marker     marker,
    Text_ref const     &name,
    Command_info const *suggestion)
{
    char const marker_char = (marker == CM_AT) ? '@' : '\\';

    string spelling(m_alloc);
    spelling += marker_char;
    spelling.append(name.data(), name.size());

    Error_params params(m_alloc);
    params.add(spelling);

    int code = UNKNOWN_DOC_COMMENT_COMMAND;

    // keep the suggestion alive until the message was formatted
    string suggested_spelling(m_alloc);
    if (suggestion != nullptr) {
        suggested_spelling += marker_char;
        suggested_spelling += suggestion->get_name();
        params.add(suggested_spelling);
        code = UNKNOWN_DOC_COMMENT_COMMAND_SUGGESTION;
    }

    string const text = m_messages.format_msg(code, 'D', params);

    Position_impl position(
        range.get_begin_line(),
        range.get_begin_column(),
        range.get_end_line(),
        range.get_end_column());
    m_messages.add_warning_message(code, 'D', /*mod_id=*/0, &position, text.c_str());
}

}  // doc
}  // mdl
}  // mi
