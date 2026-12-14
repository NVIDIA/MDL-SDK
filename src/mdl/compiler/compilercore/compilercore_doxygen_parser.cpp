/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *
 * Portions of this file are derived from the comment parser of the LLVM Project
 * (clang/lib/AST/CommentParser.cpp), and from the tree building part of its semantic analysis
 * (clang/lib/AST/CommentSema.cpp), under the Apache License v2.0 with LLVM Exceptions, see
 * https://llvm.org/LICENSE.txt
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *****************************************************************************/

#include "pch.h"

#include <cstring>

#include "compilercore_doxygen_parser.h"
#include "compilercore_doxygen_lexer.h"
#include "compilercore_errors.h"
#include "compilercore_memory_arena.h"
#include "compilercore_messages.h"

namespace mi {
namespace mdl {
namespace doc {

namespace {

/// Check if a character is white space.
bool is_whitespace(char c)
{
    return c == ' ' || c == '\t' || c == '\f' || c == '\v' || c == '\n' || c == '\r';
}

/// Check if a text consists of white space only.
bool is_whitespace(Text_ref const &text)
{
    for (size_t i = 0, end = text.size(); i < end; ++i) {
        if (!is_whitespace(text[i])) {
            return false;
        }
    }
    return true;
}

/// Check if a byte is a continuation byte of a character that is encoded in UTF-8.
bool is_continuation_byte(char c)
{
    return (static_cast<unsigned char>(c) & 0xC0) == 0x80;
}

/// Count the characters (code points) in the first bytes of a text.
///
/// \param text        the text
/// \param byte_count  the number of bytes to look at
size_t count_code_points(
    char const *text,
    size_t     byte_count)
{
    size_t count = 0;
    for (size_t i = 0; i < byte_count; ++i) {
        if (!is_continuation_byte(text[i])) {
            ++count;
        }
    }
    return count;
}

/// Get the index behind the character that starts at an index of a text.
///
/// \param text   the text
/// \param index  the index of the first byte of a character
size_t get_character_end(
    Text_ref const &text,
    size_t         index)
{
    size_t end  = index + 1;
    size_t size = text.size();
    while (end < size && is_continuation_byte(text[end])) {
        ++end;
    }
    return end;
}

/// Get the range of the bytes [begin, end) of the text of a text token.
///
/// \param token  a token with a text, the text of the token must not contain a line break
/// \param begin  the index of the first byte, at the begin of a character
/// \param end    the index behind the last byte, at the end of a character
Source_range get_range_in_text_token(
    Doxygen_token const &token,
    size_t              begin,
    size_t              end)
{
    Source_range const &token_range = token.get_range();
    Text_ref const     &text        = token.get_text();
    MDL_ASSERT(begin <= end && end <= text.size());

    // The text of a token is as long as its range, with one exception: an escaped character is
    // a token of the character, but the range includes the backslash ("\@" has the text "@").
    size_t const range_length = static_cast<size_t>(
        token_range.get_end_offset() - token_range.get_begin_offset());
    if (range_length != text.size()) {
        return token_range;
    }

    int const line         = token_range.get_begin_line();
    int const begin_offset = token_range.get_begin_offset() + static_cast<int>(begin);
    int const begin_column = token_range.get_begin_column() +
        static_cast<int>(count_code_points(text.data(), begin));

    if (begin == end) {
        // an empty range ends where it begins
        return Source_range(begin_offset, begin_offset, line, begin_column, line, begin_column);
    }

    // the end is the position of the last character, which is the first byte of it
    size_t last = end - 1;
    while (last > begin && is_continuation_byte(text[last])) {
        --last;
    }
    int const end_offset = token_range.get_begin_offset() + static_cast<int>(end);
    int const end_column = token_range.get_begin_column() +
        static_cast<int>(count_code_points(text.data(), last));

    return Source_range(begin_offset, end_offset, line, begin_column, line, end_column);
}

/// Copy a text to the arena.
///
/// \param builder  the builder of the arena
/// \param text     the first character of the text
/// \param length   the number of bytes of the text
Text_ref copy_text(
    Arena_builder &builder,
    char const    *text,
    size_t        length)
{
    if (length == 0) {
        return Text_ref("", 0);
    }
    char *copy = builder.alloc<char>(length);
    memcpy(copy, text, length);
    return Text_ref(copy, length);
}

/// Copy a text to the arena and add a zero terminator.
///
/// \param builder  the builder of the arena
/// \param text     the first character of the text
/// \param length   the number of bytes of the text
char const *copy_zero_terminated_text(
    Arena_builder &builder,
    char const    *text,
    size_t        length)
{
    char *copy = builder.alloc<char>(length + 1);
    memcpy(copy, text, length);
    copy[length] = '\0';
    return copy;
}

/// Copy the elements of a vector to the arena.
///
/// \param builder  the builder of the arena
/// \param items    the elements
template<typename T>
Array_ref<T> copy_array(
    Arena_builder                  &builder,
    typename vector<T>::Type const &items)
{
    if (items.empty()) {
        return Array_ref<T>();
    }

    T *copy = builder.alloc<T>(items.size());
    for (size_t i = 0, n = items.size(); i < n;++i) {
        new (&copy[i]) T(items[i]);
    }
    return Array_ref<T>(copy, items.size());
}

/// Get the character that starts a command.
char get_marker_char(Command_marker marker)
{
    return marker == CM_AT ? '@' : '\\';
}

/// Get the way a command is rendered.
Inline_command_render_kind get_render_kind(Command_info const &command)
{
    char const *name = command.get_name();

    if (strcmp(name, "b") == 0) {
        return ICRK_BOLD;
    }
    if (strcmp(name, "c") == 0 || strcmp(name, "p") == 0) {
        return ICRK_MONOSPACED;
    }
    if (strcmp(name, "a") == 0 || strcmp(name, "e") == 0 || strcmp(name, "em") == 0) {
        return ICRK_EMPHASIZED;
    }
    if (strcmp(name, "anchor") == 0) {
        return ICRK_ANCHOR;
    }
    return ICRK_NORMAL;
}

/// The tokens of a lexer, with look-ahead.
///
/// The parser needs to look at the tokens behind the current one, and the retokenizer gives back
/// tokens that it did not use.
class Token_stream {
public:
    /// Constructor.
    ///
    /// \param alloc  the allocator
    /// \param lexer  the lexer that delivers the tokens
    Token_stream(
        IAllocator    *alloc,
        Doxygen_lexer &lexer)
    : m_lexer(lexer)
    , m_tokens(alloc)
    , m_head(0)
    {
    }

    /// Get a token, without consuming it.
    ///
    /// \param index  0 for the current token, 1 for the one behind it, and so on
    Doxygen_token peek(size_t index)
    {
        while (m_tokens.size() <= m_head + index) {
            m_tokens.push_back(m_lexer.lex());
        }
        return m_tokens[m_head + index];
    }

    /// Consume the current token.
    void consume()
    {
        peek(0);
        ++m_head;
        if (m_head == m_tokens.size()) {
            m_tokens.clear();
            m_head = 0;
        }
    }

    /// Make a token the current one, the former current token is behind it.
    ///
    /// \param token  the token
    void put_back(Doxygen_token const &token)
    {
        if (m_head > 0) {
            --m_head;
            m_tokens[m_head] = token;
        } else {
            m_tokens.insert(m_tokens.begin(), token);
        }
    }

private:
    // non copyable
    Token_stream(Token_stream const &) MDL_DELETED_FUNCTION;
    Token_stream &operator=(Token_stream const &) MDL_DELETED_FUNCTION;

private:
    /// The lexer.
    Doxygen_lexer &m_lexer;

    /// The tokens that were read, from m_head on these are the ones that are not consumed.
    vector<Doxygen_token>::Type m_tokens;

    /// The index of the current token.
    size_t m_head;
};

/// A position in the texts of the tokens that a Text_retokenizer has fetched.
class Text_cursor {
public:
    /// Constructor.
    ///
    /// \param token_index  the index of the token
    /// \param char_index   the index of a byte in the text of the token
    Text_cursor(
        size_t token_index,
        size_t char_index)
    : m_token_index(token_index)
    , m_char_index(char_index)
    {
    }

    /// Get the index of the token.
    size_t get_token_index() const { return m_token_index; }

    /// Get the index of the byte in the text of the token.
    size_t get_char_index() const { return m_char_index; }

private:
    size_t m_token_index;
    size_t m_char_index;
};

/// A text token that was fetched by a Text_retokenizer, and the line break in front of it if the
/// retokenizer skipped one.
class Fetched_token {
public:
    /// Constructor for a token that had no line break in front of it.
    ///
    /// \param token  the text token
    explicit Fetched_token(Doxygen_token const &token)
    : m_token(token)
    , m_has_newline(false)
    , m_newline(DTK_NEWLINE, Source_range::invalid())
    {
    }

    /// Constructor for a token that had a line break in front of it.
    ///
    /// \param token    the text token
    /// \param newline  the line break in front of the token
    Fetched_token(
        Doxygen_token const &token,
        Doxygen_token const &newline)
    : m_token(token)
    , m_has_newline(true)
    , m_newline(newline)
    {
    }

    /// Get the text token.
    Doxygen_token const &get_token() const { return m_token; }

    /// Returns true if a line break in front of this token was skipped.
    bool has_newline() const { return m_has_newline; }

    /// Get the line break in front of this token, only if has_newline().
    Doxygen_token const &get_newline() const { return m_newline; }

private:
    Doxygen_token m_token;
    bool          m_has_newline;
    Doxygen_token m_newline;
};

/// The characters of a word that is read by the retokenizer, with the position of the first
/// and of the last character.
class Word_collector {
public:
    /// Constructor.
    ///
    /// \param alloc  the allocator
    explicit Word_collector(IAllocator *alloc)
    : m_text(alloc)
    , m_first(0, 0)
    , m_last(0, 0)
    , m_before_last(0, 0)
    {
    }

    /// Append a character.
    ///
    /// \param c      the character
    /// \param where  the position of the character
    void append(
        char              c,
        Text_cursor const &where)
    {
        if (m_text.empty()) {
            m_first = where;
        }
        m_before_last = m_last;
        m_last = where;
        m_text += c;
    }

    /// Remove the last character.
    void remove_last_char()
    {
        m_text.pop_back();
        m_last = m_before_last;
    }

    /// Returns true if the word has no characters.
    bool empty() const { return m_text.empty(); }

    /// Get the text of the word.
    string const &get_text() const { return m_text; }

    /// Get the position of the first character.
    Text_cursor const &get_first() const { return m_first; }

    /// Get the position of the last character.
    Text_cursor const &get_last() const { return m_last; }

private:
    string      m_text;
    Text_cursor m_first;
    Text_cursor m_last;
    Text_cursor m_before_last;
};

/// Reads the arguments of a command from the text tokens that follow the command.
///
/// This is the retokenizer of Clang's parser. The lexer splits the text of a comment into tokens
/// at commands and at line breaks, but the arguments of a command are words that need not be in
/// one token, and a word can be in the next line. The retokenizer fetches the text tokens that
/// follow the command, one by one as it needs them, reads words and other sequences of characters
/// from their texts, and gives back the rest at the end.
///
/// Different from Clang: if the retokenizer has skipped a line break in front of a token and the
/// token is given back, the line break is given back too. Otherwise a paragraph would not end
/// at a blank line behind an inline command, and the inline command would not know that a line
/// break follows it.
class Text_retokenizer {
public:
    /// Constructor.
    ///
    /// \param alloc    the allocator
    /// \param builder  the builder of the arena, receives the texts of the arguments
    /// \param stream   the tokens, the command must already be consumed
    Text_retokenizer(
        IAllocator     *alloc,
        Arena_builder &builder,
        Token_stream   &stream)
    : m_alloc(alloc)
    , m_builder(builder)
    , m_stream(stream)
    , m_fetched(alloc)
    , m_no_more_interesting_tokens(false)
    , m_token_index(0)
    , m_char_index(0)
    {
        add_token();
    }

    /// Read a word, a sequence of characters that are not white space. A ':' at its end is not
    /// part of the word.
    ///
    /// \param args  receives the word as an argument
    ///
    /// \return true if there was a word
    bool lex_word(vector<Argument>::Type &args)
    {
        if (is_end()) {
            return false;
        }

        Text_cursor const saved = save();
        consume_whitespace();

        Word_collector word(m_alloc);
        while (!is_end()) {
            char const c = peek();
            if (is_whitespace(c)) {
                break;
            }
            word.append(c, save());
            consume_char();
        }

        if (!word.empty() && word.get_text().back() == ':') {
            word.remove_last_char();
        }
        return finish_argument(word, saved, args);
    }

    /// Read a type, for the exceptions of a "\throws". It is a word, but it can contain "<...>"
    /// with white space in it. The white space behind the type is consumed too.
    ///
    /// \param args  receives the type as an argument
    ///
    /// \return true if there was a type
    bool lex_type(vector<Argument>::Type &args)
    {
        if (is_end()) {
            return false;
        }

        Text_cursor const saved = save();
        consume_whitespace();

        Word_collector word(m_alloc);
        while (!is_end()) {
            char const c = peek();
            if (is_whitespace(c)) {
                consume_char();
                break;
            }
            if (c == '<') {
                if (!lex_template(word)) {
                    restore(saved);
                    return false;
                }
            } else {
                word.append(c, save());
                consume_char();
            }
        }
        return finish_argument(word, saved, args);
    }

    /// Read a sequence of characters that starts with a given one and ends with another.
    ///
    /// \param open   the first character
    /// \param close  the last character
    /// \param args   receives the sequence including both characters as an argument
    ///
    /// \return true if there was such a sequence
    bool lex_delimited_sequence(
        char                  open,
        char                  close,
        vector<Argument>::Type &args)
    {
        if (is_end()) {
            return false;
        }

        Text_cursor const saved = save();
        consume_whitespace();

        Word_collector word(m_alloc);
        bool is_error = false;
        if (!is_end()) {
            char const c = peek();
            if (c == open) {
                word.append(c, save());
                consume_char();
            } else {
                is_error = true;
            }
        }

        char last_char = '\0';
        while (!is_error && !is_end()) {
            last_char = peek();
            word.append(last_char, save());
            consume_char();
            if (last_char == close) {
                break;
            }
        }
        if (!is_error && last_char != close) {
            is_error = true;
        }

        if (is_error) {
            restore(saved);
            return false;
        }
        return finish_argument(word, saved, args);
    }

    /// Read the heading of a "\par": the rest of the line behind the command.
    ///
    /// \param command_line  the line of the command
    /// \param args          receives the heading as an argument
    ///
    /// \return true if there was a heading
    bool lex_par_heading(
        int                    command_line,
        vector<Argument>::Type &args)
    {
        if (is_end()) {
            return false;
        }

        Text_cursor const saved = save();
        consume_whitespace();

        // the heading must start in the line of the command
        if (is_end() || get_cursor_line(save()) != command_line) {
            restore(saved);
            return false;
        }

        // read until the end of this token, which is the end of the line or the next command
        Word_collector word(m_alloc);
        while (!is_end()) {
            word.append(peek(), save());
            bool const is_last_char_of_token = m_char_index + 1 == current_text().size();
            consume_char();
            if (is_last_char_of_token) {
                break;
            }
        }
        return finish_argument(word, saved, args);
    }

    /// Give back the tokens, or the parts of them, that were not used.
    void put_back_leftover_tokens()
    {
        if (is_end()) {
            return;
        }

        // if a token was used partially, the rest of it is a token of its own, and the first
        // token that was not touched is the one behind it
        bool const is_partial = m_char_index != 0;
        size_t const first_whole_token = is_partial ? m_token_index + 1 : m_token_index;

        for (size_t i = m_fetched.size(); i > first_whole_token; --i) {
            Fetched_token const &fetched = m_fetched[i - 1];
            m_stream.put_back(fetched.get_token());
            if (fetched.has_newline()) {
                m_stream.put_back(fetched.get_newline());
            }
        }

        if (is_partial) {
            Doxygen_token const &token = m_fetched[m_token_index].get_token();
            Text_ref const      &text  = token.get_text();
            m_stream.put_back(Doxygen_token(
                DTK_TEXT,
                get_range_in_text_token(token, m_char_index, text.size()),
                Text_ref(text.data() + m_char_index, text.size() - m_char_index)));
        }

        // everything was given back
        m_token_index = m_fetched.size();
        m_char_index  = 0;
    }

private:
    // non copyable
    Text_retokenizer(Text_retokenizer const &) MDL_DELETED_FUNCTION;
    Text_retokenizer &operator=(Text_retokenizer const &) MDL_DELETED_FUNCTION;

private:
    /// Returns true if all fetched tokens are used.
    bool is_end() const { return m_token_index >= m_fetched.size(); }

    /// Get the text of the token at the cursor.
    Text_ref const &current_text() const
    {
        return m_fetched[m_token_index].get_token().get_text();
    }

    /// Get the character at the cursor, must not be at the end.
    char peek() const
    {
        MDL_ASSERT(!is_end());
        return current_text()[m_char_index];
    }

    /// Get the position of the cursor.
    Text_cursor save() const { return Text_cursor(m_token_index, m_char_index); }

    /// Set the position of the cursor.
    void restore(Text_cursor const &cursor)
    {
        m_token_index = cursor.get_token_index();
        m_char_index  = cursor.get_char_index();
    }

    /// Get the line of a position.
    int get_cursor_line(Text_cursor const &cursor) const
    {
        Doxygen_token const &token = m_fetched[cursor.get_token_index()].get_token();
        return get_range_in_text_token(token, cursor.get_char_index(), cursor.get_char_index())
            .get_begin_line();
    }

    /// Get the range from the character at a position to the character at another position.
    Source_range get_range(
        Text_cursor const &first,
        Text_cursor const &last) const
    {
        Doxygen_token const &first_token = m_fetched[first.get_token_index()].get_token();
        Doxygen_token const &last_token  = m_fetched[last.get_token_index()].get_token();

        size_t const first_index = first.get_char_index();
        size_t const last_index  = last.get_char_index();

        Source_range const first_range = get_range_in_text_token(
            first_token, first_index, get_character_end(first_token.get_text(), first_index));
        Source_range const last_range = get_range_in_text_token(
            last_token, last_index, get_character_end(last_token.get_text(), last_index));
        return first_range.extend_to(last_range);
    }

    /// Move the cursor behind the character at the cursor.
    ///
    /// If this was the last character of the last token, the next token is fetched if it is
    /// interesting.
    void consume_char()
    {
        MDL_ASSERT(!is_end());

        ++m_char_index;
        if (m_char_index < current_text().size()) {
            return;
        }

        // the token is used up
        ++m_token_index;
        m_char_index = 0;
        if (is_end()) {
            add_token();
        }
    }

    /// Move the cursor over white space.
    void consume_whitespace()
    {
        while (!is_end() && is_whitespace(peek())) {
            consume_char();
        }
    }

    /// Fetch the next text token from the stream.
    ///
    /// A single line break between two text tokens is skipped. Everything else ends the fetching.
    ///
    /// \return false if there are no more tokens to fetch
    bool add_token()
    {
        if (m_no_more_interesting_tokens) {
            return false;
        }

        Doxygen_token const first = m_stream.peek(0);
        if (first.get_kind() == DTK_NEWLINE) {
            Doxygen_token const second = m_stream.peek(1);
            if (second.get_kind() != DTK_TEXT) {
                m_no_more_interesting_tokens = true;
                return false;
            }

            MDL_ASSERT(second.get_text().size() > 0);
            m_stream.consume();
            m_stream.consume();
            m_fetched.push_back(Fetched_token(second, first));
            return true;
        }

        if (first.get_kind() != DTK_TEXT) {
            m_no_more_interesting_tokens = true;
            return false;
        }

        MDL_ASSERT(first.get_text().size() > 0);
        m_stream.consume();
        m_fetched.push_back(Fetched_token(first));
        return true;
    }

    /// Read a template argument list "<...>" with its nested lists and add it to a word.
    ///
    /// \param word  receives the characters
    ///
    /// \return false if the list is not closed
    bool lex_template(Word_collector &word)
    {
        size_t bracket_count = 0;
        while (!is_end()) {
            char const c = peek();
            word.append(c, save());
            consume_char();

            if (c == '<') {
                ++bracket_count;
            } else if (c == '>') {
                --bracket_count;
                if (bracket_count == 0) {
                    return true;
                }
            }
        }
        return false;
    }

    /// Make an argument of a word that was read.
    ///
    /// \param word   the word
    /// \param saved  the position where reading was started, used if the word is empty
    /// \param args   receives the argument
    ///
    /// \return true if there was a word
    bool finish_argument(
        Word_collector const   &word,
        Text_cursor const      &saved,
        vector<Argument>::Type &args)
    {
        if (word.empty()) {
            restore(saved);
            return false;
        }

        string const &text = word.get_text();
        args.push_back(Argument(
            get_range(word.get_first(), word.get_last()),
            copy_text(m_builder, text.data(), text.size())));
        return true;
    }

private:
    /// The allocator.
    IAllocator *m_alloc;

    /// The builder of the arena.
    Arena_builder &m_builder;

    /// The tokens.
    Token_stream &m_stream;

    /// The text tokens that were taken from the stream.
    vector<Fetched_token>::Type m_fetched;

    /// True if there are no more tokens that could be fetched.
    bool m_no_more_interesting_tokens;

    /// The index of the token at the cursor, or the number of tokens if the cursor is at the end.
    size_t m_token_index;

    /// The index of the character in the text of the token at the cursor.
    size_t m_char_index;
};

/// Check if a text continues with a literal at a position, and skip the literal if it does.
///
/// \param text      the text
/// \param position  the position in the text, moved behind the literal if it was found
/// \param literal   the zero terminated literal
bool skip_literal(
    string const &text,
    size_t       &position,
    char const   *literal)
{
    size_t index = position;
    for (char const *c = literal; *c != '\0'; ++c) {
        if (index >= text.size() || text[index] != *c) {
            return false;
        }
        ++index;
    }
    position = index;
    return true;
}

/// Skip the white space at a position of a text.
///
/// \param text      the text
/// \param position  the position in the text, moved behind the white space
void skip_whitespace(
    string const &text,
    size_t       &position)
{
    while (position < text.size() && is_whitespace(text[position])) {
        ++position;
    }
}

/// Get a parameter direction from the text that was written, in lower case.
///
/// This follows the grammar of Doxygen: white space is allowed inside of the brackets, and a
/// direction that goes both ways is "in" and "out" in any order, with or without white space and
/// a comma between them. So "[in,out]", "[inout]", "[in out]" and "[outin]" are all the same.
///
/// \param text       the text, including the brackets
/// \param direction  receives the direction
///
/// \return true if the text is a direction
bool get_param_direction(
    string const    &text,
    Param_direction &direction)
{
    size_t position = 0;
    if (!skip_literal(text, position, "[")) {
        return false;
    }
    skip_whitespace(text, position);

    char const *other_word = nullptr;
    if (skip_literal(text, position, "in")) {
        direction  = PD_IN;
        other_word = "out";
    } else if (skip_literal(text, position, "out")) {
        direction  = PD_OUT;
        other_word = "in";
    } else {
        return false;
    }

    // The other word makes it a direction that goes both ways, the comma in front of it is
    // optional. Without the other word, there must not be a comma.
    size_t const position_after_first_word = position;
    skip_whitespace(text, position);
    skip_literal(text, position, ",");
    skip_whitespace(text, position);
    if (skip_literal(text, position, other_word)) {
        direction = PD_INOUT;
    } else {
        position = position_after_first_word;
    }

    skip_whitespace(text, position);
    return skip_literal(text, position, "]") && position == text.size();
}
/// The parser of Doxygen comments, it creates the tree.
class Doxygen_parser {
public:
    /// Constructor.
    ///
    /// \param alloc     the allocator
    /// \param arena     the arena that receives the tree
    /// \param lexer     the lexer that delivers the tokens
    /// \param messages  receives the warnings
    Doxygen_parser(
        IAllocator     *alloc,
        Memory_arena   &arena,
        Doxygen_lexer  &lexer,
        Messages_impl  &messages)
    : m_alloc(alloc)
    , m_builder(arena)
    , m_stream(alloc, lexer)
    , m_messages(messages)
    , m_unknown_commands(alloc)
    {
    }

    /// Parse all comments.
    Full_comment const *parse_full_comment()
    {
        skip_newlines();

        vector<Block_node const *>::Type blocks(m_alloc);
        while (m_stream.peek(0).get_kind() != DTK_EOF) {
            Block_node const *block = parse_block_content();
            if (block != nullptr) {
                blocks.push_back(block);
            }
            skip_newlines();
        }

        Source_range range = Source_range::invalid();
        if (!blocks.empty()) {
            range = blocks.front()->get_range().extend_to(blocks.back()->get_range());
        }
        return m_builder.create<Full_comment>(
            range, copy_array<Block_node const *>(m_builder, blocks));
    }

private:
    // non copyable
    Doxygen_parser(Doxygen_parser const &) MDL_DELETED_FUNCTION;
    Doxygen_parser &operator=(Doxygen_parser const &) MDL_DELETED_FUNCTION;

private:
    /// Consume line breaks.
    void skip_newlines()
    {
        while (m_stream.peek(0).get_kind() == DTK_NEWLINE) {
            m_stream.consume();
        }
    }

    /// Returns true if a token is a command that has a paragraph, like \brief.
    static bool is_block_command_token(Doxygen_token const &token)
    {
        return token.get_kind() == DTK_COMMAND && token.get_command()->is_block_command();
    }

    /// Returns true if the paragraph ends at the line break that is the current token.
    ///
    /// This is the case if the line break is followed by another line break or by the end, also
    /// if there is a line with white space only in between.
    bool paragraph_ends_at_newline()
    {
        MDL_ASSERT(m_stream.peek(0).get_kind() == DTK_NEWLINE);

        Doxygen_token const next = m_stream.peek(1);
        if (next.get_kind() == DTK_NEWLINE || next.get_kind() == DTK_EOF) {
            return true;
        }
        if (next.get_kind() == DTK_TEXT && is_whitespace(next.get_text())) {
            Doxygen_token const after_next = m_stream.peek(2);
            return after_next.get_kind() == DTK_NEWLINE || after_next.get_kind() == DTK_EOF;
        }
        return false;
    }

    /// Returns true if the current token is a line break inside the paragraph.
    ///
    /// This is used for the node in front of the line break, which remembers it.
    bool newline_continues_paragraph()
    {
        return m_stream.peek(0).get_kind() == DTK_NEWLINE && !paragraph_ends_at_newline();
    }

    /// Report a warning.
    ///
    /// \param code    the code of the warning
    /// \param range   the range of the warning
    /// \param params  the parameters of the message
    void report_warning(
        int                code,
        Source_range const &range,
        Error_params const &params)
    {
        string const text = m_messages.format_msg(code, 'D', params);

        Position_impl position(
            range.get_begin_line(),
            range.get_begin_column(),
            range.get_end_line(),
            range.get_end_column());
        m_messages.add_warning_message(code, 'D', /*mod_id=*/0, &position, text.c_str());
    }

    /// Get the spelling of a command token, as written.
    string get_command_spelling(Doxygen_token const &token) const
    {
        string spelling(m_alloc);
        spelling += get_marker_char(token.get_marker());
        spelling += token.get_command()->get_name();
        return spelling;
    }

    /// Make a paragraph.
    ///
    /// \param content  the inline content, can be empty
    Paragraph_node const *make_paragraph(vector<Inline_node const *>::Type const &content)
    {
        Source_range range = Source_range::invalid();
        if (!content.empty()) {
            range = content.front()->get_range().extend_to(content.back()->get_range());
        }
        return m_builder.create<Paragraph_node>(
            range, copy_array<Inline_node const *>(m_builder, content));
    }

    /// Make a paragraph without content.
    Paragraph_node const *make_empty_paragraph()
    {
        vector<Inline_node const *>::Type content(m_alloc);
        return make_paragraph(content);
    }

    /// Get the descriptor of a command that is not known, there is one for each name.
    ///
    /// \param name  the name of the command without its marker
    Command_info const *get_unknown_command(Text_ref const &name)
    {
        for (size_t i = 0; i < m_unknown_commands.size(); ++i) {
            if (name.equals(m_unknown_commands[i]->get_name())) {
                return m_unknown_commands[i];
            }
        }

        Command_info const *command = m_builder.create<Command_info>(
            copy_zero_terminated_text(m_builder, name.data(), name.size()),
            "",
            Command_info::CK_INLINE,
            0u,
            static_cast<unsigned>(Command_info::CF_UNKNOWN));
        m_unknown_commands.push_back(command);
        return command;
    }

    /// Parse the content of the comments that is a block.
    ///
    /// \return the block, or nullptr if there is none, for example for a verbatim block end that
    ///         has no beginning
    Block_node const *parse_block_content()
    {
        Doxygen_token const token = m_stream.peek(0);

        switch (token.get_kind()) {
        case DTK_TEXT:
        case DTK_UNKNOWN_COMMAND:
            return parse_paragraph_at_block_level();

        case DTK_COMMAND:
            if (is_block_command_token(token)) {
                return parse_block_command();
            }
            return parse_paragraph_at_block_level();

        case DTK_VERBATIM_BLOCK_BEGIN:
            return parse_verbatim_block();

        case DTK_VERBATIM_LINE_NAME:
            return parse_verbatim_line();

        case DTK_EOF:
        case DTK_NEWLINE:
        case DTK_VERBATIM_BLOCK_LINE:
        case DTK_VERBATIM_BLOCK_END:
        case DTK_VERBATIM_LINE_TEXT:
            // the caller does not call us for these, and the lexer does not deliver the others
            // without the command that goes with them: make sure that we go on anyway
            MDL_ASSERT(!"unexpected token in documentation comment");
            m_stream.consume();
            return nullptr;
        }
        return nullptr;
    }

    /// Parse a paragraph that starts a block.
    ///
    /// \return the paragraph, nullptr if it has no content
    Paragraph_node const *parse_paragraph_at_block_level()
    {
        Paragraph_node const *paragraph = parse_paragraph();

        // the paragraph is empty if it started with the end of a verbatim block that was not
        // started, and nothing is behind it that is a paragraph
        if (paragraph->get_content_count() == 0) {
            return nullptr;
        }
        return paragraph;
    }

    /// Parse the inline content up to the end of the paragraph.
    Paragraph_node const *parse_paragraph()
    {
        vector<Inline_node const *>::Type content(m_alloc);

        while (true) {
            Doxygen_token const token = m_stream.peek(0);

            switch (token.get_kind()) {
            case DTK_EOF:
            case DTK_VERBATIM_BLOCK_BEGIN:
            case DTK_VERBATIM_LINE_NAME:
                // block content or the end is ahead, this paragraph is done
                return make_paragraph(content);

            case DTK_UNKNOWN_COMMAND:
                m_stream.consume();
                content.push_back(make_unknown_command(token));
                continue;

            case DTK_COMMAND:
                if (is_block_command_token(token)) {
                    // a block command ends the paragraph
                    return make_paragraph(content);
                }
                if (token.get_command()->is_verbatim_block_end_command()) {
                    report_verbatim_end_without_start(token);
                    m_stream.consume();
                    continue;
                }
                content.push_back(parse_inline_command());
                continue;

            case DTK_NEWLINE:
                if (paragraph_ends_at_newline()) {
                    consume_paragraph_end();
                    return make_paragraph(content);
                }
                m_stream.consume();
                continue;

            case DTK_TEXT:
                m_stream.consume();
                content.push_back(make_text(token));
                continue;

            case DTK_VERBATIM_BLOCK_LINE:
            case DTK_VERBATIM_BLOCK_END:
            case DTK_VERBATIM_LINE_TEXT:
                // the lexer does not deliver these without the command that goes with them
                MDL_ASSERT(!"unexpected token in documentation comment");
                m_stream.consume();
                continue;
            }
        }
    }

    /// Consume what ends a paragraph: a line break that is followed by another line break or by
    /// the end, with a line of white space in between, or not.
    void consume_paragraph_end()
    {
        m_stream.consume();

        Doxygen_token const next = m_stream.peek(0);
        if (next.get_kind() == DTK_NEWLINE || next.get_kind() == DTK_EOF) {
            m_stream.consume();
            return;
        }

        // white space and a line break, or the end
        MDL_ASSERT(next.get_kind() == DTK_TEXT);
        m_stream.consume();
        m_stream.consume();
    }

    /// Make a text from a token that was consumed.
    Text_node const *make_text(Doxygen_token const &token)
    {
        Text_ref const &text = token.get_text();
        return m_builder.create<Text_node>(
            token.get_range(),
            copy_text(m_builder, text.data(), text.size()),
            newline_continues_paragraph());
    }

    /// Make an inline command from a command that is not known, from a token that was consumed.
    Inline_command_node const *make_unknown_command(Doxygen_token const &token)
    {
        return m_builder.create<Inline_command_node>(
            token.get_range(),
            get_unknown_command(token.get_text()),
            ICRK_NORMAL,
            token.get_marker(),
            Array_ref<Argument>(),
            newline_continues_paragraph());
    }

    /// Report a command that ends a verbatim block that is not started.
    void report_verbatim_end_without_start(Doxygen_token const &token)
    {
        // the spelling must stay alive until the message was formatted
        string const spelling = get_command_spelling(token);

        Error_params params(m_alloc);
        params.add(spelling);
        report_warning(DOC_COMMENT_VERBATIM_END_WITHOUT_START, token.get_range(), params);
    }

    /// Parse an inline command with its arguments.
    Inline_command_node const *parse_inline_command()
    {
        Doxygen_token const command_token = m_stream.peek(0);
        Command_info const *command       = command_token.get_command();
        MDL_ASSERT(command->is_inline_command());
        m_stream.consume();

        vector<Argument>::Type args(m_alloc);
        size_t const wanted_args = command->get_num_args();
        if (wanted_args > 0) {
            Text_retokenizer retokenizer(m_alloc, m_builder, m_stream);
            while (args.size() < wanted_args && retokenizer.lex_word(args)) {
            }
            retokenizer.put_back_leftover_tokens();
        }

        if (args.size() < wanted_args) {
            // the spelling must stay alive until the message was formatted
            string const spelling = get_command_spelling(command_token);

            Error_params params(m_alloc);
            params.add(spelling);
            params.add(static_cast<int>(wanted_args));
            params.add(static_cast<int>(args.size()));
            report_warning(DOC_COMMENT_NOT_ENOUGH_ARGUMENTS, command_token.get_range(), params);
        }

        Source_range range = command_token.get_range();
        if (!args.empty()) {
            range = range.extend_to(args.back().get_range());
        }
        return m_builder.create<Inline_command_node>(
            range,
            command,
            get_render_kind(*command),
            command_token.get_marker(),
            copy_array<Argument>(m_builder, args),
            newline_continues_paragraph());
    }

    /// Parse a block command, like \brief, with its arguments and its paragraph.
    Block_command_node const *parse_block_command()
    {
        Doxygen_token const command_token = m_stream.peek(0);
        Command_info const *command       = command_token.get_command();
        MDL_ASSERT(command->is_block_command());
        m_stream.consume();

        vector<Argument>::Type args(m_alloc);
        Param_direction direction             = PD_IN;
        bool            is_direction_explicit = false;

        if (is_block_command_token(m_stream.peek(0))) {
            // A block command is ahead. We can't nest block commands, so pretend that this
            // command has an empty paragraph, and no arguments.
            return make_block_command(
                command_token, args, make_empty_paragraph(), direction, is_direction_explicit);
        }

        if (command->is_param_command() || command->get_num_args() > 0) {
            // In order to parse the arguments, the following text tokens are cut into words.
            Text_retokenizer retokenizer(m_alloc, m_builder, m_stream);

            if (command->is_param_command()) {
                is_direction_explicit = parse_param_command_args(retokenizer, args, direction);
            } else if (command->is_throws_command()) {
                while (args.size() < command->get_num_args() && retokenizer.lex_type(args)) {
                }
            } else if (command->is_par_command()) {
                // the heading of a \par is one argument
                retokenizer.lex_par_heading(command_token.get_range().get_end_line(), args);
            } else {
                while (args.size() < command->get_num_args() && retokenizer.lex_word(args)) {
                }
            }
            retokenizer.put_back_leftover_tokens();
        }

        // If there is a block command behind the command, there is no paragraph
        bool is_paragraph_empty = false;
        Doxygen_token const next = m_stream.peek(0);
        if (is_block_command_token(next)) {
            is_paragraph_empty = true;
        } else if (next.get_kind() == DTK_NEWLINE) {
            is_paragraph_empty = is_block_command_token(m_stream.peek(1));
        }

        Paragraph_node const *paragraph = is_paragraph_empty ?
            make_empty_paragraph() : parse_paragraph();

        return make_block_command(
            command_token, args, paragraph, direction, is_direction_explicit);
    }

    /// Read the arguments of a \param: the direction, which is optional, and the name.
    ///
    /// \param retokenizer  the retokenizer
    /// \param args         receives the name of the parameter
    /// \param direction    receives the direction
    ///
    /// \return true if a direction was written
    bool parse_param_command_args(
        Text_retokenizer       &retokenizer,
        vector<Argument>::Type &args,
        Param_direction        &direction)
    {
        bool is_direction_explicit = false;

        // The direction looks like [in], [out] or [in,out], see get_param_direction()
        vector<Argument>::Type direction_args(m_alloc);
        if (retokenizer.lex_delimited_sequence('[', ']', direction_args)) {
            direction = get_direction(direction_args[0]);
            is_direction_explicit = true;
        }

        retokenizer.lex_word(args);
        return is_direction_explicit;
    }

    /// Get the direction that was written, and report it if it is not a valid one.
    ///
    /// \param written  the text that was written, like "[in]"
    Param_direction get_direction(Argument const &written)
    {
        Text_ref const &text = written.get_text();

        string lower_case(m_alloc);
        for (size_t i = 0; i < text.size(); ++i) {
            char c = text[i];
            if (c >= 'A' && c <= 'Z') {
                c = static_cast<char>(c - 'A' + 'a');
            }
            lower_case += c;
        }

        Param_direction direction = PD_IN;

        string const written_text(text.data(), text.size(), m_alloc);

        Error_params params(m_alloc);
        params.add(written_text);

        if (!get_param_direction(lower_case, direction)) {
            report_warning(DOC_COMMENT_INVALID_PARAM_DIRECTION, written.get_range(), params);
            return PD_IN;
        }

        // The direction is in the tree as it was written, but MDL has no output parameters.
        if (direction != PD_IN) {
            report_warning(DOC_COMMENT_OUTPUT_PARAM_DIRECTION, written.get_range(), params);
        }
        return direction;
    }
    /// Make a block command from its parts.
    ///
    /// \param command_token          the token of the command
    /// \param args                   the arguments
    /// \param paragraph              the paragraph
    /// \param direction              the direction, for the commands that have one
    /// \param is_direction_explicit  true if the direction was written
    Block_command_node const *make_block_command(
        Doxygen_token const          &command_token,
        vector<Argument>::Type const &args,
        Paragraph_node const         *paragraph,
        Param_direction              direction,
        bool                         is_direction_explicit)
    {
        Command_info const *command = command_token.get_command();

        // the range ends at the last argument and at the paragraph, if it is not white space only
        Source_range range = command_token.get_range();
        if (!args.empty()) {
            range = range.extend_to(args.back().get_range());
        }
        if (!paragraph->is_whitespace()) {
            range = range.extend_to(paragraph->get_range());
        }

        Array_ref<Argument> const arguments = copy_array<Argument>(m_builder, args);
        if (command->is_param_command()) {
            return m_builder.create<Param_command_node>(
                range,
                command,
                command_token.get_marker(),
                arguments,
                paragraph,
                direction,
                is_direction_explicit);
        }
        return m_builder.create<Simple_block_command_node>(
            range, command, command_token.get_marker(), arguments, paragraph);
    }

    /// Parse a verbatim block, from its beginning to its end.
    Verbatim_block_node const *parse_verbatim_block()
    {
        Doxygen_token const begin_token = m_stream.peek(0);
        MDL_ASSERT(begin_token.get_kind() == DTK_VERBATIM_BLOCK_BEGIN);
        m_stream.consume();

        // Don't create an empty line if the opening command is followed by a line break.
        if (m_stream.peek(0).get_kind() == DTK_NEWLINE) {
            m_stream.consume();
        }

        vector<Verbatim_block_line_node const *>::Type lines(m_alloc);
        while (true) {
            Doxygen_token const token = m_stream.peek(0);
            if (token.get_kind() == DTK_VERBATIM_BLOCK_LINE) {
                Text_ref const &text = token.get_text();
                lines.push_back(m_builder.create<Verbatim_block_line_node>(
                    token.get_range(), copy_text(m_builder, text.data(), text.size())));
                m_stream.consume();

                if (m_stream.peek(0).get_kind() == DTK_NEWLINE) {
                    m_stream.consume();
                }
            } else if (token.get_kind() == DTK_NEWLINE) {
                // an empty line
                lines.push_back(m_builder.create<Verbatim_block_line_node>(
                    token.get_range(), Text_ref("", 0)));
                m_stream.consume();
            } else {
                break;
            }
        }

        Command_info const *command = begin_token.get_command();
        Doxygen_token const end_token = m_stream.peek(0);

        // if the block is not terminated, it ends with the comments and has no closing command
        Text_ref     close_name("", 0);
        Source_range close_range = Source_range::invalid();
        Source_range range       = begin_token.get_range();

        if (end_token.get_kind() == DTK_VERBATIM_BLOCK_END) {
            // the names of the commands are in the static table, they need not be copied
            char const *end_name = end_token.get_command()->get_name();

            close_name  = Text_ref(end_name, strlen(end_name));
            close_range = end_token.get_range();
            range       = range.extend_to(close_range);
            m_stream.consume();
        } else {
            if (!lines.empty()) {
                range = range.extend_to(lines.back()->get_range());
            }
        }

        return m_builder.create<Verbatim_block_node>(
            range,
            command,
            begin_token.get_marker(),
            close_name,
            close_range,
            copy_array<Verbatim_block_line_node const *>(m_builder, lines));
    }

    /// Parse a verbatim line command with the rest of the line.
    Verbatim_line_node const *parse_verbatim_line()
    {
        Doxygen_token const name_token = m_stream.peek(0);
        MDL_ASSERT(name_token.get_kind() == DTK_VERBATIM_LINE_NAME);
        m_stream.consume();

        // The token with the text can be missing, if the command is followed by a line break or by
        // the end of the comment.
        Doxygen_token const next = m_stream.peek(0);
        if (next.get_kind() != DTK_VERBATIM_LINE_TEXT) {
            Source_range const &name_range = name_token.get_range();
            Source_range const text_range(
                name_range.get_end_offset(), name_range.get_end_offset(),
                name_range.get_end_line(), name_range.get_end_column() + 1,
                name_range.get_end_line(), name_range.get_end_column() + 1);

            return m_builder.create<Verbatim_line_node>(
                name_range,
                name_token.get_command(),
                name_token.get_marker(),
                text_range,
                Text_ref("", 0));
        }

        m_stream.consume();

        Text_ref const &text = next.get_text();
        return m_builder.create<Verbatim_line_node>(
            name_token.get_range().extend_to(next.get_range()),
            name_token.get_command(),
            name_token.get_marker(),
            next.get_range(),
            copy_text(m_builder, text.data(), text.size()));
    }

private:
    /// The allocator.
    IAllocator *m_alloc;

    /// The builder of the arena that receives the tree.
    Arena_builder m_builder;

    /// The tokens.
    Token_stream m_stream;

    /// The messages.
    Messages_impl &m_messages;

    /// The descriptors of the commands that were not known, one for each name.
    vector<Command_info const *>::Type m_unknown_commands;
};

/// Check if there is a Doxygen comment among comments.
bool contains_doxygen_comment(Array_ref<Comment> const &comments)
{
    for (size_t i = 0; i < comments.size(); ++i) {
        if (find_doxygen_marker(comments[i]).get_kind() != DCK_ORDINARY) {
            return true;
        }
    }
    return false;
}

}  // anonymous

// Constructor.
Doxygen_comment_parser::Doxygen_comment_parser(IAllocator *alloc)
: m_alloc(alloc)
{
}

// Parse a run of comments.
Full_comment const *Doxygen_comment_parser::parse(
    Memory_arena             &arena,
    Array_ref<Comment> const &comments,
    Messages_impl            &messages) const
{
    MDL_ASSERT(comments.size() > 0);

    if (!contains_doxygen_comment(comments)) {
        return nullptr;
    }

    Doxygen_lexer  lexer(m_alloc, comments, messages);
    Doxygen_parser parser(m_alloc, arena, lexer, messages);
    return parser.parse_full_comment();
}

}  // doc
}  // mdl
}  // mi
