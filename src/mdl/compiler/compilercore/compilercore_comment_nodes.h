/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_COMMENT_NODES_H
#define MDL_COMPILERCORE_COMMENT_NODES_H 1

#include <cstddef>

#include "compilercore_array_ref.h"
#include "compilercore_assert.h"

namespace mi {
namespace mdl {

/// Documentation comment nodes.
///
/// The tree represents a parsed documentation comment (see IComment_parser). It is ported from the
/// comment nodes of Clang (clang/include/clang/AST/Comment.h) and is independent of the syntax of
/// the comment language: every comment parser produces this tree.
///
/// All nodes are immutable. They are created on a Memory_arena (see Arena_builder), reference each
/// other and their texts only by pointers into that arena, and are never destroyed individually.
///
/// The nodes use the is<>/as<>/cast<> mechanism of the AST: every concrete node class has a s_kind,
/// as<T>() returns nullptr if a node is not a T, is<T>() tests it, and cast<T>() is the checked
/// cast for a node that is known to be a T. All three are declared at the end of this file.
namespace doc {

/// A source range inside a comment, relative to the source file.
///
/// Same conventions as mi::mdl::Comment: a byte range [begin_offset, end_offset) with an EXCLUSIVE
/// end offset, plus 1-based line/column numbers where the end column is INCLUSIVE.
///
/// A range can be invalid, for nodes that have no content (an empty paragraph).
class Source_range {
public:
    /// Constructor.
    ///
    /// \param begin_offset  byte offset of the first character
    /// \param end_offset    byte offset after the last character
    /// \param begin_line    line of the first character, 1-based
    /// \param begin_column  column of the first character, 1-based
    /// \param end_line      line of the last character, 1-based
    /// \param end_column    column of the last character, 1-based
    Source_range(
        int begin_offset,
        int end_offset,
        int begin_line,
        int begin_column,
        int end_line,
        int end_column)
    : m_begin_offset(begin_offset)
    , m_end_offset(end_offset)
    , m_begin_line(begin_line)
    , m_begin_column(begin_column)
    , m_end_line(end_line)
    , m_end_column(end_column)
    {
    }

    /// Get an invalid range.
    static Source_range invalid() { return Source_range(-1, -1, 0, 0, 0, 0); }

    /// Returns true if this range is valid.
    bool is_valid() const { return m_begin_offset >= 0; }

    /// Get the byte offset of the first character.
    int get_begin_offset() const { return m_begin_offset; }

    /// Get the byte offset after the last character.
    int get_end_offset() const { return m_end_offset; }

    /// Get the line of the first character.
    int get_begin_line() const { return m_begin_line; }

    /// Get the column of the first character.
    int get_begin_column() const { return m_begin_column; }

    /// Get the line of the last character.
    int get_end_line() const { return m_end_line; }

    /// Get the column of the last character.
    int get_end_column() const { return m_end_column; }

    /// Get the range from the begin of this range to the end of the given one.
    ///
    /// \param last  a range that ends the result
    Source_range extend_to(Source_range const &last) const
    {
        return Source_range(
            m_begin_offset, last.m_end_offset,
            m_begin_line, m_begin_column,
            last.m_end_line, last.m_end_column);
    }

private:
    int m_begin_offset;
    int m_end_offset;
    int m_begin_line;
    int m_begin_column;
    int m_end_line;
    int m_end_column;
};

/// A reference to a text on the arena. The text is NOT zero terminated and not owned.
class Text_ref {
public:
    /// Constructor.
    ///
    /// \param data  the first character of the text
    /// \param size  the number of characters (bytes) of the text
    Text_ref(char const *data, size_t size)
    : m_data(data)
    , m_size(size)
    {
    }

    /// Get the first character of the text.
    char const *data() const { return m_data; }

    /// Get the length of the text in bytes.
    size_t size() const { return m_size; }

    /// Get a byte of the text.
    ///
    /// \param index  the index of the byte, must be less than size()
    char operator[](size_t index) const
    {
        MDL_ASSERT(index < m_size);
        return m_data[index];
    }

    /// Returns true if the text is empty.
    bool empty() const { return m_size == 0; }

    /// Returns true if the text is equal to the given zero terminated string.
    bool equals(char const *zero_terminated) const;

private:
    char const *m_data;
    size_t      m_size;
};

/// The syntax that was used to write a command.
enum Command_marker {
    CM_BACKSLASH,  ///< The command started with a backslash: \foo
    CM_AT          ///< The command started with an at sign: @foo
};

/// Describes a command of a comment language.
///
/// The commands of a language are listed in a static table of that language. A parser creates
/// additional descriptors on the arena for unknown commands.
class Command_info {
public:
    /// The kind of a command.
    enum Kind {
        /// A command with word-like arguments inside a paragraph: \c x
        CK_INLINE,

        /// A command with word-like arguments and a paragraph: \brief text
        CK_BLOCK,

        /// A command that starts a verbatim block: \code
        CK_VERBATIM_BLOCK,

        /// A command that ends a verbatim block: \endcode
        CK_VERBATIM_BLOCK_END,

        /// A command with a single line of verbatim text: \ingroup name
        CK_VERBATIM_LINE
    };

    /// Properties of a command, can be combined.
    enum Flags {
        CF_NONE                    = 0,
        CF_BRIEF                   = 1 << 0,  ///< Introduces the brief paragraph (\brief).
        CF_RETURNS                 = 1 << 1,  ///< Documents the result (\return).
        CF_PARAM                   = 1 << 2,  ///< Documents a parameter (\param).
        CF_THROWS                  = 1 << 3,  ///< Documents an exception (\throws).
        CF_DEPRECATED              = 1 << 4,  ///< Marks the entity as deprecated (\deprecated).
        CF_HEADERFILE              = 1 << 5,  ///< Names a header file (\headerfile).
        CF_PAR                     = 1 << 6,  ///< Starts a titled paragraph (\par).
        CF_EMPTY_PARAGRAPH_ALLOWED = 1 << 7,  ///< Need not be followed by text.
        CF_DECLARATION             = 1 << 8,  ///< Contains the declaration of the entity (\fn).
        CF_UNKNOWN                 = 1 << 9   ///< The command is not known to the language.
    };

    /// Constructor.
    ///
    /// \param name      the name of the command, without the leading marker, zero terminated
    /// \param end_name  for a verbatim block command the name of the command that ends the block,
    ///                  otherwise the empty string
    /// \param kind      the kind of the command
    /// \param num_args  the number of word-like arguments of the command, not used for the
    ///                  special argument parsing of parameter commands
    /// \param flags     the properties of the command, a combination of Flags
    constexpr Command_info(
        char const *name,
        char const *end_name,
        Kind        kind,
        unsigned    num_args,
        unsigned    flags)
    : m_name(name)
    , m_end_name(end_name)
    , m_kind(kind)
    , m_num_args(num_args)
    , m_flags(flags)
    {
    }

    /// Get the name of the command without the leading marker.
    constexpr char const *get_name() const { return m_name; }

    /// Get the name of the command that ends a verbatim block, empty for all other commands.
    constexpr char const *get_end_name() const { return m_end_name; }

    /// Get the kind of the command.
    constexpr Kind get_kind() const { return m_kind; }

    /// Get the number of word-like arguments.
    constexpr unsigned get_num_args() const { return m_num_args; }

    /// Returns true if this is an inline command.
    constexpr bool is_inline_command() const { return m_kind == CK_INLINE; }

    /// Returns true if this is a block command.
    constexpr bool is_block_command() const { return m_kind == CK_BLOCK; }

    /// Returns true if this command starts a verbatim block.
    constexpr bool is_verbatim_block_command() const { return m_kind == CK_VERBATIM_BLOCK; }

    /// Returns true if this command ends a verbatim block.
    constexpr bool is_verbatim_block_end_command() const { return m_kind == CK_VERBATIM_BLOCK_END; }

    /// Returns true if this is a verbatim line command.
    constexpr bool is_verbatim_line_command() const { return m_kind == CK_VERBATIM_LINE; }

    /// Returns true if this command introduces the brief paragraph.
    constexpr bool is_brief_command() const { return (m_flags & CF_BRIEF) != 0; }

    /// Returns true if this command documents the result.
    constexpr bool is_returns_command() const { return (m_flags & CF_RETURNS) != 0; }

    /// Returns true if this command documents a parameter.
    constexpr bool is_param_command() const { return (m_flags & CF_PARAM) != 0; }

    /// Returns true if this command documents an exception.
    constexpr bool is_throws_command() const { return (m_flags & CF_THROWS) != 0; }

    /// Returns true if this command marks the entity as deprecated.
    constexpr bool is_deprecated_command() const { return (m_flags & CF_DEPRECATED) != 0; }

    /// Returns true if this command names a header file.
    constexpr bool is_headerfile_command() const { return (m_flags & CF_HEADERFILE) != 0; }

    /// Returns true if this command starts a titled paragraph.
    constexpr bool is_par_command() const { return (m_flags & CF_PAR) != 0; }

    /// Returns true if this command need not be followed by text.
    constexpr bool is_empty_paragraph_allowed() const {
        return (m_flags & CF_EMPTY_PARAGRAPH_ALLOWED) != 0;
    }

    /// Returns true if this command contains the declaration of the documented entity.
    constexpr bool is_declaration_command() const { return (m_flags & CF_DECLARATION) != 0; }

    /// Returns true if this command is not known to the language.
    constexpr bool is_unknown_command() const { return (m_flags & CF_UNKNOWN) != 0; }

private:
    char const *m_name;
    char const *m_end_name;
    Kind        m_kind;
    unsigned    m_num_args;
    unsigned    m_flags;
};

/// An argument of a command.
class Argument {
public:
    /// Constructor.
    ///
    /// \param range  the range of the argument
    /// \param text   the text of the argument
    Argument(Source_range const &range, Text_ref const &text)
    : m_range(range)
    , m_text(text)
    {
    }

    /// Get the range of the argument.
    Source_range const &get_range() const { return m_range; }

    /// Get the text of the argument.
    Text_ref const &get_text() const { return m_text; }

private:
    Source_range m_range;
    Text_ref     m_text;
};

/// The kinds of nodes.
///
/// The order is important: the kinds of an abstract base class are consecutive.
enum Node_kind {
    // inline content
    NK_TEXT,
    NK_INLINE_COMMAND,

    // block content, the block commands are the last four
    NK_PARAGRAPH,
    NK_BLOCK_COMMAND,
    NK_PARAM_COMMAND,
    NK_VERBATIM_BLOCK,
    NK_VERBATIM_LINE,

    // everything else
    NK_VERBATIM_BLOCK_LINE,
    NK_FULL_COMMENT
};

/// Any part of a comment. Abstract class.
class Node {
public:
    /// Get the kind of this node.
    Node_kind get_kind() const { return m_kind; }

    /// Get the range of this node.
    Source_range const &get_range() const { return m_range; }

    /// Get the number of children of this node.
    virtual size_t get_child_count() const = 0;

    /// Get a child of this node.
    ///
    /// \param index  the index of the child, must be less than get_child_count()
    virtual Node const *get_child(size_t index) const = 0;

protected:
    /// Constructor.
    ///
    /// \param kind   the kind of the node
    /// \param range  the range of the node
    Node(Node_kind kind, Source_range const &range)
    : m_kind(kind)
    , m_range(range)
    {
    }

    /// Destructor.
    virtual ~Node();

private:
    // non copyable
    Node(Node const &) MDL_DELETED_FUNCTION;
    Node &operator=(Node const &) MDL_DELETED_FUNCTION;

private:
    Node_kind    m_kind;
    Source_range m_range;
};

/// Inline content (contained within a block). Abstract class.
class Inline_node : public Node {
public:
    /// Returns true if there is a newline after this node. There is no separate node for a newline.
    bool has_trailing_newline() const { return m_has_trailing_newline; }

protected:
    /// Constructor.
    ///
    /// \param kind                  the kind of the node
    /// \param range                 the range of the node
    /// \param has_trailing_newline  true if there is a newline after this node
    Inline_node(
        Node_kind          kind,
        Source_range const &range,
        bool               has_trailing_newline)
    : Node(kind, range)
    , m_has_trailing_newline(has_trailing_newline)
    {
    }

private:
    bool m_has_trailing_newline;
};

/// Plain text.
class Text_node : public Inline_node {
public:
    static Node_kind const s_kind = NK_TEXT;

    /// Constructor.
    ///
    /// \param range                 the range of the text
    /// \param text                  the text
    /// \param has_trailing_newline  true if there is a newline after the text
    Text_node(
        Source_range const &range,
        Text_ref const     &text,
        bool               has_trailing_newline);

    /// Get the text.
    Text_ref const &get_text() const { return m_text; }

    /// Returns true if the text consists of white space only.
    bool is_whitespace() const { return m_is_whitespace; }

    /// Get the number of children of this node, a text has none.
    size_t get_child_count() const MDL_FINAL;

    /// Get a child of this node, a text has none, so this must not be called.
    Node const *get_child(size_t index) const MDL_FINAL;

private:
    Text_ref m_text;
    bool     m_is_whitespace;
};

/// The most appropriate rendering of an inline command, chosen on the semantics in Doxygen.
enum Inline_command_render_kind {
    ICRK_NORMAL,
    ICRK_BOLD,
    ICRK_MONOSPACED,
    ICRK_EMPHASIZED,
    ICRK_ANCHOR
};

/// A command with word-like arguments that is considered inline content.
class Inline_command_node : public Inline_node {
public:
    static Node_kind const s_kind = NK_INLINE_COMMAND;

    /// Constructor.
    ///
    /// \param range                 the range of the command including its arguments
    /// \param command               the command, must stay valid as long as the node
    /// \param render_kind           how the command should be rendered
    /// \param marker                the syntax used to write the command
    /// \param args                  the arguments, must stay valid as long as the node
    /// \param has_trailing_newline  true if there is a newline after the command
    Inline_command_node(
        Source_range const         &range,
        Command_info const         *command,
        Inline_command_render_kind render_kind,
        Command_marker             marker,
        Array_ref<Argument> const  &args,
        bool                       has_trailing_newline)
    : Inline_node(NK_INLINE_COMMAND, range, has_trailing_newline)
    , m_command(command)
    , m_render_kind(render_kind)
    , m_marker(marker)
    , m_args(args)
    {
    }

    /// Get the command.
    Command_info const *get_command() const { return m_command; }

    /// Get the rendering of the command.
    Inline_command_render_kind get_render_kind() const { return m_render_kind; }

    /// Get the syntax that was used to write the command.
    Command_marker get_marker() const { return m_marker; }

    /// Get the number of arguments.
    size_t get_arg_count() const { return m_args.size(); }

    /// Get an argument.
    ///
    /// \param index  the index of the argument
    Argument const &get_arg(size_t index) const { return m_args[index]; }

    /// Get the number of children of this node, an inline command has none.
    size_t get_child_count() const MDL_FINAL;

    /// Get a child of this node, an inline command has none, so this must not be called.
    Node const *get_child(size_t index) const MDL_FINAL;

private:
    Command_info const         *m_command;
    Inline_command_render_kind m_render_kind;
    Command_marker             m_marker;
    Array_ref<Argument>        m_args;
};

/// Block content (contains inline content). Abstract class.
class Block_node : public Node {
protected:
    /// Constructor.
    ///
    /// \param kind   the kind of the node
    /// \param range  the range of the node
    Block_node(
        Node_kind          kind,
        Source_range const &range)
    : Node(kind, range)
    {
    }
};

/// A single paragraph that contains inline content.
class Paragraph_node : public Block_node {
public:
    static Node_kind const s_kind = NK_PARAGRAPH;

    /// Constructor.
    ///
    /// \param range    the range of the paragraph, invalid for an empty paragraph
    /// \param content  the inline content, must stay valid as long as the node
    Paragraph_node(
        Source_range const                   &range,
        Array_ref<Inline_node const *> const &content);

    /// Get the number of inline content nodes.
    size_t get_content_count() const { return m_content.size(); }

    /// Get an inline content node.
    ///
    /// \param index  the index of the node
    Inline_node const *get_content(size_t index) const { return m_content[index]; }

    /// Returns true if the paragraph is empty or consists of white space only.
    bool is_whitespace() const { return m_is_whitespace; }

    /// Get the number of children of this node, these are the inline content nodes.
    size_t get_child_count() const MDL_FINAL;

    /// Get a child of this node, an inline content node.
    ///
    /// \param index  the index of the child, must be less than get_child_count()
    Node const *get_child(size_t index) const MDL_FINAL;

private:
    Array_ref<Inline_node const *> m_content;
    bool                           m_is_whitespace;
};

/// A command that has zero or more word-like arguments (the number depends on the command) and
/// optionally a paragraph, like \brief. Abstract class, the verbatim commands are derived from it
/// too but have no paragraph.
class Block_command_node : public Block_node {
public:
    /// Get the command.
    Command_info const *get_command() const { return m_command; }

    /// Get the syntax that was used to write the command.
    Command_marker get_marker() const { return m_marker; }

    /// Get the number of word-like arguments.
    size_t get_arg_count() const { return m_args.size(); }

    /// Get an argument.
    ///
    /// \param index  the index of the argument
    Argument const &get_arg(size_t index) const { return m_args[index]; }

    /// Get the paragraph of the command, nullptr if there is none.
    Paragraph_node const *get_paragraph() const { return m_paragraph; }

    /// Returns true if the command has a paragraph that is not empty and not white space only.
    bool has_non_whitespace_paragraph() const {
        return m_paragraph != nullptr && !m_paragraph->is_whitespace();
    }

protected:
    /// Constructor.
    ///
    /// \param kind       the kind of the node
    /// \param range      the range of the node
    /// \param command    the command, must stay valid as long as the node
    /// \param marker     the syntax used to write the command
    /// \param args       the arguments, must stay valid as long as the node
    /// \param paragraph  the paragraph of the command or nullptr
    Block_command_node(
        Node_kind                 kind,
        Source_range const        &range,
        Command_info const        *command,
        Command_marker            marker,
        Array_ref<Argument> const &args,
        Paragraph_node const      *paragraph)
    : Block_node(kind, range)
    , m_command(command)
    , m_marker(marker)
    , m_args(args)
    , m_paragraph(paragraph)
    {
    }

private:
    Command_info const   *m_command;
    Command_marker       m_marker;
    Array_ref<Argument>  m_args;
    Paragraph_node const *m_paragraph;
};

/// A block command without special properties, like \brief.
class Simple_block_command_node : public Block_command_node {
public:
    static Node_kind const s_kind = NK_BLOCK_COMMAND;

    /// Constructor.
    ///
    /// \param range      the range of the command including arguments and paragraph
    /// \param command    the command, must stay valid as long as the node
    /// \param marker     the syntax used to write the command
    /// \param args       the arguments, must stay valid as long as the node
    /// \param paragraph  the paragraph of the command or nullptr
    Simple_block_command_node(
        Source_range const        &range,
        Command_info const        *command,
        Command_marker            marker,
        Array_ref<Argument> const &args,
        Paragraph_node const      *paragraph)
    : Block_command_node(NK_BLOCK_COMMAND, range, command, marker, args, paragraph)
    {
    }

    /// Get the number of children of this node, this is the paragraph if there is one.
    size_t get_child_count() const MDL_FINAL;

    /// Get a child of this node, the paragraph.
    ///
    /// \param index  the index of the child, must be less than get_child_count()
    Node const *get_child(size_t index) const MDL_FINAL;
};

/// The direction of a parameter.
enum Param_direction {
    PD_IN,
    PD_OUT,
    PD_INOUT
};

/// A command that documents a parameter, \param[in] name text.
class Param_command_node : public Block_command_node {
public:
    static Node_kind const s_kind = NK_PARAM_COMMAND;

    /// Constructor.
    ///
    /// \param range               the range of the command including arguments and paragraph
    /// \param command             the command, must stay valid as long as the node
    /// \param marker              the syntax used to write the command
    /// \param args                the arguments, must stay valid as long as the node
    /// \param paragraph           the paragraph of the command or nullptr
    /// \param direction           the direction of the parameter
    /// \param is_direction_explicit  true if the direction was written, [in], [out] or [inout]
    Param_command_node(
        Source_range const        &range,
        Command_info const        *command,
        Command_marker            marker,
        Array_ref<Argument> const &args,
        Paragraph_node const      *paragraph,
        Param_direction           direction,
        bool                      is_direction_explicit)
    : Block_command_node(NK_PARAM_COMMAND, range, command, marker, args, paragraph)
    , m_direction(direction)
    , m_is_direction_explicit(is_direction_explicit)
    {
    }

    /// Get the direction of the parameter.
    Param_direction get_direction() const { return m_direction; }

    /// Returns true if the direction was written in the comment.
    bool is_direction_explicit() const { return m_is_direction_explicit; }

    /// Returns true if the command has a parameter name.
    bool has_param_name() const { return get_arg_count() > 0; }

    /// Get the name of the parameter as written, only if has_param_name().
    Text_ref const &get_param_name() const { return get_arg(0).get_text(); }

    /// Get the range of the name of the parameter, only if has_param_name().
    Source_range const &get_param_name_range() const { return get_arg(0).get_range(); }

    /// Get the number of children of this node, this is the paragraph if there is one.
    size_t get_child_count() const MDL_FINAL;

    /// Get a child of this node, the paragraph.
    ///
    /// \param index  the index of the child, must be less than get_child_count()
    Node const *get_child(size_t index) const MDL_FINAL;

private:
    Param_direction m_direction;
    bool            m_is_direction_explicit;
};

/// A line of text contained in a verbatim block.
class Verbatim_block_line_node : public Node {
public:
    static Node_kind const s_kind = NK_VERBATIM_BLOCK_LINE;

    /// Constructor.
    ///
    /// \param range  the range of the line
    /// \param text   the text of the line
    Verbatim_block_line_node(
        Source_range const &range,
        Text_ref const     &text)
    : Node(NK_VERBATIM_BLOCK_LINE, range)
    , m_text(text)
    {
    }

    /// Get the text of the line.
    Text_ref const &get_text() const { return m_text; }

    /// Get the number of children of this node, a line has none.
    size_t get_child_count() const MDL_FINAL;

    /// Get a child of this node, a line has none, so this must not be called.
    Node const *get_child(size_t index) const MDL_FINAL;

private:
    Text_ref m_text;
};

/// A verbatim block (preformatted code). It has an opening and a closing command and contains
/// multiple lines of text.
class Verbatim_block_node : public Block_command_node {
public:
    static Node_kind const s_kind = NK_VERBATIM_BLOCK;

    /// Constructor.
    ///
    /// \param range            the range of the block including both commands
    /// \param command          the command that opens the block
    /// \param marker           the syntax used to write the opening command
    /// \param close_name       the name of the command that closes the block, empty if the block
    ///                         was not closed
    /// \param close_name_range the range of the closing command, invalid if not closed
    /// \param lines            the lines, must stay valid as long as the node
    Verbatim_block_node(
        Source_range const                          &range,
        Command_info const                          *command,
        Command_marker                              marker,
        Text_ref const                              &close_name,
        Source_range const                          &close_name_range,
        Array_ref<Verbatim_block_line_node const *> const &lines)
    : Block_command_node(
        NK_VERBATIM_BLOCK, range, command, marker, Array_ref<Argument>(), nullptr)
    , m_close_name(close_name)
    , m_close_name_range(close_name_range)
    , m_lines(lines)
    {
    }

    /// Get the number of children of this node, these are the lines.
    size_t get_child_count() const MDL_FINAL;

    /// Get a child of this node, a line.
    ///
    /// \param index  the index of the child, must be less than get_child_count()
    Node const *get_child(size_t index) const MDL_FINAL;

    /// Get the name of the command that closes the block, empty if the block was not closed.
    Text_ref const &get_close_name() const { return m_close_name; }

    /// Get the range of the closing command, invalid if the block was not closed.
    Source_range const &get_close_name_range() const { return m_close_name_range; }

    /// Get the number of lines.
    size_t get_line_count() const { return m_lines.size(); }

    /// Get a line.
    ///
    /// \param index  the index of the line
    Verbatim_block_line_node const *get_line(size_t index) const { return m_lines[index]; }

private:
    Text_ref                                    m_close_name;
    Source_range                                m_close_name_range;
    Array_ref<Verbatim_block_line_node const *> m_lines;
};

/// A verbatim line command. It has an opening command and a single line of text (up to the newline
/// after the command) and no closing command.
class Verbatim_line_node : public Block_command_node {
public:
    static Node_kind const s_kind = NK_VERBATIM_LINE;

    /// Constructor.
    ///
    /// \param range       the range of the command including its text
    /// \param command     the command
    /// \param marker      the syntax used to write the command
    /// \param text_range  the range of the text
    /// \param text        the text
    Verbatim_line_node(
        Source_range const &range,
        Command_info const *command,
        Command_marker     marker,
        Source_range const &text_range,
        Text_ref const     &text)
    : Block_command_node(NK_VERBATIM_LINE, range, command, marker, Array_ref<Argument>(), nullptr)
    , m_text_range(text_range)
    , m_text(text)
    {
    }

    /// Get the range of the text.
    Source_range const &get_text_range() const { return m_text_range; }

    /// Get the text.
    Text_ref const &get_text() const { return m_text; }

    /// Get the number of children of this node, a verbatim line has none.
    size_t get_child_count() const MDL_FINAL;

    /// Get a child of this node, a verbatim line has none, so this must not be called.
    Node const *get_child(size_t index) const MDL_FINAL;

private:
    Source_range m_text_range;
    Text_ref     m_text;
};

/// A full comment, the root of a tree. It contains block content.
class Full_comment : public Node {
public:
    static Node_kind const s_kind = NK_FULL_COMMENT;

    /// Constructor.
    ///
    /// \param range   the range of the comment, invalid for an empty comment
    /// \param blocks  the block content, must stay valid as long as the node
    Full_comment(Source_range const &range, Array_ref<Block_node const *> const &blocks)
    : Node(NK_FULL_COMMENT, range)
    , m_blocks(blocks)
    {
    }

    /// Get the number of blocks.
    size_t get_block_count() const { return m_blocks.size(); }

    /// Get a block.
    ///
    /// \param index  the index of the block
    Block_node const *get_block(size_t index) const { return m_blocks[index]; }

    /// Get the number of children of this node, these are the blocks.
    size_t get_child_count() const MDL_FINAL;

    /// Get a child of this node, a block.
    ///
    /// \param index  the index of the child, must be less than get_child_count()
    Node const *get_child(size_t index) const MDL_FINAL;

private:
    Array_ref<Block_node const *> m_blocks;
};

/// Cast to a concrete node class or return nullptr if the node is of another kind.
template<typename T>
T const *as(Node const *node) {
    if (node == nullptr) {
        return nullptr;
    }
    return (node->get_kind() == T::s_kind) ? static_cast<T const *>(node) : nullptr;
}

/// Check if a node is of a concrete node class.
template<typename T>
bool is(Node const *node) {
    return as<T>(node) != nullptr;
}

/// Cast to Inline_node or return nullptr if the node is not inline content.
template<>
inline Inline_node const *as<Inline_node>(Node const *node) {
    if (node == nullptr) {
        return nullptr;
    }
    switch (node->get_kind()) {
    case NK_TEXT:
    case NK_INLINE_COMMAND:
        return static_cast<Inline_node const *>(node);
    default:
        return nullptr;
    }
}

/// Cast to Block_node or return nullptr if the node is not block content.
template<>
inline Block_node const *as<Block_node>(Node const *node) {
    if (node == nullptr) {
        return nullptr;
    }
    switch (node->get_kind()) {
    case NK_PARAGRAPH:
    case NK_BLOCK_COMMAND:
    case NK_PARAM_COMMAND:
    case NK_VERBATIM_BLOCK:
    case NK_VERBATIM_LINE:
        return static_cast<Block_node const *>(node);
    default:
        return nullptr;
    }
}

/// Cast to Block_command_node or return nullptr if the node is not a block command of any kind.
template<>
inline Block_command_node const *as<Block_command_node>(Node const *node) {
    if (node == nullptr) {
        return nullptr;
    }
    switch (node->get_kind()) {
    case NK_BLOCK_COMMAND:
    case NK_PARAM_COMMAND:
    case NK_VERBATIM_BLOCK:
    case NK_VERBATIM_LINE:
        return static_cast<Block_command_node const *>(node);
    default:
        return nullptr;
    }
}

/// Cast to a node class when the node is known to be of this class. This is a checked cast: the
/// node must be a T, which is verified by an assertion. A nullptr stays a nullptr.
///
/// Use as<T>() instead if the node might be of another kind.
///
/// This must be declared after the specializations of as<T>() for the abstract node classes.
template<typename T>
T const *cast(Node const *node) {
    MDL_ASSERT(node == nullptr || is<T>(node));
    return static_cast<T const *>(node);
}

}  // doc
}  // mdl
}  // mi

#endif
