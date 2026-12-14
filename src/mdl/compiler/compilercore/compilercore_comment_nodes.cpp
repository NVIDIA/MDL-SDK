/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <cstring>

#include "compilercore_comment_nodes.h"

namespace mi {
namespace mdl {
namespace doc {

namespace {

/// Check if a character is white space.
///
/// \param c  the character to check
bool is_white_space(char c)
{
    switch (c) {
    case ' ':
    case '\t':
    case '\n':
    case '\v':
    case '\f':
    case '\r':
        return true;
    default:
        return false;
    }
}

/// Get the number of children of a block command that has an optional paragraph.
///
/// \param paragraph  the paragraph of the command or nullptr
size_t get_paragraph_child_count(Paragraph_node const *paragraph)
{
    return paragraph != nullptr ? 1 : 0;
}

/// Get the child of a block command that has an optional paragraph.
///
/// \param paragraph  the paragraph of the command or nullptr
/// \param index      the index of the child
Node const *get_paragraph_child(Paragraph_node const *paragraph, size_t index)
{
    MDL_ASSERT(index == 0 && paragraph != nullptr && "child index out of range");
    return paragraph;
}

}  // anonymous

// Returns true if the text is equal to the given zero terminated string.
bool Text_ref::equals(char const *zero_terminated) const
{
    if (strncmp(m_data, zero_terminated, m_size) != 0) {
        return false;
    }
    // the string must not be longer than the text
    return zero_terminated[m_size] == '\0';
}

// Destructor.
Node::~Node()
{
}

// Get the number of children of this node.
size_t Text_node::get_child_count() const
{
    return 0;
}

// Get a child of this node.
Node const *Text_node::get_child(size_t index) const
{
    MDL_ASSERT(!"a text has no children");
    return nullptr;
}

// Get the number of children of this node.
size_t Inline_command_node::get_child_count() const
{
    return 0;
}

// Get a child of this node.
Node const *Inline_command_node::get_child(size_t index) const
{
    MDL_ASSERT(!"an inline command has no children");
    return nullptr;
}

// Get the number of children of this node.
size_t Paragraph_node::get_child_count() const
{
    return m_content.size();
}

// Get a child of this node.
Node const *Paragraph_node::get_child(size_t index) const
{
    MDL_ASSERT(index < m_content.size() && "child index out of range");
    return m_content[index];
}

// Get the number of children of this node.
size_t Simple_block_command_node::get_child_count() const
{
    return get_paragraph_child_count(get_paragraph());
}

// Get a child of this node.
Node const *Simple_block_command_node::get_child(size_t index) const
{
    return get_paragraph_child(get_paragraph(), index);
}

// Get the number of children of this node.
size_t Param_command_node::get_child_count() const
{
    return get_paragraph_child_count(get_paragraph());
}

// Get a child of this node.
Node const *Param_command_node::get_child(size_t index) const
{
    return get_paragraph_child(get_paragraph(), index);
}

// Get the number of children of this node.
size_t Verbatim_line_node::get_child_count() const
{
    return 0;
}

// Get a child of this node.
Node const *Verbatim_line_node::get_child(size_t index) const
{
    MDL_ASSERT(!"a verbatim line command has no children");
    return nullptr;
}

// Get the number of children of this node.
size_t Verbatim_block_node::get_child_count() const
{
    return m_lines.size();
}

// Get a child of this node.
Node const *Verbatim_block_node::get_child(size_t index) const
{
    MDL_ASSERT(index < m_lines.size() && "child index out of range");
    return m_lines[index];
}

// Get the number of children of this node.
size_t Verbatim_block_line_node::get_child_count() const
{
    return 0;
}

// Get a child of this node.
Node const *Verbatim_block_line_node::get_child(size_t index) const
{
    MDL_ASSERT(!"a verbatim line has no children");
    return nullptr;
}

// Get the number of children of this node.
size_t Full_comment::get_child_count() const
{
    return m_blocks.size();
}

// Get a child of this node.
Node const *Full_comment::get_child(size_t index) const
{
    MDL_ASSERT(index < m_blocks.size() && "child index out of range");
    return m_blocks[index];
}

// Constructor.
Text_node::Text_node(
    Source_range const &range,
    Text_ref const     &text,
    bool               has_trailing_newline)
: Inline_node(NK_TEXT, range, has_trailing_newline)
, m_text(text)
, m_is_whitespace(true)
{
    for (size_t i = 0, n = text.size(); i < n; ++i) {
        if (!is_white_space(text[i])) {
            m_is_whitespace = false;
            break;
        }
    }
}

// Constructor.
Paragraph_node::Paragraph_node(
    Source_range const                   &range,
    Array_ref<Inline_node const *> const &content)
: Block_node(NK_PARAGRAPH, range)
, m_content(content)
, m_is_whitespace(true)
{
    for (size_t i = 0, n = content.size(); i < n; ++i) {
        Text_node const *text = as<Text_node>(content[i]);
        if (text == nullptr || !text->is_whitespace()) {
            m_is_whitespace = false;
            break;
        }
    }
}

}  // doc
}  // mdl
}  // mi
