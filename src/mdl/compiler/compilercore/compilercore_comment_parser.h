/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_COMMENT_PARSER_H
#define MDL_COMPILERCORE_COMMENT_PARSER_H 1

#include "compilercore_array_ref.h"
#include "compilercore_comment.h"
#include "compilercore_comment_nodes.h"

namespace mi {
namespace mdl {

class Memory_arena;
class Messages_impl;

/// Interface of a parser for documentation comments.
///
/// A comment parser turns the text of a run of comments (see Comment) into a tree of comment nodes
/// (see doc::Full_comment). The parser is selected by the compiler and can be replaced there; it is
/// not an interface for users of the compiler.
///
/// A documentation comment is often written as several comments that belong together, for example
/// the lines of a block of "///" comments. The core keeps no source text, so these comments are
/// handed to the parser as a run and the parser reads them as one text.
///
/// A parser only handles the comment language it knows, for example Doxygen comments. For comments
/// that are not written in that language it returns nullptr, without any message, and the caller
/// can ask another parser.
class IComment_parser {
public:
    /// Parse a run of comments.
    ///
    /// \param arena     the arena on which the whole tree is allocated, including all texts
    /// \param comments  the comments to parse, in source order, not empty; the texts of the
    ///                  comments are only read during the call
    /// \param messages  receives the problems that were found in the comments, as messages of the
    ///                  message class of the parser; the positions of the messages are positions
    ///                  inside the file of the comments, file name id 0 is the file of the comments
    ///
    /// \return the parsed comment, or nullptr if the comments are not in the language of this
    ///         parser
    virtual doc::Full_comment const *parse(
        Memory_arena             &arena,
        Array_ref<Comment> const &comments,
        Messages_impl            &messages) const = 0;
};

}  // mdl
}  // mi

#endif
