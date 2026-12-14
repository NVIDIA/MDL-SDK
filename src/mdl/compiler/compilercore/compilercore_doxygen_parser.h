/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *
 * Portions of this file are derived from the comment parser of the LLVM Project
 * (clang/include/clang/AST/CommentParser.h and clang/lib/AST/CommentParser.cpp), and from the
 * tree building part of its semantic analysis (clang/lib/AST/CommentSema.cpp), under the Apache
 * License v2.0 with LLVM Exceptions, see https://llvm.org/LICENSE.txt
 * SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_DOXYGEN_PARSER_H
#define MDL_COMPILERCORE_DOXYGEN_PARSER_H 1

#include "compilercore_allocator.h"
#include "compilercore_array_ref.h"
#include "compilercore_cc_conf.h"
#include "compilercore_comment.h"
#include "compilercore_comment_nodes.h"
#include "compilercore_comment_parser.h"

namespace mi {
namespace mdl {

class Memory_arena;
class Messages_impl;

namespace doc {

/// The parser for Doxygen comments, the implementation of IComment_parser for Doxygen.
///
/// It is ported from the comment parser of Clang, together with the part of the semantic analysis
/// of Clang that builds the tree. The checks of Clang's semantic analysis that need a declaration
/// are not part of it. The parser uses the Doxygen_lexer for the tokens, so the problems that the
/// lexer finds are reported too (see Doxygen_lexer).
///
/// Besides the problems of the lexer the parser reports these warnings, all of message class 'D'
/// (see Doc_comment_error):
/// - an inline command that has less arguments than it needs, like "\c" without a word,
/// - a command that ends a verbatim block that was not started, like "\endcode",
/// - a parameter direction that is not [in], [out], or [in,out] in the spelling of Doxygen (the
///   comma is optional, so [inout] is fine, and white space in the brackets is allowed), and a
///   direction that is valid for Doxygen but not for MDL, because MDL has no output parameters:
///   [out] and [in,out] ([in] is the only direction of an MDL parameter).
///
/// The tree has a neutral shape, and does not remember how the parser got it. Where the comment
/// is not what a command wants, the parser makes the best of it, like Clang does: a command that
/// is missing an argument has fewer arguments, an unterminated verbatim block is closed by the end
/// of the comments, an unknown command is an inline command that is marked as unknown (see
/// Command_info::is_unknown_command), and a direction that is not valid is [in].
class Doxygen_comment_parser : public IComment_parser {
public:
    /// Constructor.
    ///
    /// \param alloc  the allocator, needed for the temporary data of a parse and for messages
    explicit Doxygen_comment_parser(
        IAllocator *alloc);

    /// Parse a run of comments.
    ///
    /// A comment that is not a Doxygen comment, like "// text" or "/* text */", is not parsed.
    /// If a run does not contain any Doxygen comment, the result is nullptr. If it does, the
    /// comments of the run that are not Doxygen comments are read as part of the documentation,
    /// without their delimiters.
    ///
    /// \param arena     the arena on which the whole tree is allocated, including all texts
    /// \param comments  the comments to parse, in source order, not empty; the texts of the
    ///                  comments are only read during the call
    /// \param messages  receives the problems that were found in the comments, as messages of the
    ///                  message class 'D'; the positions of the messages are positions inside the
    ///                  file of the comments, file name id 0 is the file of the comments
    ///
    /// \return the parsed comment, or nullptr if there is no Doxygen comment in the run
    Full_comment const *parse(
        Memory_arena             &arena,
        Array_ref<Comment> const &comments,
        Messages_impl            &messages) const MDL_FINAL;

private:
    // non copyable
    Doxygen_comment_parser(Doxygen_comment_parser const &) MDL_DELETED_FUNCTION;
    Doxygen_comment_parser &operator=(Doxygen_comment_parser const &) MDL_DELETED_FUNCTION;

private:
    /// The allocator.
    IAllocator *m_alloc;
};

}  // doc
}  // mdl
}  // mi

#endif
