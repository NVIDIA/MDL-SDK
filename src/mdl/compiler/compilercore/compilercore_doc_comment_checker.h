/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_DOC_COMMENT_CHECKER_H
#define MDL_COMPILERCORE_DOC_COMMENT_CHECKER_H 1

#include <mi/mdl/mdl_declarations.h>

#include "compilercore_allocator.h"
#include "compilercore_cc_conf.h"
#include "compilercore_comment_nodes.h"

namespace mi {
namespace mdl {

class Messages_impl;

/// Checks a parsed documentation comment against the declaration that it documents.
///
/// These are the checks of the semantic analysis of Clang (Sema) that need a declaration or look
/// at the whole comment, adapted to MDL. The problems are reported as warnings of the message
/// class 'D' (see Doc_comment_error), with the range of the command or the parameter name:
///
/// - a \param for a name that is no parameter of the function, with a "did you mean" hint,
/// - a \param for a parameter that is documented already,
/// - a \param or \return in the comment of a declaration that is not a function (a material is a
///   function in MDL),
/// - a block command that needs text but has none, like "\brief" alone,
/// - a second \brief or \return,
/// - \deprecated, ALWAYS: MDL has deprecation as a language feature, anno::deprecated(); if the
///   declaration has that annotation, the command is redundant,
/// - \throws, \throw and \exception, ALWAYS: users cannot specify exceptions in MDL,
/// - the comment of a function prototype if the definition has a comment too, see
///   report_ignored_prototype_comment().
///
/// The comment of a member of a struct or an enum (a field, a value) is checked like the comment
/// of a declaration that is not a function, see check_member().
///
/// Problems that the lexer or the parser finds are not reported here (see Doxygen_lexer and
/// Doxygen_comment_parser).
class Doc_comment_checker {
public:
    /// Constructor.
    ///
    /// \param alloc     the allocator, needed for the temporary data of a check
    /// \param messages  receives the warnings, the file name id of their positions is 0
    Doc_comment_checker(
        IAllocator    *alloc,
        Messages_impl &messages);

    /// Check the documentation comment of a declaration.
    ///
    /// \param declaration  the declaration that the comment documents
    /// \param comment      the comment, as parsed from the comments of the declaration
    void check(
        IDeclaration const       *declaration,
        doc::Full_comment const  *comment) const;

    /// Check the documentation comment of a member of a struct or an enum, a field or a value.
    ///
    /// The same checks as for a declaration that is not a function: a \param or \return is
    /// reported, and \deprecated is looked at together with the annotations of the member.
    ///
    /// \param annotations  the annotations of the member, NULL if it has none
    /// \param comment      the comment, as parsed from the comments of the member
    void check_member(
        IAnnotation_block const  *annotations,
        doc::Full_comment const  *comment) const;

    /// Report that the documentation comment of the prototype of a function is ignored, because
    /// the definition of the function has a documentation comment too.
    ///
    /// \param prototype  the declaration of the prototype of a function or a material
    /// \param comment    the comment of the prototype, as parsed from its comments
    void report_ignored_prototype_comment(
        IDeclaration const       *prototype,
        doc::Full_comment const  *comment) const;

private:
    // Not copyable.
    Doc_comment_checker(Doc_comment_checker const &) MDL_DELETED_FUNCTION;
    // Not assignable.
    Doc_comment_checker &operator=(Doc_comment_checker const &) MDL_DELETED_FUNCTION;

private:
    /// The allocator.
    IAllocator *m_alloc;

    /// The messages.
    Messages_impl &m_messages;
};

}  // mdl
}  // mi

#endif
