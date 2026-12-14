/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_DOC_COMMENT_TABLE_H
#define MDL_COMPILERCORE_DOC_COMMENT_TABLE_H 1

#include <cstddef>

#include <mi/mdl/mdl_declarations.h>

#include "compilercore_allocator.h"
#include "compilercore_cc_conf.h"

namespace mi {
namespace mdl {

class Module;

/// A run of comments of a module that belong together and document one declaration.
///
/// The comments are consecutive comments of the module, see Module::get_comment(). The run is
/// described by the index of its first comment and its number of comments.
///
/// A run is a small value that is stored in a map, so it can be copied.
class Comment_run {
public:
    /// Constructor.
    ///
    /// \param first_index  the index of the first comment of the run in the comments of the module
    /// \param count        the number of comments in the run, at least one
    Comment_run(
        size_t first_index,
        size_t count)
    : m_first_index(first_index)
    , m_count(count)
    {
    }

    /// Get the index of the first comment of the run in the comments of the module.
    size_t get_first_index() const { return m_first_index; }

    /// Get the number of comments of the run.
    size_t get_count() const { return m_count; }

private:
    /// The index of the first comment of the run.
    size_t m_first_index;

    /// The number of comments of the run.
    size_t m_count;
};

/// The table that tells which comments of a module document which of its top-level declarations
/// and which of the members (the fields of a struct, the values of an enum) of these.
///
/// The table finds the comments by positions only, the module has no source text. It follows the
/// rules of Clang (see RawCommentList and ASTContext::getRawCommentForDeclNoCache), only comments
/// that are Doxygen comments are looked at (see doc::find_doxygen_marker), ordinary comments are
/// ignored:
///
/// - Consecutive line comments of the same kind, like several lines of "///", are one run. Block
///   comments are runs of their own. A comment that is not at the top level of the module (inside
///   a declaration) is never part of a run.
/// - A declaration is documented by the last documentation comment ("///", "/** */") run that is
///   in front of it and behind the previous declaration. Anything between two declarations is a
///   comment, "export" or "declarative", so there is no need to look at tokens.
/// - If there is no such comment, it is documented by a trailing comment ("///<", "/**< */")
///   that starts on the line where the declaration ends and is the first comment behind it.
///
/// The members of a struct or an enum follow the same rules, inside the body of the type: a
/// member is documented by the last documentation run in front of it, behind the previous member
/// (or behind the name and the annotations of the type, for the first member), or else by a
/// trailing comment that starts on the line where the member ends. A member ends with its last
/// part (the name, the initializer or the annotations), the separator ("," or ";") has no
/// position. A member that has no position is not documented.
///
/// The table is built when it is constructed and never changes.
class Doc_comment_table {
public:
    /// Constructor.
    ///
    /// \param alloc   the allocator
    /// \param module  the module, must have comments and all of its declarations; it must not be
    ///                changed while the table is used
    Doc_comment_table(
        IAllocator   *alloc,
        Module const *module);

    /// Find the run of comments that document a declaration.
    ///
    /// \param declaration  a top-level declaration of the module
    ///
    /// \return the run, or NULL if the declaration has no documentation comment; the run is owned
    ///         by the table
    Comment_run const *find_run(IDeclaration const *declaration) const;

    /// Find the run of comments that document a member of a struct or an enum.
    ///
    /// \param member_name  the name of a field of a struct declaration or of a value of an enum
    ///                     declaration of the module
    ///
    /// \return the run, or NULL if the member has no documentation comment; the run is owned by
    ///         the table
    Comment_run const *find_member_run(ISimple_name const *member_name) const;

private:
    // Not copyable.
    Doc_comment_table(Doc_comment_table const &) MDL_DELETED_FUNCTION;
    // Not assignable.
    Doc_comment_table &operator=(Doc_comment_table const &) MDL_DELETED_FUNCTION;

private:
    typedef ptr_hash_map<IDeclaration const, Comment_run>::Type Run_map;

    /// The runs of comments, by the declaration that they document.
    Run_map m_runs;

    typedef ptr_hash_map<ISimple_name const, Comment_run>::Type Member_run_map;

    /// The runs of comments, by the name of the member that they document.
    Member_run_map m_member_runs;
};

}  // mdl
}  // mi

#endif
