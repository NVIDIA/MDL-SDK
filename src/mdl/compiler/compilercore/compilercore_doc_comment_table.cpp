/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <mi/mdl/mdl_positions.h>

#include "compilercore_comment.h"
#include "compilercore_doc_comment_table.h"
#include "compilercore_doxygen_lexer.h"
#include "compilercore_modules.h"
#include "compilercore_tools.h"

namespace mi {
namespace mdl {

namespace {

/// Check if a position (line and column) is in front of another one.
bool is_before(
    int line_a,
    int column_a,
    int line_b,
    int column_b)
{
    if (line_a != line_b) {
        return line_a < line_b;
    }
    return column_a < column_b;
}

/// The part of the source that something that can be documented takes: a top-level declaration,
/// or a member of a struct or an enum. Both ends are included.
class Source_extent {
public:
    /// Constructor.
    Source_extent(
        int begin_line,
        int begin_column,
        int end_line,
        int end_column)
    : m_begin_line(begin_line)
    , m_begin_column(begin_column)
    , m_end_line(end_line)
    , m_end_column(end_column)
    {
    }

    /// Constructor, takes the position of an AST node.
    explicit Source_extent(Position const &position)
    : m_begin_line(position.get_start_line())
    , m_begin_column(position.get_start_column())
    , m_end_line(position.get_end_line())
    , m_end_column(position.get_end_column())
    {
    }

    int get_begin_line() const { return m_begin_line; }
    int get_begin_column() const { return m_begin_column; }
    int get_end_line() const { return m_end_line; }
    int get_end_column() const { return m_end_column; }

    /// Check if the extent has a complete position, as the nodes that come from the source have.
    bool is_complete() const { return m_begin_line > 0 && m_end_line > 0; }

private:
    int m_begin_line;
    int m_begin_column;
    int m_end_line;
    int m_end_column;
};

/// Check if a top-level declaration can be used to find its comments: it must be a declaration
/// of the source with a complete position.
bool has_usable_position(IDeclaration const *declaration)
{
    if (declaration->get_kind() == IDeclaration::DK_INVALID) {
        return false;
    }
    return Source_extent(declaration->access_position()).is_complete();
}

/// Check if the begin of a comment is in front of the begin of an extent.
bool comment_begins_before(
    Comment const       &comment,
    Source_extent const &extent)
{
    return is_before(
        comment.get_begin_line(), comment.get_begin_column(),
        extent.get_begin_line(), extent.get_begin_column());
}

/// Check if the begin of a comment is behind the end of an extent.
bool comment_begins_behind(
    Comment const       &comment,
    Source_extent const &extent)
{
    return is_before(
        extent.get_end_line(), extent.get_end_column(),
        comment.get_begin_line(), comment.get_begin_column());
}

/// Check if the begin of a comment is in front of the end of an extent.
bool comment_begins_before_end(
    Comment const       &comment,
    Source_extent const &extent)
{
    return is_before(
        comment.get_begin_line(), comment.get_begin_column(),
        extent.get_end_line(), extent.get_end_column());
}

/// Get the latest end of the positions of the parts of a member that exist.
///
/// \param extent    the extent of the member so far, it has the begin and the end of the first part
/// \param position  the position of the next part of the member, if it has one
Source_extent extend_to_part(
    Source_extent const &extent,
    Position const      *position)
{
    if (position == NULL || position->get_end_line() <= 0 ||
        !is_before(
            extent.get_end_line(), extent.get_end_column(),
            position->get_end_line(), position->get_end_column()))
    {
        return extent;
    }
    return Source_extent(
        extent.get_begin_line(), extent.get_begin_column(),
        position->get_end_line(), position->get_end_column());
}

/// A run of Doxygen comments in the gap in front of an item, before it is known which item the
/// run documents. An item is a top-level declaration or a member of a struct or an enum.
///
/// The gap with the index N is the part of the source between the item N - 1 and the item N, so
/// the gap N is in front of the item N. The last gap is the one behind the last item.
class Gap_run {
public:
    /// Constructor.
    ///
    /// \param first_index  the index of the first comment of the run
    /// \param count        the number of comments of the run
    /// \param kind         the kind of the comments of the run, not DCK_ORDINARY
    /// \param gap          the index of the gap of the run
    /// \param begin_line   the line where the first comment of the run begins
    Gap_run(
        size_t                      first_index,
        size_t                      count,
        doc::Doxygen_comment_kind   kind,
        size_t                      gap,
        int                         begin_line)
    : m_run(first_index, count)
    , m_kind(kind)
    , m_gap(gap)
    , m_begin_line(begin_line)
    {
    }

    Comment_run const &get_run() const { return m_run; }

    doc::Doxygen_comment_kind get_kind() const { return m_kind; }

    size_t get_gap() const { return m_gap; }

    int get_begin_line() const { return m_begin_line; }

private:
    Comment_run               m_run;
    doc::Doxygen_comment_kind m_kind;
    size_t                    m_gap;
    int                       m_begin_line;
};

/// Check if a comment continues the run that ends with another comment.
///
/// Only the lines of a line comment can be joined: they must be of the same kind and style (so
/// "///" does not join "//!"), and on consecutive lines. The caller makes sure that nothing else
/// is between the two comments.
///
/// \param previous       the last comment of the run
/// \param previous_kind  the Doxygen kind of the previous comment
/// \param comment        the comment
/// \param kind           the Doxygen kind of the comment
bool continues_run(
    Comment const             &previous,
    doc::Doxygen_comment_kind previous_kind,
    Comment const             &comment,
    doc::Doxygen_comment_kind kind)
{
    if (previous.get_kind() != Comment::CK_LINE || comment.get_kind() != Comment::CK_LINE) {
        return false;
    }
    if (previous_kind != kind) {
        return false;
    }

    // the third character of a Doxygen line comment is its style: '/' or '!'
    if (previous.get_text()[2] != comment.get_text()[2]) {
        return false;
    }
    return comment.get_begin_line() == previous.get_end_line() + 1;
}

/// The run of comments that document an item.
class Item_run {
public:
    /// Constructor.
    ///
    /// \param item_index  the index of the item in the list that was given to find_runs()
    /// \param run         the run that documents the item
    Item_run(
        size_t             item_index,
        Comment_run const  &run)
    : m_item_index(item_index)
    , m_run(run)
    {
    }

    size_t get_item_index() const { return m_item_index; }

    Comment_run const &get_run() const { return m_run; }

private:
    size_t      m_item_index;
    Comment_run m_run;
};

/// Find the runs of Doxygen comments that document the items of a list, with the rules of the
/// Doc_comment_table.
///
/// The items are the top-level declarations of the module, or the members of one struct or enum.
///
/// \param alloc          the allocator
/// \param module         the module
/// \param first_comment  the index of the first comment of the module that is looked at
/// \param end_comment    the index behind the last comment of the module that is looked at; the
///                       comments in this range must begin behind the end of the item before the
///                       first item, and in front of the end of the container
/// \param items          the items in source order, all with a complete position
/// \param found          receives the run of each item that is documented
void find_runs(
    IAllocator                         *alloc,
    Module const                       *module,
    size_t                             first_comment,
    size_t                             end_comment,
    vector<Source_extent>::Type const  &items,
    vector<Item_run>::Type             &found)
{
    // Find the runs of Doxygen comments that are in the gaps between the items.
    vector<Gap_run>::Type runs(alloc);

    // the run that is built at the moment, if it has comments
    size_t                    open_first_index = 0;
    size_t                    open_count       = 0;
    size_t                    open_gap         = 0;
    doc::Doxygen_comment_kind open_kind        = doc::DCK_ORDINARY;
    int                       open_begin_line  = 0;
    Comment const             *open_last       = NULL;

    // the index of the first item that begins behind the comment, the gap of the comment
    size_t gap = 0;

    for (size_t i = first_comment; i < end_comment; ++i) {
        Comment const &comment = *module->get_comment(i);

        doc::Doxygen_comment_kind const kind = doc::find_doxygen_marker(comment).get_kind();
        if (kind == doc::DCK_ORDINARY) {
            continue;
        }

        // skip the items that begin before the comment
        while (gap < items.size() && !comment_begins_before(comment, items[gap])) {
            ++gap;
        }

        // A comment that starts inside the previous item is not between the items.
        if (gap > 0 && !comment_begins_behind(comment, items[gap - 1])) {
            continue;
        }

        if (open_count > 0 && open_gap == gap &&
            continues_run(*open_last, open_kind, comment, kind))
        {
            ++open_count;
            open_last = &comment;
            continue;
        }

        if (open_count > 0) {
            runs.push_back(
                Gap_run(open_first_index, open_count, open_kind, open_gap, open_begin_line));
        }
        open_first_index = i;
        open_count       = 1;
        open_gap         = gap;
        open_kind        = kind;
        open_begin_line  = comment.get_begin_line();
        open_last        = &comment;
    }
    if (open_count > 0) {
        runs.push_back(
            Gap_run(open_first_index, open_count, open_kind, open_gap, open_begin_line));
    }

    // The runs of the gap G are runs[gap_start[G]] ... runs[gap_start[G + 1] - 1].
    size_t const gap_count = items.size() + 1;
    vector<size_t>::Type gap_start(gap_count + 1, runs.size(), alloc);
    for (size_t r = runs.size(); r > 0; --r) {
        gap_start[runs[r - 1].get_gap()] = r - 1;
    }
    for (size_t g = gap_count; g > 0; --g) {
        if (gap_start[g - 1] > gap_start[g]) {
            gap_start[g - 1] = gap_start[g];
        }
    }

    for (size_t d = 0; d < items.size(); ++d) {
        // the last run in front of the item, if it is a documentation comment
        size_t const in_front_begin = gap_start[d];
        size_t const in_front_end   = gap_start[d + 1];
        if (in_front_begin < in_front_end) {
            Gap_run const &last = runs[in_front_end - 1];
            if (last.get_kind() == doc::DCK_DOCUMENTATION) {
                found.push_back(Item_run(d, last.get_run()));
                continue;
            }
        }

        // otherwise the first run behind the item, if it is a trailing comment that begins in the
        // last line of the item
        size_t const behind_begin = gap_start[d + 1];
        size_t const behind_end   = gap_start[d + 2];
        if (behind_begin < behind_end) {
            Gap_run const &first = runs[behind_begin];
            if (first.get_kind() == doc::DCK_TRAILING &&
                first.get_begin_line() == items[d].get_end_line())
            {
                found.push_back(Item_run(d, first.get_run()));
            }
        }
    }
}

/// Collect the members of a struct declaration that can be documented.
///
/// \param declaration  the struct declaration
/// \param extents      receives the extent of each member
/// \param names        receives the name of each member, parallel to extents
///
/// \return the end of the part of the declaration in front of the body: the name, the category
///         and the annotations of the struct
Source_extent collect_struct_members(
    IDeclaration_type_struct const     &declaration,
    vector<Source_extent>::Type        &extents,
    vector<ISimple_name const *>::Type &names)
{
    Source_extent header_end(declaration.get_name()->access_position());
    if (IQualified_name const *category = declaration.get_struct_category_name()) {
        header_end = extend_to_part(header_end, &category->access_position());
    }
    if (IAnnotation_block const *annotations = declaration.get_annotations()) {
        header_end = extend_to_part(header_end, &annotations->access_position());
    }

    for (int i = 0, n = declaration.get_field_count(); i < n; ++i) {
        ISimple_name const *name = declaration.get_field_name(i);

        // a member begins with its type name and ends with its last part
        Source_extent extent(declaration.get_field_type_name(i)->access_position());
        extent = extend_to_part(extent, &name->access_position());
        if (IExpression const *init = declaration.get_field_init(i)) {
            extent = extend_to_part(extent, &init->access_position());
        }
        if (IAnnotation_block const *annotations = declaration.get_annotations(i)) {
            extent = extend_to_part(extent, &annotations->access_position());
        }

        if (extent.is_complete()) {
            extents.push_back(extent);
            names.push_back(name);
        }
    }
    return header_end;
}

/// Collect the members of an enum declaration that can be documented.
///
/// \param declaration  the enum declaration
/// \param extents      receives the extent of each member
/// \param names        receives the name of each member, parallel to extents
///
/// \return the end of the part of the declaration in front of the body: the name and the
///         annotations of the enum
Source_extent collect_enum_members(
    IDeclaration_type_enum const       &declaration,
    vector<Source_extent>::Type        &extents,
    vector<ISimple_name const *>::Type &names)
{
    Source_extent header_end(declaration.get_name()->access_position());
    if (IAnnotation_block const *annotations = declaration.get_annotations()) {
        header_end = extend_to_part(header_end, &annotations->access_position());
    }

    for (size_t i = 0, n = declaration.get_value_count(); i < n; ++i) {
        ISimple_name const *name = declaration.get_value_name(int(i));

        // a member begins with its name and ends with its last part
        Source_extent extent(name->access_position());
        if (IExpression const *init = declaration.get_value_init(int(i))) {
            extent = extend_to_part(extent, &init->access_position());
        }
        if (IAnnotation_block const *annotations = declaration.get_annotations(int(i))) {
            extent = extend_to_part(extent, &annotations->access_position());
        }

        if (extent.is_complete()) {
            extents.push_back(extent);
            names.push_back(name);
        }
    }
    return header_end;
}

}  // anonymous

// Constructor.
Doc_comment_table::Doc_comment_table(
    IAllocator   *alloc,
    Module const *module)
: m_runs(0, Run_map::hasher(), Run_map::key_equal(), alloc)
, m_member_runs(0, Member_run_map::hasher(), Member_run_map::key_equal(), alloc)
{
    // The declarations that can be used, in source order.
    vector<IDeclaration const *>::Type declarations(alloc);
    vector<Source_extent>::Type        extents(alloc);
    for (size_t i = 0, n = module->get_declaration_count(); i < n; ++i) {
        IDeclaration const *declaration = module->get_declaration(i);
        if (has_usable_position(declaration)) {
            declarations.push_back(declaration);
            extents.push_back(Source_extent(declaration->access_position()));
        }
    }

    // The documentation of the top-level declarations. A comment that starts inside a declaration
    // is skipped.
    {
        vector<Item_run>::Type found(alloc);
        find_runs(alloc, module, 0, module->get_comment_count(), extents, found);

        for (size_t i = 0; i < found.size(); ++i) {
            m_runs.insert(
                std::make_pair(declarations[found[i].get_item_index()], found[i].get_run()));
        }
    }

    // The documentation of the members of the structs and the enums. The comments that start
    // inside the declaration, behind its name and its annotations, are the ones to look at. The
    // comments are in source order, like the declarations, so the search never goes back.
    size_t const comment_count = module->get_comment_count();
    size_t       next_comment  = 0;

    for (size_t d = 0; d < declarations.size(); ++d) {
        IDeclaration const *declaration = declarations[d];

        vector<Source_extent>::Type        member_extents(alloc);
        vector<ISimple_name const *>::Type member_names(alloc);

        IDeclaration::Kind const kind = declaration->get_kind();
        if (kind != IDeclaration::DK_TYPE_STRUCT && kind != IDeclaration::DK_TYPE_ENUM) {
            continue;
        }

        Source_extent const header_end = (kind == IDeclaration::DK_TYPE_STRUCT) ?
            collect_struct_members(
                *cast<IDeclaration_type_struct>(declaration), member_extents, member_names) :
            collect_enum_members(
                *cast<IDeclaration_type_enum>(declaration), member_extents, member_names);
        if (member_extents.empty() || !header_end.is_complete()) {
            continue;
        }

        // the comments of the body: they begin behind the header and in front of the end of the
        // declaration
        while (next_comment < comment_count &&
               !comment_begins_behind(*module->get_comment(next_comment), header_end))
        {
            ++next_comment;
        }
        size_t const first_comment = next_comment;
        while (next_comment < comment_count &&
               comment_begins_before_end(*module->get_comment(next_comment), extents[d]))
        {
            ++next_comment;
        }

        vector<Item_run>::Type found(alloc);
        find_runs(alloc, module, first_comment, next_comment, member_extents, found);

        for (size_t i = 0; i < found.size(); ++i) {
            m_member_runs.insert(
                std::make_pair(member_names[found[i].get_item_index()], found[i].get_run()));
        }
    }
}

// Find the run of comments that document a member.
Comment_run const *Doc_comment_table::find_member_run(ISimple_name const *member_name) const
{
    Member_run_map::const_iterator it = m_member_runs.find(member_name);
    if (it == m_member_runs.end()) {
        return NULL;
    }
    return &it->second;
}

// Find the run of comments that document a declaration.
Comment_run const *Doc_comment_table::find_run(IDeclaration const *declaration) const
{
    Run_map::const_iterator it = m_runs.find(declaration);
    if (it == m_runs.end()) {
        return NULL;
    }
    return &it->second;
}

}  // mdl
}  // mi
