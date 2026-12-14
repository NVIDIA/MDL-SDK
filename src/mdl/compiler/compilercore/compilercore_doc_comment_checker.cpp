/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <cstring>

#include <mi/mdl/mdl_annotations.h>
#include <mi/mdl/mdl_names.h>
#include <mi/mdl/mdl_symbols.h>

#include "compilercore_doc_comment_checker.h"
#include "compilercore_errors.h"
#include "compilercore_levenshtein_matcher.h"
#include "compilercore_messages.h"
#include "compilercore_positions.h"
#include "compilercore_tools.h"

namespace mi {
namespace mdl {

namespace {

/// Get the character that starts a command.
char get_marker_char(doc::Command_marker marker)
{
    return marker == doc::CM_AT ? '@' : '\\';
}

/// Check if a text of a comment is the same as a zero terminated string.
bool is_same_text(
    doc::Text_ref const &text,
    char const          *name)
{
    size_t const length = strlen(name);
    return text.size() == length && memcmp(text.data(), name, length) == 0;
}

/// Get the range of a command including its marker, but without its arguments and paragraph.
doc::Source_range get_command_range(doc::Block_command_node const &node)
{
    doc::Source_range const &range = node.get_range();
    int const length = 1 + static_cast<int>(strlen(node.get_command()->get_name()));

    return doc::Source_range(
        range.get_begin_offset(), range.get_begin_offset() + length,
        range.get_begin_line(), range.get_begin_column(),
        range.get_begin_line(), range.get_begin_column() + length - 1);
}

/// Check if a block of annotations contains anno::deprecated().
///
/// The annotation is found by its name, the last component of the name is "deprecated". In the
/// syntax-only mode the names are not resolved, so this is the best that can be done.
bool contains_deprecated_annotation(IAnnotation_block const *block)
{
    if (block == nullptr) {
        return false;
    }
    for (size_t i = 0, n = block->get_annotation_count(); i < n; ++i) {
        IQualified_name const *name = block->get_annotation(i)->get_name();

        int const component_count = name->get_component_count();
        if (component_count == 0) {
            continue;
        }
        ISimple_name const *last = name->get_component(component_count - 1);
        if (strcmp(last->get_symbol()->get_name(), "deprecated") == 0) {
            return true;
        }
    }
    return false;
}

/// Check if a declaration is marked with anno::deprecated().
bool has_deprecated_annotation(IDeclaration const *declaration)
{
    switch (declaration->get_kind()) {
    case IDeclaration::DK_ANNOTATION:
        return contains_deprecated_annotation(
            cast<IDeclaration_annotation>(declaration)->get_annotations());
    case IDeclaration::DK_STRUCT_CATEGORY:
        return contains_deprecated_annotation(
            cast<IDeclaration_struct_category>(declaration)->get_annotations());
    case IDeclaration::DK_TYPE_STRUCT:
        return contains_deprecated_annotation(
            cast<IDeclaration_type_struct>(declaration)->get_annotations());
    case IDeclaration::DK_TYPE_ENUM:
        return contains_deprecated_annotation(
            cast<IDeclaration_type_enum>(declaration)->get_annotations());
    case IDeclaration::DK_FUNCTION:
        return contains_deprecated_annotation(
            cast<IDeclaration_function>(declaration)->get_annotations());
    case IDeclaration::DK_MODULE:
        return contains_deprecated_annotation(
            cast<IDeclaration_module>(declaration)->get_annotations());
    case IDeclaration::DK_CONSTANT:
        {
            IDeclaration_constant const *constant = cast<IDeclaration_constant>(declaration);
            for (int i = 0, n = constant->get_constant_count(); i < n; ++i) {
                if (contains_deprecated_annotation(constant->get_annotations(i))) {
                    return true;
                }
            }
            return false;
        }
    case IDeclaration::DK_INVALID:
    case IDeclaration::DK_IMPORT:
    case IDeclaration::DK_TYPE_ALIAS:
    case IDeclaration::DK_VARIABLE:
    case IDeclaration::DK_NAMESPACE_ALIAS:
        return false;
    }
    return false;
}

/// The check of one comment. It remembers what was seen in the comment so far.
class Check_run {
public:
    /// Constructor.
    ///
    /// \param alloc        the allocator
    /// \param messages     receives the warnings
    /// \param function     the function that the checked comment documents, or NULL if it
    ///                     documents something that is not a function
    /// \param is_deprecated_by_annotation
    ///                     true if the documented declaration or member has anno::deprecated()
    Check_run(
        IAllocator                   *alloc,
        Messages_impl                &messages,
        IDeclaration_function const  *function,
        bool                         is_deprecated_by_annotation)
    : m_alloc(alloc)
    , m_messages(messages)
    , m_is_deprecated_by_annotation(is_deprecated_by_annotation)
    , m_function(function)
    , m_documented_params(alloc)
    , m_has_brief(false)
    , m_has_returns(false)
    {
    }

    /// Check all blocks of a comment.
    void check_comment(doc::Full_comment const *comment)
    {
        for (size_t i = 0, n = comment->get_block_count(); i < n; ++i) {
            check_block(comment->get_block(i));
        }
    }

private:
    // Not copyable.
    Check_run(Check_run const &) MDL_DELETED_FUNCTION;
    // Not assignable.
    Check_run &operator=(Check_run const &) MDL_DELETED_FUNCTION;

    /// Check a block of the comment.
    void check_block(doc::Block_node const *block)
    {
        // only the commands with a paragraph are checked, not the verbatim commands
        doc::Node_kind const kind = block->get_kind();
        if (kind != doc::NK_BLOCK_COMMAND && kind != doc::NK_PARAM_COMMAND) {
            return;
        }
        doc::Block_command_node const *command = doc::cast<doc::Block_command_node>(block);
        doc::Command_info const       *info    = command->get_command();

        if (!info->is_empty_paragraph_allowed() && !command->has_non_whitespace_paragraph()) {
            report_command(DOC_COMMENT_EMPTY_PARAGRAPH, *command);
        }

        if (info->is_param_command()) {
            check_param(*doc::cast<doc::Param_command_node>(block));
        }
        if (info->is_brief_command()) {
            check_duplicate(*command, m_has_brief);
        }
        if (info->is_returns_command()) {
            if (m_function == nullptr) {
                report_command(DOC_COMMENT_COMMAND_NOT_ON_FUNCTION, *command);
            }
            check_duplicate(*command, m_has_returns);
        }
        if (info->is_throws_command()) {
            report_command(DOC_COMMENT_NO_EXCEPTIONS, *command);
        }
        if (info->is_deprecated_command()) {
            int const code = m_is_deprecated_by_annotation ?
                DOC_COMMENT_DEPRECATED_REDUNDANT : DOC_COMMENT_DEPRECATED;
            report_command(code, *command);
        }
    }

    /// Check a \param command.
    void check_param(doc::Param_command_node const &command)
    {
        if (m_function == nullptr) {
            report_command(DOC_COMMENT_COMMAND_NOT_ON_FUNCTION, command);
            return;
        }
        if (!command.has_param_name()) {
            // the parser reads a \param without name, there is nothing to check
            return;
        }

        doc::Text_ref const &written = command.get_param_name();
        doc::Source_range const &range = command.get_param_name_range();

        string const name(written.data(), written.size(), m_alloc);

        if (!is_parameter_of_function(written)) {
            report_unknown_param(name, range);
            return;
        }

        for (size_t i = 0; i < m_documented_params.size(); ++i) {
            if (m_documented_params[i] == name) {
                Error_params params(m_alloc);
                params.add(name);
                report(DOC_COMMENT_PARAM_DUPLICATE, range, params);
                return;
            }
        }
        m_documented_params.push_back(name);
    }

    /// Check if a name is the name of a parameter of the function.
    bool is_parameter_of_function(doc::Text_ref const &name) const
    {
        for (int i = 0, n = m_function->get_parameter_count(); i < n; ++i) {
            char const *parameter_name =
                m_function->get_parameter(i)->get_name()->get_symbol()->get_name();
            if (is_same_text(name, parameter_name)) {
                return true;
            }
        }
        return false;
    }

    /// Report a name of a \param that is not a parameter of the function, and the parameter that
    /// was probably meant.
    void report_unknown_param(
        string const             &name,
        doc::Source_range const  &range)
    {
        char const *function_name = m_function->get_name()->get_symbol()->get_name();

        Levenshtein_matcher matcher(
            m_alloc, name.c_str(), name.size(), Levenshtein_matcher::AM_ACCEPT_FIRST);

        char const *best = nullptr;
        for (int i = 0, n = m_function->get_parameter_count(); i < n; ++i) {
            char const *parameter_name =
                m_function->get_parameter(i)->get_name()->get_symbol()->get_name();
            if (matcher.eval_candidate(parameter_name)) {
                best = parameter_name;
            }
        }

        Error_params params(m_alloc);
        params.add(name);
        params.add(function_name);
        if (matcher.has_match() && best != nullptr) {
            params.add(best);
            report(DOC_COMMENT_PARAM_NOT_FOUND_SUGGESTION, range, params);
        } else {
            report(DOC_COMMENT_PARAM_NOT_FOUND, range, params);
        }
    }

    /// Check if a command that must not be used twice was used before.
    ///
    /// \param command   the command
    /// \param was_seen  true if there was such a command before, set to true
    void check_duplicate(
        doc::Block_command_node const &command,
        bool                          &was_seen)
    {
        if (was_seen) {
            report_command(DOC_COMMENT_DUPLICATE_COMMAND, command);
        }
        was_seen = true;
    }

    /// Report a warning about a command, its only parameter is the command as written.
    ///
    /// \param code     the code of the warning
    /// \param command  the command
    void report_command(
        int                           code,
        doc::Block_command_node const &command)
    {
        string spelling(m_alloc);
        spelling += get_marker_char(command.get_marker());
        spelling += command.get_command()->get_name();

        Error_params params(m_alloc);
        params.add(spelling);
        report(code, get_command_range(command), params);
    }

    /// Report a warning.
    ///
    /// \param code    the code of the warning
    /// \param range   the range of the warning
    /// \param params  the parameters of the message
    void report(
        int                      code,
        doc::Source_range const  &range,
        Error_params const       &params)
    {
        string const text = m_messages.format_msg(code, 'D', params);

        Position_impl position(
            range.get_begin_line(),
            range.get_begin_column(),
            range.get_end_line(),
            range.get_end_column());
        m_messages.add_warning_message(code, 'D', /*mod_id=*/0, &position, text.c_str());
    }

private:
    /// The allocator.
    IAllocator *m_alloc;

    /// The messages.
    Messages_impl &m_messages;

    /// True if the documented declaration or member has anno::deprecated().
    bool m_is_deprecated_by_annotation;

    /// The documented function, nullptr if the comment documents something else.
    IDeclaration_function const *m_function;

    /// The names of the parameters that were documented so far.
    vector<string>::Type m_documented_params;

    /// True if there was a \brief.
    bool m_has_brief;

    /// True if there was a \return.
    bool m_has_returns;
};

}  // anonymous

// Constructor.
Doc_comment_checker::Doc_comment_checker(
    IAllocator    *alloc,
    Messages_impl &messages)
: m_alloc(alloc)
, m_messages(messages)
{
}

// Check the documentation comment of a declaration.
void Doc_comment_checker::check(
    IDeclaration const      *declaration,
    doc::Full_comment const *comment) const
{
    Check_run run(
        m_alloc,
        m_messages,
        as<IDeclaration_function>(declaration),
        has_deprecated_annotation(declaration));
    run.check_comment(comment);
}

// Check the documentation comment of a field of a struct or a value of an enum.
void Doc_comment_checker::check_member(
    IAnnotation_block const *annotations,
    doc::Full_comment const *comment) const
{
    Check_run run(
        m_alloc,
        m_messages,
        /*function=*/nullptr,
        contains_deprecated_annotation(annotations));
    run.check_comment(comment);
}

// Report that the documentation comment of a function prototype is ignored.
void Doc_comment_checker::report_ignored_prototype_comment(
    IDeclaration const      *prototype,
    doc::Full_comment const *comment) const
{
    IDeclaration_function const *function = cast<IDeclaration_function>(prototype);
    char const *function_name = function->get_name()->get_symbol()->get_name();

    Error_params params(m_alloc);
    params.add(function_name);

    int const code = DOC_COMMENT_PROTOTYPE_IGNORED;
    string const text = m_messages.format_msg(code, 'D', params);

    doc::Source_range const &range = comment->get_range();
    Position_impl position(
        range.get_begin_line(),
        range.get_begin_column(),
        range.get_end_line(),
        range.get_end_column());
    m_messages.add_warning_message(code, 'D', /*mod_id=*/0, &position, text.c_str());
}

}  // mdl
}  // mi
