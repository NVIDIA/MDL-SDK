/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_NAMES_H
#define MDL_COMPILERCORE_NAMES_H 1

#include <mi/mdl/mdl_names.h>

#include "compilercore_cc_conf.h"
#include "compilercore_memory_arena.h"

namespace mi {
namespace mdl {

class Symbol_table;

/// A factory for MDL AST names.
class Name_factory : public IName_factory
{
    friend class Module;
public:
    /// Return the error symbol.
    ISymbol const *get_error_symbol() const MDL_FINAL;

    /// Create a new symbol.
    ISymbol const *create_symbol(char const *name) MDL_FINAL;

    /// Creates a simple name.
    ///
    /// \param sym           the Symbol of the name
    /// \param start_line    the start line of this name in the input
    /// \param start_column  the start column of this name in the input
    /// \param end_line      the end line of this name in the input
    /// \param end_column    the end column of this name in the input
    ISimple_name *create_simple_name(
        ISymbol const *sym,
        int           start_line = 0,
        int           start_column = 0,
        int           end_line = 0,
        int           end_column = 0) MDL_FINAL;

    /// Creates a new (empty) qualified name.
    ///
    /// \param start_line    the start line of this name in the input
    /// \param start_column  the start column of this name in the input
    /// \param end_line      the end line of this name in the input
    /// \param end_column    the end column of this name in the input
    IQualified_name *create_qualified_name(
        int start_line = 0,
        int start_column = 0,
        int end_line = 0,
        int end_column = 0) MDL_FINAL;

    /// Creates a new type name.
    ///
    /// \param qualified_name  the qualified name of the type name
    /// \param start_line      the start line of this name in the input
    /// \param start_column    the start column of this name in the input
    /// \param end_line        the end line of this name in the input
    /// \param end_column      the end column of this name in the input
    IType_name *create_type_name(
        IQualified_name *qualified_name,
        int             start_line = 0,
        int             start_column = 0,
        int             end_line = 0,
        int             end_column = 0) MDL_FINAL;

private:
    /// Constructor.
    ///
    /// \param symtab  the symbol table for creating symbols
    /// \param arena   a memory arena that is used to allocate objects on
    explicit Name_factory(
        Symbol_table &symtab,
        Memory_arena &arena);

private:
    // non copyable
    Name_factory(Name_factory const &) MDL_DELETED_FUNCTION;
    Name_factory &operator=(Name_factory const &) MDL_DELETED_FUNCTION;

private:
    /// The symbol tabel for creating symbols;
    Symbol_table &m_sym_tab;

    /// Builder for names.
    Arena_builder m_builder;
};

}  // mdl
}  // mi

#endif
