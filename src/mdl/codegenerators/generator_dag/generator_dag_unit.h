/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_GENERATOR_DAG_UNIT_H
#define MDL_GENERATOR_DAG_UNIT_H 1

#include <mi/mdl/mdl_generated_dag.h>

#include "mdl/compiler/compilercore/compilercore_allocator.h"
#include "mdl/compiler/compilercore/compilercore_symbols.h"
#include "mdl/compiler/compilercore/compilercore_factories.h"
#include "mdl/compiler/compilercore/compilercore_mdl.h"

namespace mi {
namespace mdl {

class DAG_serializer;
class DAG_deserializer;
class Position;

/// A DAG unit holds all additional data regarding a DAG that forms a "unit".
/// So far, this is the DAG debug info only.
class DAG_unit {
public:
    typedef unsigned File_ID;
    typedef unsigned Lineno_type;

    /// The type of maps from DAG nodes to names.
    typedef ptr_hash_map<DAG_node const, ISymbol const *>::Type Node_name_map;

    /// True, if debug info is enabled.
    bool has_dbg_info() const { return m_has_dbg_info; }

    /// Constructor.
    ///
    /// \param compiler           the MDL compiler
    /// \param enable_debug_info  if True, debug info is enabled
    DAG_unit(
        MDL  *compiler,
        bool enable_debug_info)
    : m_arena(compiler->get_allocator())
    , m_sym_tab(m_arena)
    , m_type_factory(m_arena, compiler->get_type_factory(), m_sym_tab)
    , m_value_factory(m_arena, m_type_factory)
    , m_node_name_map(compiler->get_allocator())
    , m_cse_nodes_with_different_names(false)
    , m_dbg_fnames(compiler->get_allocator())
    , m_has_dbg_info(enable_debug_info)
    {}

    /// Get the allocator.
    IAllocator *get_allocator() { return m_arena.get_allocator(); }

    /// Get the memory arena.
    Memory_arena &get_arena() { return m_arena; }

    /// Get the memory arena.
    Memory_arena const &get_arena() const { return m_arena; }

    /// Get the symbol table of this unit.
    Symbol_table &get_symbol_table() { return m_sym_tab; }

    /// Get the symbol table of this unit.
    Symbol_table const &get_symbol_table() const { return m_sym_tab; }

    /// Get the type factory of this unit.
    Type_factory &get_type_factory() { return m_type_factory; }

    /// Get the type factory of this unit.
    Type_factory const &get_type_factory() const { return m_type_factory; }

    /// Get the value factory of this unit.
    Value_factory &get_value_factory() { return m_value_factory; }

    /// Get the value factory of this unit.
    Value_factory const &get_value_factory() const { return m_value_factory; }

    /// Get or create a new shared Symbol for the given name.
    ///
    /// \param name  the shared symbol name to lookup
    ///
    /// \return the symbol for this  name, creates one if not exists
    ISymbol const *get_shared_symbol(char const *name) {
        return m_sym_tab.get_shared_symbol(name);
    }

    /// Import a category from another type factory.
    ///
    /// \param cat  the category to import
    MDL_CHECK_RESULT IStruct_category const *import_category(
        IStruct_category const *cat) {
        return m_type_factory.import_category(cat);
    }

    /// Import a type.
    ///
    /// \param type  the type to import
    MDL_CHECK_RESULT IType const *import(IType const *type) {
        return m_type_factory.import(type);
    }

    /// Import a value.
    ///
    /// \param value  the value to import
    MDL_CHECK_RESULT IValue const *import(IValue const *value) {
        return m_value_factory.import(value);
    }

    /// Get the equivalent type for a given type in our type factory or return NULL if
    /// type is not imported.
    ///
    /// \param type  the type to import
    ///
    /// \note Similar to import(), but does not create new types and does not support
    ///       function and abstract array types.
    IType const *get_equal(IType const *type) const { return m_type_factory.get_equal(type); }

    /// Register a new file name (for debug info) and get its ID.
    ///
    /// \param fname  the file name
    ///
    /// \note The zero value is reserved for "no debug info", hence the returned file ID
    ///       is always >= 1.
    /// \note This method does NOT check if the file name is already registered, it should
    ///       only be called from a Dag_builder.
    size_t register_file_name(char const *fname);

    /// Get the number of registered file names.
    size_t get_file_name_count() const { return m_dbg_fnames.size(); }

    /// Get the file name of a debug info for a file ID.
    ///
    /// \param id  the file index (which is the ID minus 1)
    ///
    /// \return the file name or nullptr if the index is out of bounds
    char const *get_fname(size_t id) const;

    /// Get the file name of a debug info.
    ///
    /// \param dbg_info  the debug info
    ///
    /// \return the file name or nullptr if the debug info is not valid
    ///
    /// \note Returns "<generated>" or "<builtin>" for the special debug info values.
    char const *get_fname(DAG_DbgInfo dbg_info) const;

    /// Get the line of a debug info.
    ///
    /// \param dbg_info  the debug info
    unsigned get_line(DAG_DbgInfo dbg_info) const { return dbg_info.get_line(); }

    /// Copy the file name table from another DAG_unit.
    ///
    /// \param other  another DAG_unit
    ///
    /// \return true if the file IDs of other are identical to the file IDs of this unit after the
    ///         copy, i.e., DAG_DbgInfo of other can be used in this unit without translation.
    ///         This is always the case if the file name table of this unit was empty before.
    ///         Otherwise false, if at least one file name of other has a different file ID in
    ///         this unit (including if debug info is disabled for this unit). The file names of
    ///         other that did not exist so far are appended to the file name table of this unit
    ///         in all cases, but DAG_DbgInfo of other must be translated if false is returned.
    ///
    /// \note If this unit already has file names, a file name of other that is already known has
    ///       the ID that it already has in this unit, no duplicates are added.
    bool copy_fname_table(DAG_unit const &other);

    /// Check if this unit owns the given DAG node.
    ///
    /// \param n  the DAG node
    ///
    /// \return true if the node is owned by this unit, false otherwise
    MDL_CHECK_RESULT bool is_owner(DAG_node const *n) const { return m_arena.contains(n); }

    /// Import a symbol.
    ///
    /// \param sym  the symbol to import
    ///
    /// \return the imported symbol
    ISymbol const *import_symbol(ISymbol const *sym) {
        return m_sym_tab.get_symbol(sym->get_name());
    }

    /// Get the node name map.
    ///
    /// \return the node name map
    ///
    /// \note The node name map is a map from DAG nodes to their associated names (represented
    ///       as a symbol).
    DAG_unit::Node_name_map const &get_node_name_map() const {
        return m_node_name_map;
    }

    /// Set the name for a DAG node.
    ///
    /// \param n    the DAG node
    /// \param sym  the symbol of the name
    void set_node_name(DAG_node const *n, ISymbol const *sym) {
        m_node_name_map[n] = sym;
    }

    /// Get the name for a DAG node if there is any.
    ///
    /// \param n  the DAG node
    ///
    /// \return  the symbol of the name or nullptr if there is no associated name for the node
    ///
    /// \note The "name" of a node is the name of the let temporary that the user assigned to
    ///       the the expression that is represented by the node. If there is more then one such
    ///       temporary, it is undefined which one is returned.
    ISymbol const *get_node_name(DAG_node const *n) const;

    /// Get the name for a DAG node used by the common subexpression elimination (CSE) algorithm.
    ///
    /// \param n  the DAG node
    ///
    /// \return  The symbol of the name or nullptr if there is no associated name for the node
    ///          or the name should not influence CSE (\see set_cse_nodes_with_different_names()).
    ISymbol const *get_cse_node_name(DAG_node const *n) const {
        if (m_cse_nodes_with_different_names) {
            return get_node_name(n);
        }
        return nullptr;
    }

    /// Set whether nodes with different names should be combined by the common subexpression
    /// elimination (CSE) algorithm.
    ///
    /// \param flag  If true, equal nodes with different names will be combined by the CSE
    ///              algorithm, otherwise they will not be combined.
    ///
    /// \return the previous value
    bool set_cse_nodes_with_different_names(bool flag) {
        bool old = m_cse_nodes_with_different_names;
        m_cse_nodes_with_different_names = flag;
        return old;
    }

    /// Serialize the unit. Must be called before the DAG nodes are serialized.
    ///
    /// \param serializer  the DAG IR serializer
    void serialize_factories(DAG_serializer &serializer) const;

    /// Serialize the node name maps of the unit. Must be called after the DAG nodes are serialized.
    ///
    /// \param serializer  the DAG IR serializer
    void serialize_name_map(DAG_serializer &serializer) const;

    /// Deserialize the unit. Must be called before the DAG nodes are deserialized.
    ///
    /// \param deserializer  the DAG IR deserializer
    void deserialize_factories(DAG_deserializer &deserializer);

    /// Deserialize the node name maps of the unit. Must be called after the DAG nodes
    /// are deserialized.
    ///
    /// \param deserializer  the DAG IR deserializer
    void deserialize_name_map(DAG_deserializer &deserializer);

private:
    /// The memory arena that contains all entities owned by this unit.
    Memory_arena m_arena;

    /// The symbol table of this unit
    Symbol_table m_sym_tab;

    /// The type factory of this unit.
    Type_factory m_type_factory;

    /// The value factory of this unit.
    Value_factory m_value_factory;

    /// The map for node names.
    Node_name_map m_node_name_map;

    /// If true, CSE nodes with different names.
    bool m_cse_nodes_with_different_names;

    typedef vector<char const *>::Type  Cstr_vector;

    /// List of registered file names for debug info.
    Cstr_vector m_dbg_fnames;

    /// True if debug info is enabled.
    bool m_has_dbg_info;
};

/// Imports the DAG debug infos of a source DAG_unit into a destination DAG_unit.
///
/// The file ID of a DAG_DbgInfo is only meaningful in the file name table of the DAG_unit that
/// owns it. If DAG nodes are copied from one unit to another, their debug infos must be
/// translated. This class is the single place that merges the file name tables of two units and
/// translates the debug infos accordingly.
class DAG_dbg_info_importer {
public:
    /// Constructor.
    ///
    /// Registers all file names of the source unit that are unknown to the destination unit in
    /// the latter.
    ///
    /// \param destination  the unit into which debug infos are imported
    /// \param source       the unit from which debug infos are imported
    ///
    /// \note No translation is possible (and needed) if either unit has debug info disabled, or
    ///       if both file name tables are empty. In that case import() returns the empty debug
    ///       info.
    DAG_dbg_info_importer(
        DAG_unit       &destination,
        DAG_unit const &source);

    DAG_dbg_info_importer(DAG_dbg_info_importer const &) MDL_DELETED_FUNCTION;
    DAG_dbg_info_importer &operator=(DAG_dbg_info_importer const &) MDL_DELETED_FUNCTION;

    /// Returns true if every file ID of the source unit is identical to the file ID of the
    /// same file in the destination unit, i.e., debug infos of the source unit could be used in
    /// the destination unit without translation.
    ///
    /// \note This is always the case if the file name table of the destination unit was empty
    ///       before the import.
    bool is_identity() const { return m_is_identity; }

    /// Translates a debug info of the source unit into a debug info of the destination unit.
    ///
    /// Line and column are unchanged. The special debug infos (empty, generated, builtin), which
    /// do not refer to the file name table, are returned unchanged.
    ///
    /// \param source_dbg_info  a debug info of the source unit
    ///
    /// \return the translated debug info, or the empty debug info if no translation is possible
    ///         (see the constructor), or if the file ID of \p source_dbg_info is invalid
    DAG_DbgInfo import(DAG_DbgInfo source_dbg_info) const;

private:
    /// True if debug infos are translated, false if import() always returns the empty debug info.
    bool m_translate;

    /// True if all file IDs of the source unit are identical in the destination unit.
    bool m_is_identity;

    /// Maps file IDs of the source unit to file IDs of the destination unit. The file ID i of the
    /// source unit is mapped to m_file_id_translation[i - 1] (file IDs start at 1).
    vector<unsigned>::Type m_file_id_translation;
};

} // mdl
} // mi

#endif // MDL_GENERATOR_DAG_UNIT_H
