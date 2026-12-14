/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include "generator_dag_unit.h"
#include "generator_dag_generated_dag.h"
#include "generator_dag_serializer.h"

namespace mi {
namespace mdl {

// Register a new file name (for debug info) and get its ID.
size_t DAG_unit::register_file_name(
    char const *fname)
{
    m_dbg_fnames.push_back(Arena_strdup(m_arena, fname));
    return m_dbg_fnames.size();
}

// Get the file name of a debug info.
char const *DAG_unit::get_fname(size_t id) const
{
    if (id < m_dbg_fnames.size()) {
        return m_dbg_fnames[id];
    }
    return NULL;
}

// Get the file name of a debug info.
char const *DAG_unit::get_fname(DAG_DbgInfo dbg_info) const
{
    unsigned id = dbg_info.get_file_id();

    if (id == 0u) {
        if (dbg_info == DAG_DbgInfo::generated) {
            return "<generated>";
        }
        if (dbg_info == DAG_DbgInfo::builtin) {
            return "<builtin>";
        }
        MDL_ASSERT(!"unexpected special debug info");
    } else if (id <= m_dbg_fnames.size()) {
        return m_dbg_fnames[id - 1];
    }

    return NULL;
}

// Copy the file name table from another DAG_unit.
bool DAG_unit::copy_fname_table(DAG_unit const &other)
{
    if (!has_dbg_info()) {
        // as no file name was imported if debug info was disabled, assume false
        return false;
    }

    DAG_dbg_info_importer importer(*this, other);
    return importer.is_identity();
}

// Constructor.
DAG_dbg_info_importer::DAG_dbg_info_importer(
    DAG_unit       &destination,
    DAG_unit const &source)
: m_translate(false)
, m_is_identity(true)
, m_file_id_translation(destination.get_allocator())
{
    if (!destination.has_dbg_info() || !source.has_dbg_info()) {
        // we do not need translations if either the destination does not accept them OR
        // the source does not have them
        return;
    }

    size_t destination_count = destination.get_file_name_count();
    size_t source_count      = source.get_file_name_count();

    if (destination_count + source_count == 0) {
        // debug info is enabled, but does not exist
        return;
    }

    m_translate = true;
    m_file_id_translation.reserve(source_count);

    if (destination_count == 0) {
        // fast copy: the destination is empty, hence all file IDs stay identical by construction
        for (size_t i = 0; i < source_count; ++i) {
            size_t destination_id = destination.register_file_name(source.get_fname(i));

            m_file_id_translation.push_back(unsigned(destination_id));
        }
        return;
    }

    // with checking: register the file names that do not exist yet, and check whether every file
    // name has the same file ID in the destination as in the source
    typedef hash_map<char const *, size_t, cstring_hash, cstring_equal_to>::Type Fname_map;

    Fname_map fname_map(
        0, Fname_map::hasher(), Fname_map::key_equal(), destination.get_allocator());

    for (size_t i = 0; i < destination_count; ++i) {
        // file IDs start at 1, the first of equal file names wins
        fname_map.insert(Fname_map::value_type(destination.get_fname(i), i + 1));
    }

    for (size_t i = 0; i < source_count; ++i) {
        char const *fname = source.get_fname(i);

        size_t destination_id = 0;
        Fname_map::const_iterator it = fname_map.find(fname);
        if (it != fname_map.end()) {
            destination_id = it->second;
        } else {
            destination_id = destination.register_file_name(fname);
            fname_map.insert(Fname_map::value_type(fname, destination_id));
        }

        if (destination_id != i + 1) {
            m_is_identity = false;
        }
        m_file_id_translation.push_back(unsigned(destination_id));
    }
}

// Translates a debug info of the source unit into a debug info of the destination unit.
DAG_DbgInfo DAG_dbg_info_importer::import(DAG_DbgInfo source_dbg_info) const
{
    if (!m_translate) {
        return DAG_DbgInfo();
    }

    unsigned source_file_id = source_dbg_info.get_file_id();
    if (source_file_id == 0) {
        // either not available or special, does not need translation
        return source_dbg_info;
    }

    // translate: Note that the 0 is not stored in the translation table
    MDL_ASSERT(source_file_id <= m_file_id_translation.size() && "invalid debug info found");

    if (source_file_id <= m_file_id_translation.size()) {
        return DAG_DbgInfo(
            m_file_id_translation[source_file_id - 1],
            source_dbg_info.get_line(),
            source_dbg_info.get_column());
    }
    return DAG_DbgInfo();
}

// Get the name for a DAG node if there is any.
ISymbol const *DAG_unit::get_node_name(DAG_node const *n) const
{
    auto it = m_node_name_map.find(n);
    if (it != m_node_name_map.end()) {
        return it->second;
    }
    return nullptr;
}

// Serialize the factories of the unit. Must be called before the DAG nodes are serialized.
void DAG_unit::serialize_factories(DAG_serializer &dag_serializer) const
{
    m_sym_tab.serialize(dag_serializer);
    m_type_factory.serialize(dag_serializer);
    m_value_factory.serialize(dag_serializer);

    size_t n_files = m_dbg_fnames.size();
    dag_serializer.write_size_t(n_files);

    for (size_t i = 0; i < n_files; ++i) {
        dag_serializer.write_cstring(m_dbg_fnames[i]);
    }
}

// Serialize the node name maps of the unit. Must be called after the DAG nodes are serialized.
void DAG_unit::serialize_name_map(DAG_serializer &dag_serializer) const
{
    // serialize the node names
    size_t n_names = m_node_name_map.size();
    dag_serializer.write_size_t(n_names);
    for (auto const &it : m_node_name_map) {
        Tag_t t = dag_serializer.get_ir_node_tag(it.first);
        dag_serializer.write_encoded_tag(t);

        Tag_t s = dag_serializer.get_symbol_tag(it.second);
        dag_serializer.write_encoded_tag(s);
    }
}

// Deserialize the factories of the unit. Must be called before the DAG nodes are deserialized.
void DAG_unit::deserialize_factories(DAG_deserializer &dag_deserializer)
{
    m_sym_tab.deserialize(dag_deserializer);
    m_type_factory.deserialize(dag_deserializer);
    m_value_factory.deserialize(dag_deserializer);

    size_t n_files = dag_deserializer.read_size_t();
    m_dbg_fnames.reserve(n_files);

    for (size_t i = 0; i < n_files; ++i) {
        m_dbg_fnames.push_back(Arena_strdup(m_arena, dag_deserializer.read_cstring()));
    }
}

// Deserialize the node name maps of the unit. Must be called after the DAG nodes
// are deserialized.
void DAG_unit::deserialize_name_map(DAG_deserializer &dag_deserializer)
{
    // deserialize the node names
    size_t n_names = dag_deserializer.read_size_t();
    m_node_name_map.clear();
    for (size_t i = 0; i < n_names; ++i) {
        Tag_t t = dag_deserializer.read_encoded_tag();
        DAG_node const *node = dag_deserializer.get_ir_node(t);

        Tag_t s = dag_deserializer.read_encoded_tag();
        ISymbol const *sym = dag_deserializer.get_symbol(s);

        m_node_name_map[node] = sym;
    }
}

} // mdl
} // mi
