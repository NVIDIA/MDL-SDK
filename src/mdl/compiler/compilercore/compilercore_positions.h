/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_POSITIONS_H
#define MDL_COMPILERCORE_POSITIONS_H 1

#include <mi/mdl/mdl_positions.h>
#include "compilercore_cc_conf.h"
#include "compilercore_memory_arena.h"

namespace mi {
namespace mdl {

class Entity_serializer;
class Entity_deserializer;

/// Implementation of the Position interface.
class Position_impl : public Position {
    typedef Position Base;
    template<typename T> friend class Expr_base;
    template<typename T> friend class Stmt_base;
    template<typename T> friend class Decl_base;
    template<typename T> friend class Parameter_base;
    template<typename T> friend class Argument_base;
    friend class Annotation;
    friend class Annotation_block;
    friend class Simple_name;
    friend class Qualified_name;
    friend class Type_name;
    friend class Arena_builder;
    friend class Sema_analysis;
    friend class Message;
    friend class Messages_impl;
    friend class Syntax_error;
    friend class NT_analysis;
    friend class GLSL_code_generator;
public:

    /// Get the start line.
    int get_start_line() const MDL_FINAL;

    /// Set the start line.
    void set_start_line(int line) MDL_FINAL;

    /// Get the start column.
    int get_start_column() const MDL_FINAL;

    /// Set the start column.
    void set_start_column(int column) MDL_FINAL;

    /// Get the end line.
    int get_end_line() const MDL_FINAL;

    /// Set the end line.
    void set_end_line(int line) MDL_FINAL;

    /// Get the end column.
    int get_end_column() const MDL_FINAL;

    /// Set the end column.
    void set_end_column(int column) MDL_FINAL;

    /// Get the filename id.
    size_t get_filename_id() const MDL_FINAL;

    /// set the filename id.
    void set_filename_id(size_t id) MDL_FINAL;

    /// Check if the position is invalid.
    bool is_invalid() const {
        // an invalid start line is enough to check here
        return m_line == 0;
    }

public:
    /// Constructor.
    explicit Position_impl(int start_line, int start_column, int end_line, int end_column);

    /// Create a position from another one.
    ///
    /// \param other  the other position, if NULL, the ZERO position will be created
    explicit Position_impl(Position const *other);

private:
    /// Serialize this position.
    ///
    /// \param serializer  an entity serializer
    void serialize(Entity_serializer &serialiazer) const;

    /// Deserializing constructor.
    ///
    /// \param deserializer  an entity deserializer
    explicit Position_impl(Entity_deserializer &deserialiazer);

private:
    /// The (start) line number of this position.
    int m_line;

    /// The end line number of this position if provided.
    int m_end_line;

    /// The start column of this position if provided.
    int m_start_column;

    /// The end column of this position if provided.
    int m_end_column;

    /// The id of the module describing
    size_t m_filename_id;
};

}  // mdl
}  // mi

#endif
