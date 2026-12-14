/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILER_HLSL_OPTIMIZER_H
#define MDL_COMPILER_HLSL_OPTIMIZER_H 1

#include "compiler_hlsl_cc_conf.h"
#include "compiler_hlsl_exprs.h"

#include "mdl/compiler/compilercore/compilercore_allocator.h"

namespace mi {
namespace mdl {
namespace hlsl {

class Compiler;
class Compilation_unit;
class Declaration;
class Decl_factory;
class Stmt;
class Symbol_table;
class Expr_factory;
class Stmt_factory;
class Value_factory;

/// This class implements the AST optimizer for the HLSL compiler.
class Optimizer {
public:
    /// Run the optimizer on this compilation unit.
    ///
    /// \param alloc           the allocator to be used
    /// \param compiler        the current compiler
    /// \param unit            the compilation unit to optimize
    /// \param opt_level       optimization level
    static void run(
        IAllocator        *alloc,
        Compiler          &compiler,
        Compilation_unit  &unit,
        int              opt_level);

private:
    /// Checks if two given expressions are semantically the same.
    bool same_expr(Expr *a, Expr *b) const;

    /// Creates an unary expression.
    Expr *create_unary(
        Expr_unary::Operator op,
        Expr                *arg,
        Location const      &pos);

    /// Optimize vector constructors.
    ///
    /// \param const  a call to a vector elemental constructor
    Expr *optimize_vector_constructor(
        Expr_call *constr);

    /// Check if the given binary expression is a vector swizzle.
    ///
    /// \param res_type  the result type
    /// \param lhs       left side of the swizzle
    /// \param rhs       the swizzle
    bool is_swizzle(
        Expr_binary *binary,
        Expr *lhs,
        Expr *rhs);

    /// Optimize a swizzle lhs.rhs.
    Expr *optimize_swizzle(
        Type *res_type,
        Expr *lhs,
        Expr *rhs);

    /// Optimize calls.
    Expr *optimize_call(Expr_call *call);

    /// Execute a function on the bodies of all HLSL functions.
    ///
    /// \param body_func  execute on all statements of a function body
    /// \param expr_func  execute on all expressions of a function body
    void run_on_function(
        Stmt *(Optimizer::* body_func)(Stmt *),
        Expr *(Optimizer::* expr_func)(Expr *));

    /// Run local optimizations.
    Declaration *local_opt(Declaration *decl);

    /// Run local optimizations.
    Stmt *local_opt(Stmt *stmt);

    /// Run local optimizations.
    Expr *local_opt(Expr *expr);

    /// Run local optimizations.
    void local_opt();

private:
    /// Constructor.
    ///
    /// \param alloc           the allocator to be used
    /// \param compiler        the current compiler
    /// \param unit            the compilation unit to optimize
    /// \param opt_level       optimization level
    Optimizer(
        IAllocator       *alloc,
        Compiler         &compiler,
        Compilation_unit &unit,
        int              opt_level);

private:
    // no copy constructor.
    Optimizer(Optimizer const &) HLSL_DELETED_FUNCTION;
    // no assignment.
    Optimizer &operator=(Optimizer const &) HLSL_DELETED_FUNCTION;

private:
    /// The allocator.
    IAllocator *m_alloc;

    /// The HLSL compiler.
    Compiler &m_compiler;

    /// The current compilation unit.
    Compilation_unit &m_unit;

    /// The statement factory of the current unit.
    Stmt_factory &m_sf;

    /// The Expression factory of the current unit.
    Expr_factory &m_ef;

    /// The Declaration factory of the current unit.
    Decl_factory &m_df;

    /// The value factory of the current unit.
    Value_factory &m_value_factory;

    /// The symbol table of the current unit.
    Symbol_table &m_symtab;

    /// Current optimizer level.
    int m_opt_level;
};

}  // hlsl
}  // mdl
}  // mi

#endif
