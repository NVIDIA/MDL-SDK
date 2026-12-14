/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_FUNC_HASH_H
#define MDL_COMPILERCORE_FUNC_HASH_H 1

#include "compilercore_cc_conf.h"
#include "compilercore_visitor.h"
#include "compilercore_call_graph.h"

namespace mi {
namespace mdl {

class Module;
class MDL;

///
/// Helper class to computer semantic hashes for function definitions
///
class Sema_hasher : protected Module_visitor {
public:
    /// Compute the hashes.
    ///
    /// \param alloc     the allocator
    /// \param mod       the module
    /// \param compiler  the MDL compiler
    static void run(
        IAllocator *alloc,
        Module     *mod,
        MDL        *compiler);

private:
    /// Compute the semantic hashes for all exported functions.
    void compute_hashes();

    /// Post visit a call expression.
    IExpression *post_visit(IExpression_call *expr) MDL_FINAL;

    /// Get the allocator.
    IAllocator *get_allocator() const { return m_cg.get_allocator(); }

private:
    /// Constructor.
    ///
    /// \param alloc     the allocator
    /// \param mod       the module
    /// \param compiler  the MDL compiler
    Sema_hasher(
        IAllocator *alloc,
        Module     *mod,
        MDL        *compiler);

private:
    /// The current module.
    Module &m_mod;

    /// The call graph.
    Call_graph m_cg;

    /// The MDL compiler.
    MDL *m_compiler;

    /// The definition of the currently processed function.
    Definition *m_curr_def;

    struct Hash_info {
        unsigned x;
    };

    typedef ptr_hash_map<Definition const, Hash_info *>::Type  Sema_hash_map;

    /// Maps definitions to sema hashes.
    Sema_hash_map m_hashes;

    typedef queue<Definition *>::Type Wait_queue;

    /// Wait queue.
    Wait_queue m_wq;


};

}  // mdl
}  // mi

#endif
