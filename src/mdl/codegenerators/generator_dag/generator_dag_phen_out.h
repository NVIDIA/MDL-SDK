/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_GENERATOR_DAG_PHEN_OUT
#define MDL_GENERATOR_DAG_PHEN_OUT 1

#include <mdl/compiler/compilercore/compilercore_cc_conf.h>
#include <mdl/compiler/compilercore/compilercore_allocator.h>

#include <mi/mdl/mdl_generated_dag.h>

namespace mi {
namespace mdl {

typedef ptr_hash_map<DAG_node const, size_t>::Type Phen_out_map;

/// A helper class computing the phen-out for every expression that is visited.
class Calc_phen_out : public IDAG_ir_visitor
{
public:
    /// Constructor.
    ///
    /// \param phen_outs  the phen-out map will be filled
    Calc_phen_out(Phen_out_map &phen_outs)
        : m_phen_outs(phen_outs)
    {
    }

    // Post-visit a Constant.
    void visit(DAG_constant *cnst) MDL_FINAL {}

    // Post-visit a variable (temporary).
    void visit(DAG_temporary *tmp) MDL_FINAL {
        MDL_ASSERT(!"There should be no temporaries at this point");
    }

    // Post-visit a call.
    void visit(DAG_call *call) MDL_FINAL
    {
        for (int i = 0, n = call->get_argument_count(); i < n; ++i) {
            DAG_node const *arg = call->get_argument(i);

            Phen_out_map::iterator it = m_phen_outs.find(arg);
            if (it == m_phen_outs.end()) {
                m_phen_outs[arg] = 1;
            } else {
                it->second += 1;
            }
        }
    }

    // Post-visit a Parameter.
    void visit(DAG_parameter *param) MDL_FINAL {}

    // Post-visit a Temporary.
    void visit(int index, DAG_node *init) MDL_FINAL {}

private:

    /// The phen-out count;
    Phen_out_map &m_phen_outs;
};

}  // mdl
}  // mi

#endif // MDL_GENERATOR_DAG_PHEN_OUT
