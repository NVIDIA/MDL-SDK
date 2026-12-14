/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_GENERATOR_JIT_OPT_PASS_GATE_H
#define MDL_GENERATOR_JIT_OPT_PASS_GATE_H 1

#include "mdl/compiler/compilercore/compilercore_cc_conf.h"

#include <llvm/IR/OptBisect.h>
#include <llvm/Pass.h>

namespace llvm {
    class Function;
}

namespace mi {
namespace mdl {

/// Helper class to disable LLVM passes generating results we cannot handle in the SL code
/// generation.
class SLOptPassGate : public llvm::OptPassGate {
public:
    /// IRDescription is a textual description of the IR unit the pass is running
    /// over.
    bool shouldRunPass(
        const llvm::Pass *P,
        llvm::StringRef  IRDescription) MDL_FINAL
    {
        // Avoid this pass introducing irregular control flow
        if (P->getPassName() == "Jump Threading") {
            return false;
        }

        // This pass creates i33 values, which we currently cannot translate
        if (P->getPassName() == "Induction Variable Simplification") {
            return false;
        }

        // Let the HLSL compiler do loop unrolling to generate shorter code, not LLVM
        if (P->getPassName() == "Unroll loops") {
            return false;
        }

        // Don't turn while loops into do-while loops
        if (P->getPassName() == "Rotate Loops") {
            return false;
        }

        // Avoid introducing more memset and memcpy calls, which may introduce complex pointers
        if (P->getPassName() == "MemCpy Optimization") {
            return false;
        }

        return true;
    }

    /// isEnabled() should return true before calling shouldRunPass().
    bool isEnabled() const MDL_FINAL { return true; }
};

}  // mdl
}  // mi

#endif // MDL_GENERATOR_JIT_OPT_PASS_GATE_H
