/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
#pragma once

#include <llvm/Pass.h>

namespace llvm {
namespace sl {

/// This pass computes a reducible AST above the control flow.
/// Irreducible control flow is removed using "Controlled Node Splitting".
class ControlledNodeSplittingPass : public FunctionPass
{
public:
    static char ID;

public:
    /// Constructor.
    ControlledNodeSplittingPass();

    /// Run this pass on the given function.
    ///
    /// \param function  the LLVM function
    bool runOnFunction(Function &function) final;

    /// Get the name of the pass.
    StringRef getPassName() const final {
        return "Controlled Node Splitting";
    }
};

/// Create the "Controlled Node Splitting" pass.
Pass *createControlledNodeSplittingPass();

} // sl
} // llvm
