/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
#pragma once

#include <map>

#include <llvm/Pass.h>

namespace mi {
namespace mdl {
// forward
class Type_mapper;
}
}

namespace llvm {

class BasicBlock;

namespace sl {

class Region;
class StructuredFunction;

/// This pass computes a structured control flow above the LLVM control flow.
/// Irreducible control flow is removed using "Controlled Node Splitting".
class StructuredControlFlowPass : public ModulePass
{
public:
    static char ID;

public:
    /// Constructor.
    ///
    /// \param type_mapper  the MDL type mapper.
    explicit StructuredControlFlowPass(
        mi::mdl::Type_mapper &type_mapper);

    /// Destructor.
    ~StructuredControlFlowPass() override;

    void getAnalysisUsage(
        AnalysisUsage &usage) const final;

    StringRef getPassName() const final {
        return "Structured Control Flow";
    }

    /// Process a whole module.
    bool runOnModule(Module &M) final;

    /// Get the structured function for the given LLVM function.
    /// Returns nullptr, if the LLVM function is unknown.
    StructuredFunction const *getStructuredFunction(
        llvm::Function *func) const
    {
        auto it = m_structured_function_map.find(func);
        if (it == m_structured_function_map.end()) {
            return nullptr;
        }
        return it->second;
    }

private:

private:
    /// The MDL type mapper.
    mi::mdl::Type_mapper &m_type_mapper;

    /// Map from LLVM functions to structured functions.
    std::map<llvm::Function *, StructuredFunction *> m_structured_function_map;
};

/// Creates a new AST compute pass.
///
/// \param type_mapper  the MDL type mapper.
Pass *createASTComputePass(mi::mdl::Type_mapper &type_mapper);


/// This pass ensures that loops only have one exit node as preparation
// for the StructuredControlFlowPass.
class LoopExitEnumerationPass : public FunctionPass
{
public:
    static char ID;

public:
    LoopExitEnumerationPass();

    void getAnalysisUsage(AnalysisUsage &usage) const final;

    bool runOnFunction(Function& function) final;

    StringRef getPassName() const final {
        return "Loop exit enumeration";
    }
};

Pass *createLoopExitEnumerationPass();

/// This pass converts switches to if cascades.
class UnswitchPass : public FunctionPass
{
public:
    static char ID;

public:
    UnswitchPass();

    void getAnalysisUsage(llvm::AnalysisUsage &usage) const final;

    bool runOnFunction(Function &function) final;

    StringRef getPassName() const final {
        return "Unswitch";
    }

private:
    /// Fixes the PHI nodes in the given block, when the predecessor old_pred is replaced
    /// by new_pred.
    static void fixPhis(
        BasicBlock *bb,
        BasicBlock *old_pred,
        BasicBlock *new_pred);

};

/// Creates the "unswitch" pass.
Pass *createUnswitchPass();

} // sl;
} // llvm;
