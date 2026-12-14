/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <llvm/IR/Attributes.h>
#include <llvm/IR/Module.h>
#include <llvm/IR/PassManager.h>
#include <llvm/Analysis/OptimizationRemarkEmitter.h>
#include <llvm/PassRegistry.h>

#include <mdl/compiler/compilercore/compilercore_memory_arena.h>

#include "generator_jit_llvm_passes.h"

namespace {

using namespace llvm;

/// A very simple pass that removes unused function from libdevice.
/// All functions starting with "__nv_" and marked with AlwaysInline
/// will be removed.
class DeleteUnusedLibDevice : public llvm::ModulePass
{
public:
    /// Run the pass on the given module.
    bool runOnModule(llvm::Module &M) MDL_FINAL {
        bool changed = false;
        for (llvm::Module::iterator it(M.begin()), end(M.end()); it != end;) {
            llvm::Function *F = &*it;
            ++it;

            // intrinsics are not in the call graph, do not try to remove them neither remove
            // address taken or used functions, which might occur if optimizations are set to
            // a lower level.
            if (!F->isIntrinsic() && !F->hasAddressTaken() && isLibDeviceFunc(F))
            {
                if (F->use_empty()) {
                    M.getFunctionList().remove(F);
                    delete F;
                } else {
                    // still used? mark as internal to avoid causing duplicate symbol error in OptiX
                    F->setLinkage(llvm::GlobalValue::InternalLinkage);
                }
                changed = true;
            }
        }
        return changed;
    }

    /// Check if the given Function is from libDevice.
    bool isLibDeviceFunc(llvm::Function const *F) {
        llvm::AttributeList Attr = F->getAttributes();
        if (!Attr.hasAttribute(llvm::AttributeList::FunctionIndex, llvm::Attribute::AlwaysInline))
            return false;

        if (!F->getName().startswith("__nv_"))
            return false;

        return true;
    }

    /// Default Constructor.
    DeleteUnusedLibDevice() : ModulePass(ID) {}

public:
    static char ID; // Class identification, replacement for typeinfo
};

char DeleteUnusedLibDevice::ID = 0;
char &DeleteUnusedLibDeviceID = DeleteUnusedLibDevice::ID;

class FunctionInstCounter : public FunctionPass
{
public:
    static char ID;

    FunctionInstCounter()
    : FunctionPass(ID)
    {
        initializeFunctionInstCounterPass(*PassRegistry::getPassRegistry());
    }

    bool runOnFunction(Function &F) override
    {
        llvm::OptimizationRemarkEmitter ORE(&F);

        ORE.emit([&]() {
            return llvm::OptimizationRemark("funccount", "FunctionCount", &F)
                << "Function " << F.getName() << " "<< ore::NV("count", F.getInstructionCount());
        });

        return false;
    }
};

char FunctionInstCounter::ID = 0;

}  // anonymous

namespace llvm {

/// Creates our pass.
ModulePass *createDeleteUnusedLibDevicePass() {
    return new DeleteUnusedLibDevice();
}

FunctionPass *createFunctionInstCounterPass()
{
    return new FunctionInstCounter();
}

}  // llvm

INITIALIZE_PASS(DeleteUnusedLibDevice, "delete-unused-libdevice",
              "Delete unused LibDevice functions from a module", false, false)

INITIALIZE_PASS(FunctionInstCounter, "func-inst-count",
              "Function instruction counter", false, true)
