/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_GENERATOR_JIT_SL_PASSES_H
#define MDL_GENERATOR_JIT_SL_PASSES_H 1

namespace mi {
namespace mdl {
class LLVM_code_generator;
} // mdl
} // mi

namespace llvm {
class Pass;

namespace sl {

/// Creates a pass that removes any pointer selects.
/// Basically, it transforms
///
///   *(cond ? ptr1 : ptr2)
///
/// into
///
///   cond ? *ptr1 : *ptr2
///
/// This operation is safe in general, because the single Load/Store
/// is replaced by an if.
llvm::Pass *createHandlePointerSelectsPass();

/// Creates a pass that removes any memory PHIs where all input values are the same or undefined.
llvm::Pass *createRemovePointerPHIsPass();

/// Creates a pass that replaces some constructs that are not directly supported by GLSL,
/// in particular and and or on boolean vector.
llvm::Pass *createRemoveBoolVectorOPsPass(
    mi::mdl::LLVM_code_generator &code_gen);

}  // sl
}  // llvm

#endif // MDL_GENERATOR_JIT_SL_PASSES_H
