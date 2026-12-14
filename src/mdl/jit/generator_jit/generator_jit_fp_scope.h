/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_GENERATOR_JIT_FP_SCOPE_H
#define MDL_GENERATOR_JIT_FP_SCOPE_H 1

namespace mi {
namespace mdl {

/// RAII guard that arms FP-exception traps for the duration of the scope.
///
/// On construction the current thread's FP exception mask is saved and the
/// "hard" exceptions (invalid operation, divide-by-zero, overflow) are
/// unmasked, so JIT-compiled code that produces a NaN or Inf will fault and
/// be caught by the installed exception/signal handler. On destruction the
/// previously saved mask is restored exactly, leaving host code with the
/// same FP semantics it had before the scope was entered.
///
/// Intended usage: wrap every C++ entry point that calls into JIT-generated
/// code (see #mi::mdl::Target_code_fp_checked). Stack-scoped, exception-safe,
/// safely nestable -- an inner scope saves the already-unmasked state and
/// restores it on exit, so the outermost scope is the one that restores the
/// original masked default.
///
/// The guard touches only per-thread CPU state (Windows: _controlfp word /
/// POSIX: fenv exception-enable mask), so multiple threads using it do not
/// interfere.
class Jit_fp_scope {
public:
    /// Saves the current FP exception mask and unmasks invalid op,
    /// divide-by-zero, and overflow.
    Jit_fp_scope();

    /// Restores the FP exception mask that was active at construction time.
    ~Jit_fp_scope();

    Jit_fp_scope(Jit_fp_scope const &)            = delete;
    Jit_fp_scope &operator=(Jit_fp_scope const &) = delete;

private:
    // Opaque per-platform snapshot of the FP exception mask at construction.
    // Sized to fit both _controlfp's unsigned word on Windows and the int
    // returned by fegetexcept() on POSIX without dragging in <fenv.h>.
    unsigned m_saved;

    // True iff construction successfully modified the FP env. When false
    // the destructor is a no-op (e.g. _controlfp_s failed, or no-op build).
    bool     m_active;
};

} // namespace mdl
} // namespace mi

#endif // MDL_GENERATOR_JIT_FP_SCOPE_H
