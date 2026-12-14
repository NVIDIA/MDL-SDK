/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#if !defined(_WIN32)
// POSIX counterpart to generator_jit_exceptions_win32.cpp.
//
// Win32 vectored exception handlers don't exist on Unix. The closest match is
// signal handling via sigaction() with SA_SIGINFO: SIGFPE corresponds to the
// floating-point exceptions caught by the Windows handler, SIGSEGV corresponds
// to access violations, and SIGBUS / SIGILL round out the obvious set. The
// third argument to the signal handler is a ucontext_t* which holds the saved
// register state (analogous to the Windows CONTEXT record).
//
// The technique is portable across Unix-like systems, but the in-memory
// layout of mcontext_t is OS- and architecture-specific. We currently
// support:
//   - Linux on x86_64, i386, aarch64                  (first class)
//   - macOS on x86_64, arm64                          (compiled, UNTESTED)
// Other Unix variants currently fall through to a compile-time error.
//
// One important caveat that doesn't apply on Windows: on x86 the FP-exception
// mask is set by default, so an invalid FP operation produces a NaN instead
// of a SIGFPE. FP traps are not armed process-wide; instead Jit_fp_scope
// unmasks FE_INVALID / FE_DIVBYZERO / FE_OVERFLOW via the glibc-extension
// feenableexcept() for the lifetime of the scope, and restores the previous
// mask on exit. enable_exception_handler() only installs the signal
// dispositions.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cinttypes>
#include <mutex>

#include <signal.h>

#if defined(__linux__) || defined(__APPLE__)
#  include <sys/ucontext.h>
#  include <fenv.h>
#else
#  error "Unsupported Unix-like platform for MDL JIT exception handler"
#endif

#include "mdl/compiler/compilercore/compilercore_assert.h"

#include "generator_jit_fp_scope.h"

namespace mi {
namespace mdl {

/// Print the stack trace.
///
/// \param exception_addr  the exception address
/// \param frame_addr      the frame address for the exception address
/// \param cpu_context     the CPU context
///
/// Defined in generator_jit_exceptions.cpp.
void print_stack_trace(
    uint64_t   exception_addr,
    uint64_t   frame_addr,
    void const *cpu_context);

/// Check if the given address is part of the jitted code. Defined in
/// generator_jit_exceptions.cpp.
bool inside_jitted_code(uint64_t address);

// ---------------------------------------------------------------------------
// Register access. Every (OS, architecture) pair has its own ucontext_t
// layout, so each accessor is #ifdef'ed accordingly. DWARF register numbering
// follows the System V psABIs (which is also what LLVM emits):
//
//   - x86_64:  0=RAX 1=RDX 2=RCX 3=RBX 4=RSI 5=RDI 6=RBP 7=RSP
//              8..15 = R8..R15, 16 = RIP
//   - i386:    0=EAX 1=ECX 2=EDX 3=EBX 4=ESP 5=EBP 6=ESI 7=EDI 8=EIP
//   - aarch64: 0..30 = X0..X30, 31 = SP, 32 = PC
// ---------------------------------------------------------------------------

// Get the instruction pointer from the CPU context.
uint64_t get_instruction_pointer(void const *context)
{
    ucontext_t const *uc = static_cast<ucontext_t const *>(context);
#if defined(__linux__) && defined(__x86_64__)
    return uint64_t(uc->uc_mcontext.gregs[REG_RIP]);
#elif defined(__linux__) && defined(__i386__)
    return uint64_t(uint32_t(uc->uc_mcontext.gregs[REG_EIP]));
#elif defined(__linux__) && defined(__aarch64__)
    return uint64_t(uc->uc_mcontext.pc);
#elif defined(__APPLE__) && defined(__x86_64__)
    return uint64_t(uc->uc_mcontext->__ss.__rip);
#elif defined(__APPLE__) && defined(__aarch64__)
    return uint64_t(uc->uc_mcontext->__ss.__pc);
#else
#  error "Unsupported architecture for MDL JIT exception handler"
    return 0;
#endif
}

// Get the frame pointer from the CPU context.
uint64_t get_frame_pointer(void const *context)
{
    ucontext_t const *uc = static_cast<ucontext_t const *>(context);
#if defined(__linux__) && defined(__x86_64__)
    return uint64_t(uc->uc_mcontext.gregs[REG_RBP]);
#elif defined(__linux__) && defined(__i386__)
    return uint64_t(uint32_t(uc->uc_mcontext.gregs[REG_EBP]));
#elif defined(__linux__) && defined(__aarch64__)
    // X29 is the architectural frame pointer on AArch64.
    return uint64_t(uc->uc_mcontext.regs[29]);
#elif defined(__APPLE__) && defined(__x86_64__)
    return uint64_t(uc->uc_mcontext->__ss.__rbp);
#elif defined(__APPLE__) && defined(__aarch64__)
    return uint64_t(uc->uc_mcontext->__ss.__fp);
#else
#  error "Unsupported architecture for MDL JIT exception handler"
    return 0;
#endif
}

// Get the value of a 64-bit DWARF register from the CPU context.
uint64_t get_dwarf_reg_64(int regid, void const *context)
{
    ucontext_t const *uc = static_cast<ucontext_t const *>(context);

#if defined(__linux__) && defined(__x86_64__)
    static int const dwarf_to_gregs[] = {
        REG_RAX, REG_RDX, REG_RCX, REG_RBX, REG_RSI, REG_RDI, REG_RBP, REG_RSP,
        REG_R8,  REG_R9,  REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15,
        REG_RIP
    };
    if (regid >= 0 &&
        size_t(regid) < sizeof(dwarf_to_gregs) / sizeof(dwarf_to_gregs[0])) {
        return uint64_t(uc->uc_mcontext.gregs[dwarf_to_gregs[regid]]);
    }
#elif defined(__linux__) && defined(__i386__)
    static int const dwarf_to_gregs[] = {
        REG_EAX, REG_ECX, REG_EDX, REG_EBX, REG_ESP, REG_EBP, REG_ESI, REG_EDI,
        REG_EIP
    };
    if (regid >= 0 &&
        size_t(regid) < sizeof(dwarf_to_gregs) / sizeof(dwarf_to_gregs[0])) {
        return uint64_t(uint32_t(uc->uc_mcontext.gregs[dwarf_to_gregs[regid]]));
    }
#elif defined(__linux__) && defined(__aarch64__)
    mcontext_t const &m = uc->uc_mcontext;
    if (regid >= 0 && regid <= 30) return uint64_t(m.regs[regid]);
    if (regid == 31)               return uint64_t(m.sp);
    if (regid == 32)               return uint64_t(m.pc);
#elif defined(__APPLE__) && defined(__x86_64__)
    auto const *ss = &uc->uc_mcontext->__ss;
    switch (regid) {
    case  0: return uint64_t(ss->__rax);
    case  1: return uint64_t(ss->__rdx);
    case  2: return uint64_t(ss->__rcx);
    case  3: return uint64_t(ss->__rbx);
    case  4: return uint64_t(ss->__rsi);
    case  5: return uint64_t(ss->__rdi);
    case  6: return uint64_t(ss->__rbp);
    case  7: return uint64_t(ss->__rsp);
    case  8: return uint64_t(ss->__r8);
    case  9: return uint64_t(ss->__r9);
    case 10: return uint64_t(ss->__r10);
    case 11: return uint64_t(ss->__r11);
    case 12: return uint64_t(ss->__r12);
    case 13: return uint64_t(ss->__r13);
    case 14: return uint64_t(ss->__r14);
    case 15: return uint64_t(ss->__r15);
    case 16: return uint64_t(ss->__rip);
    default: break;
    }
#elif defined(__APPLE__) && defined(__aarch64__)
    auto const *ss = &uc->uc_mcontext->__ss;
    if (regid >= 0 && regid <= 28) return uint64_t(ss->__x[regid]);
    if (regid == 29)               return uint64_t(ss->__fp);
    if (regid == 30)               return uint64_t(ss->__lr);
    if (regid == 31)               return uint64_t(ss->__sp);
    if (regid == 32)               return uint64_t(ss->__pc);
#else
#  error "Unsupported architecture for MDL JIT exception handler"
#endif

    MDL_ASSERT(!"Unexpected dwarf register");
    return 0;
}

// Get the value of a 128-bit DWARF register (XMM on x86/x86_64, NEON V on
// AArch64). On entry \p reg is zero-filled; on return it holds the raw 128
// bits of the requested register, or stays zero if the (arch, regid)
// combination is not supported.
bool get_dwarf_reg_128(uint32_t reg[4], int regid, void const *context)
{
    reg[0] = reg[1] = reg[2] = reg[3] = 0;
    ucontext_t const *uc = static_cast<ucontext_t const *>(context);

#if defined(__linux__) && defined(__x86_64__)
    // System V AMD64 DWARF: XMM0..XMM15 = 17..32.
    // uc_mcontext.fpregs is a pointer to struct _libc_fpstate; the XMM slots
    // are at fpregs->_xmm[0..15].
    if (regid >= 17 && regid <= 32 && uc->uc_mcontext.fpregs != nullptr) {
        auto const *fp = uc->uc_mcontext.fpregs;
        std::memcpy(reg, &fp->_xmm[regid - 17], 16);
        return true;
    }
#elif defined(__linux__) && defined(__aarch64__)
    // System V AArch64 DWARF: V0..V31 = 64..95.
    // The FP/SIMD state on Linux AArch64 is stored as one of the chained
    // _aarch64_ctx records inside mcontext_t::__reserved[], identified by
    // magic 0x46508001 (FPSIMD_MAGIC). Walk the chain until we find it.
    if (regid >= 64 && regid <= 95) {
        struct ctx_hdr {
            uint32_t magic;
            uint32_t size;
        };
        constexpr uint32_t k_fpsimd_magic = 0x46508001U;
        // Layout matches kernel's `struct fpsimd_context`.
        struct fpsimd_blob {
            ctx_hdr  head;
            uint32_t fpsr;
            uint32_t fpcr;
            uint32_t vregs[32][4]; // 32 V-registers, 128 bits each
        };

        uint8_t const *base = reinterpret_cast<uint8_t const *>(
            uc->uc_mcontext.__reserved);
        ctx_hdr const *p = reinterpret_cast<ctx_hdr const *>(base);
        while (p->magic != 0 && p->size != 0) {
            if (p->magic == k_fpsimd_magic) {
                auto const *fp = reinterpret_cast<fpsimd_blob const *>(p);
                std::memcpy(reg, fp->vregs[regid - 64], 16);
                return true;
            }
            p = reinterpret_cast<ctx_hdr const *>(
                reinterpret_cast<uint8_t const *>(p) + p->size);
        }
        // FPSIMD context block not present in the chain -- fall through to
        // the unsupported-register return at the bottom of the function.
    }
#elif defined(__APPLE__) && defined(__x86_64__)
    // Darwin AMD64: XMM0..XMM15 = DWARF 17..32. The 16 fields __fpu_xmm0..15
    // are 16 contiguous _STRUCT_XMM_REG (16-byte) values, so we can index
    // them by pointer arithmetic from the address of __fpu_xmm0.
    if (regid >= 17 && regid <= 32) {
        uint8_t const *xmm0 = reinterpret_cast<uint8_t const *>(
            &uc->uc_mcontext->__fs.__fpu_xmm0);
        std::memcpy(reg, xmm0 + 16 * (regid - 17), 16);
        return true;
    }
#elif defined(__APPLE__) && defined(__aarch64__)
    // Darwin AArch64: V0..V31 = DWARF 64..95.
    if (regid >= 64 && regid <= 95) {
        std::memcpy(reg, &uc->uc_mcontext->__ns.__v[regid - 64], 16);
        return true;
    }
#endif

    // Either unsupported architecture or unsupported regid. Leave the
    // destination zero rather than asserting -- the caller already prints a
    // "<unsupported>" diagnostic in that case.
    (void)uc;
    (void)regid;

    return false;
}

// Get the index of the last general purpose DWARF register (= the number of
// "DW_OP_reg<n>" forms we recognise; see interpret_dwarf_expression()).
uint8_t last_gp_register()
{
#if defined(__i386__)
    return 8;
#elif defined(__x86_64__)
    return 16;
#elif defined(__aarch64__)
    return 32;
#else
#  error "Unsupported architecture"
    return 0;
#endif
}

// Returns true for FP / SIMD register ids on the current architecture.
bool is_dwarf_fp_register(int regid)
{
#if defined(__i386__)
    // System V i386 DWARF: ST0..ST7 = 11..18, XMM0..XMM7 = 21..28,
    //                      MM0..MM7 = 29..36.
    return (regid >= 11 && regid <= 18)
        || (regid >= 21 && regid <= 28)
        || (regid >= 29 && regid <= 36);
#elif defined(__x86_64__)
    // System V AMD64 DWARF: XMM0..XMM15 = 17..32, ST0..ST7 = 33..40,
    //                       MM0..MM7 = 41..48, XMM16..XMM31 = 67..82.
    return (regid >= 17 && regid <= 32)
        || (regid >= 33 && regid <= 40)
        || (regid >= 41 && regid <= 48)
        || (regid >= 67 && regid <= 82);
#elif defined(__aarch64__)
    // AArch64 DWARF: V0..V31 = 64..95.
    return regid >= 64 && regid <= 95;
#else
    (void)regid;
    return false;
#endif
}

// ---------------------------------------------------------------------------
// Frame chain walking. Standard ABI frame layout for all three architectures:
//   [fp]       -> previous fp
//   [fp + N]   -> return address  (N = 4 on i386, 8 on x86_64 / aarch64)
// ---------------------------------------------------------------------------

uint64_t get_previous_frame(uint64_t frame)
{
#if defined(__i386__)
    return uint64_t(*reinterpret_cast<uint32_t *>(frame));
#elif defined(__x86_64__) || defined(__aarch64__)
    return *reinterpret_cast<uint64_t *>(frame);
#else
#  error "Unsupported architecture"
    return 0;
#endif
}

uint64_t get_return_address(uint64_t frame)
{
#if defined(__i386__)
    return uint64_t(*reinterpret_cast<uint32_t *>(frame + 4));
#elif defined(__x86_64__) || defined(__aarch64__)
    return *reinterpret_cast<uint64_t *>(frame + 8);
#else
#  error "Unsupported architecture"
    return 0;
#endif
}

// ---------------------------------------------------------------------------
// Signal handler.
// ---------------------------------------------------------------------------

static char const *signal_name(int signo)
{
    switch (signo) {
    case SIGFPE:  return "SIGFPE";
    case SIGSEGV: return "SIGSEGV";
    case SIGBUS:  return "SIGBUS";
    case SIGILL:  return "SIGILL";
    default:      return "<unknown signal>";
    }
}

static char const *sigfpe_code_name(int code)
{
    switch (code) {
#ifdef FPE_INTDIV
    case FPE_INTDIV: return "integer divide by zero";
#endif
#ifdef FPE_INTOVF
    case FPE_INTOVF: return "integer overflow";
#endif
#ifdef FPE_FLTDIV
    case FPE_FLTDIV: return "floating-point divide by zero";
#endif
#ifdef FPE_FLTOVF
    case FPE_FLTOVF: return "floating-point overflow";
#endif
#ifdef FPE_FLTUND
    case FPE_FLTUND: return "floating-point underflow";
#endif
#ifdef FPE_FLTRES
    case FPE_FLTRES: return "floating-point inexact result";
#endif
#ifdef FPE_FLTINV
    case FPE_FLTINV: return "floating-point invalid operation";
#endif
#ifdef FPE_FLTSUB
    case FPE_FLTSUB: return "subscript out of range";
#endif
    default: return "<unknown FPE code>";
    }
}

// State remembered between enable_exception_handler / disable_exception_handler
// so we can restore the previous signal dispositions. FP-exception arming is
// no longer done here -- that is the job of Jit_fp_scope around each
// JIT-execution entry point.
struct Saved_state {
    struct sigaction old_fpe;
    struct sigaction old_segv;
    struct sigaction old_bus;
    struct sigaction old_ill;
};

// Arm FP-exception traps for the lifetime of the scope. The previous mask is
// captured into m_saved and restored verbatim on destruction so host code
// outside JIT execution keeps its original (typically masked) FP semantics.
//
// On non-x86 Linux and on macOS, feenableexcept() is unavailable (macOS) or
// FP traps are not the right mechanism, so the scope becomes a no-op.
Jit_fp_scope::Jit_fp_scope()
: m_saved(0)
, m_active(false)
{
#if defined(__linux__) && (defined(__x86_64__) || defined(__i386__))
    int prev = fegetexcept();
    if (prev >= 0) {
        int wanted = FE_INVALID | FE_DIVBYZERO | FE_OVERFLOW;
        if (feenableexcept(wanted) != -1) {
            m_saved  = static_cast<unsigned>(prev);
            m_active = true;
        }
    }
#endif
}

Jit_fp_scope::~Jit_fp_scope()
{
#if defined(__linux__) && (defined(__x86_64__) || defined(__i386__))
    if (m_active) {
        int cur = fegetexcept();
        if (cur >= 0) {
            int to_disable = cur & ~static_cast<int>(m_saved);
            int to_enable  = static_cast<int>(m_saved) & ~cur;
            if (to_disable) {
                fedisableexcept(to_disable);
            }
            if (to_enable) {
                feenableexcept(to_enable);
            }
        }
    }
#else
    (void) m_saved;
    (void) m_active;
#endif
}

// Restore the default disposition for `signo` and re-raise it so the OS
// produces a core dump, the debugger can attach, and the process exits with
// the proper signal status. Mirrors EXCEPTION_EXECUTE_HANDLER on Windows.
static void reraise_with_default_disposition(int signo)
{
    struct sigaction dfl;
    std::memset(&dfl, 0, sizeof(dfl));
    dfl.sa_handler = SIG_DFL;
    sigemptyset(&dfl.sa_mask);
    sigaction(signo, &dfl, nullptr);
    raise(signo);
}

static void mdl_signal_handler(int signo, siginfo_t *info, void *uctx)
{
    // The Windows handler uses ExceptionRecord->ExceptionAddress, which is
    // the faulting PC. On POSIX si_addr is the faulting PC for SIGFPE/SIGILL
    // but the faulting *memory address* for SIGSEGV/SIGBUS, so we read PC
    // from the ucontext to get a uniform "exception address" for the DWARF
    // stack-trace lookup.
    uint64_t exception_addr = get_instruction_pointer(uctx);
    uint64_t cur_frame      = get_frame_pointer(uctx);

    // Serialize crash reporting across threads: if several JIT threads fault
    // simultaneously, their printf / stack-trace output would otherwise
    // interleave into illegible garbage. The lock_guard's destructor runs
    // before we re-raise, so other faulting threads waiting on the mutex
    // get to print their own diagnostic before the process is torn down.
    //
    // Function-local static initialization is thread-safe under C++11+.
    //
    // Caveat: std::mutex (pthread_mutex_t) is not on POSIX's list of
    // async-signal-safe primitives. In practice it is safe enough for the
    // synchronous-fault case we have here -- glibc's pthread_mutex_lock
    // works the same way in a signal handler as in regular code -- but
    // strictly speaking this is the same theoretical UB as on Win32.
    {
        static std::mutex s_crash_print_mutex;
        std::lock_guard<std::mutex> print_lock(s_crash_print_mutex);

        printf("\n\nSignal handler:\n"
               "Signal:            %d (%s)\n"
               "Signal code:       %d%s%s\n"
               "Exception address: 0x%.16" PRIX64 "\n",
               signo, signal_name(signo),
               info->si_code,
               signo == SIGFPE ? " - " : "",
               signo == SIGFPE ? sigfpe_code_name(info->si_code) : "",
               exception_addr);

        if (signo == SIGSEGV || signo == SIGBUS) {
            printf("Faulting memory address: %p\n", info->si_addr);
        }

        if (inside_jitted_code(exception_addr)) {
            // exception happened in the jitted code, print stack trace
            print_stack_trace(exception_addr, cur_frame, uctx);
        }
    }

    reraise_with_default_disposition(signo);
}

// Enable the exception handler.
void *enable_exception_handler()
{
    Saved_state *st = new Saved_state();
    std::memset(st, 0, sizeof(*st));

    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = mdl_signal_handler;
    sa.sa_flags     = SA_SIGINFO | SA_RESTART;
    sigemptyset(&sa.sa_mask);

    sigaction(SIGFPE,  &sa, &st->old_fpe);
    sigaction(SIGSEGV, &sa, &st->old_segv);
    sigaction(SIGBUS,  &sa, &st->old_bus);
    sigaction(SIGILL,  &sa, &st->old_ill);

    return st;
}

// Disable the exception handler.
void disable_exception_handler(void *handle)
{
    if (handle == nullptr) {
        return;
    }
    Saved_state *st = static_cast<Saved_state *>(handle);

    sigaction(SIGFPE,  &st->old_fpe,  nullptr);
    sigaction(SIGSEGV, &st->old_segv, nullptr);
    sigaction(SIGBUS,  &st->old_bus,  nullptr);
    sigaction(SIGILL,  &st->old_ill,  nullptr);

    delete st;
}

} // mdl
} // mi

#endif // !_WIN32
