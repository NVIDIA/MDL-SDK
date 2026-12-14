/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#ifdef _WIN32
// this implementation is windows specific

#include <cstdio>
#include <cstdint>
#include <cstring>
#include <mutex>

#include <float.h>

#include "mdl/compiler/compilercore/compilercore_assert.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <fpieee.h>

#include "generator_jit_fp_scope.h"

namespace mi {
namespace mdl {

/// Print the stack trace.
///
/// \param exception_addr  the exception address
/// \param frame_addr      the frame address for the exception address
/// \param cpu_context     the CPU context
///
/// This function is used to print the stack trace.
void print_stack_trace(
    uint64_t   exception_addr,
    uint64_t   frame_addr,
    void const *cpu_context);

/// Check if the given address is part of the jitted code.
///
/// \param address  the address to check
///
/// \return true if the address is part of the jitted code, false otherwise
bool inside_jitted_code(uint64_t address);

// Get the instruction pointer from the CPU context.
uint64_t get_instruction_pointer(void const *context)
{
    CONTEXT const *cpu_context = (CONTEXT const *)context;
#if defined(_X86_)
    return cpu_context->Eip;
#elif defined(_AMD64_)
    return cpu_context->Rip;
#elif defined(_ARM64_)
    return cpu_context->Pc;
#else
#error "Unsupported architecture"
    return 0;
#endif
}

// Get the frame pointer from the CPU context.
uint64_t get_frame_pointer(void const *context)
{
    CONTEXT const *cpu_context = (CONTEXT const *)context;
#if defined(_X86_)
    return cpu_context->Ebp;
#elif defined(_AMD64_)
    return cpu_context->Rbp;
#elif defined(_ARM64_)
    return cpu_context->X29;
#else
#error "Unsupported architecture"
    return 0;
#endif
}

// Get the value of a 64-bit dwarf register.
uint64_t get_dwarf_reg_64(int regid, void const *context)
{
    CONTEXT const *cpu_context = (CONTEXT const *)context;
#if defined(_X86_)
    switch (regid) {
    case 0: return cpu_context->Eax;
    case 1: return cpu_context->Edx;
    case 2: return cpu_context->Ecx;
    case 3: return cpu_context->Ebx;
    case 4: return cpu_context->Esi;
    case 5: return cpu_context->Edi;
    case 6: return cpu_context->Ebp;
    case 7: return cpu_context->Esp;
    case 8: return cpu_context->Eip;
    }
#elif defined(_AMD64_)
    switch (regid) {
    case 0: return cpu_context->Rax;
    case 1: return cpu_context->Rdx;
    case 2: return cpu_context->Rcx;
    case 3: return cpu_context->Rbx;
    case 4: return cpu_context->Rsi;
    case 5: return cpu_context->Rdi;
    case 6: return cpu_context->Rbp;
    case 7: return cpu_context->Rsp;
    case 8: return cpu_context->R8;
    case 9: return cpu_context->R9;
    case 10: return cpu_context->R10;
    case 11: return cpu_context->R11;
    case 12: return cpu_context->R12;
    case 13: return cpu_context->R13;
    case 14: return cpu_context->R14;
    case 15: return cpu_context->R15;
    case 16: return cpu_context->Rip;
    }
#elif defined(_ARM64_)
    switch (regid) {
    case 0: return cpu_context->X0;
    case 1: return cpu_context->X1;
    case 2: return cpu_context->X2;
    case 3: return cpu_context->X3;
    case 4: return cpu_context->X4;
    case 5: return cpu_context->X5;
    case 6: return cpu_context->X6;
    case 7: return cpu_context->X7;
    case 8: return cpu_context->X8;
    case 9: return cpu_context->X9;
    case 10: return cpu_context->X10;
    case 11: return cpu_context->X11;
    case 12: return cpu_context->X12;
    case 13: return cpu_context->X13;
    case 14: return cpu_context->X14;
    case 15: return cpu_context->X15;
    case 16: return cpu_context->X16;
    case 17: return cpu_context->X17;
    case 18: return cpu_context->X18;
    case 19: return cpu_context->X19;
    case 20: return cpu_context->X20;
    case 21: return cpu_context->X21;
    case 22: return cpu_context->X22;
    case 23: return cpu_context->X23;
    case 24: return cpu_context->X24;
    case 25: return cpu_context->X25;
    case 26: return cpu_context->X26;
    case 27: return cpu_context->X27;
    case 28: return cpu_context->X28;
    case 29: return cpu_context->X29;
    case 30: return cpu_context->X30;
    case 31: return cpu_context->Sp;
    case 32: return cpu_context->Pc;
    }
#else // defined(_ARM64_)
#error "Unsupported architecture"
#endif // defined(_ARM64_)
    MDL_ASSERT(!"Unexpected dwarf register");
    return 0;
}

// Get the value of a 128-bit dwarf register.
bool get_dwarf_reg_128(uint32_t reg[4], int regid, void const *context)
{
    CONTEXT const *cpu_context = (CONTEXT const *)context;
    reg[0] = reg[1] = reg[2] = reg[3] = 0;

#if defined(_AMD64_)
    // System V AMD64 DWARF: XMM0..XMM15 = 17..32.
    if (regid >= 17 && regid <= 32) {
        M128A const &regval = cpu_context->FltSave.XmmRegisters[regid - 17];
        std::memcpy(reg, &regval, 16);
        return true;
    }
    // ST0..ST7 = 33..40 are 80 bits each; zero-extend into our 128-bit
    // destination. MM0..MM7 (41..48) alias the low 64 bits of ST.
    if (regid >= 33 && regid <= 40) {
        M128A const &regval = cpu_context->FltSave.FloatRegisters[regid - 33];
        std::memcpy(reg, &regval, 10); // x87 is 80 bits / 10 bytes
        return true;
    }
    if (regid >= 41 && regid <= 48) {
        M128A const &regval = cpu_context->FltSave.FloatRegisters[regid - 41];
        std::memcpy(reg, &regval, 8);  // MMX is 64 bits / 8 bytes
        return true;
    }
#elif defined(_ARM64_)
    // AArch64 DWARF: V0..V31 = 64..95.
    if (regid >= 64 && regid <= 95) {
        ARM64_NT_NEON128 const &regval = cpu_context->V[regid - 64];
        std::memcpy(reg, &regval, 16);
        return true;
    }
#elif defined(_X86_)
    // System V i386 DWARF: XMM0..XMM7 = 21..28. On x86, CONTEXT exposes the
    // raw FXSAVE area as ExtendedRegisters[512]; XMM<n> lives at offset
    // 160 + 16*n. The kernel populates this only when ContextFlags has
    // CONTEXT_EXTENDED_REGISTERS, which is the default for vectored handler
    // delivery on Win32 -- but verify if you trust the result.
    if (regid >= 21 && regid <= 28) {
        uint8_t const *xmm = cpu_context->ExtendedRegisters + 160
                                                            + 16 * (regid - 21);
        std::memcpy(reg, xmm, 16);
        return true;
    }
    // ST0..ST7 = 11..18 live at offset 32 + 16*n in FXSAVE (10 bytes each,
    // padded to 16).
    if (regid >= 11 && regid <= 18) {
        uint8_t const *st = cpu_context->ExtendedRegisters + 32 + 16 * (regid - 11);
        std::memcpy(reg, st, 10);
        return true;
    }
#else
#error "Unsupported architecture"
#endif

    MDL_ASSERT(!"Unexpected dwarf FP register");
    return false;
}

// Get the index of the last general purposeCPU register.
uint8_t last_gp_register()
{
#if defined(_X86_)
    return 8;
#elif defined(_AMD64_)
    return 16;
#elif defined(_ARM64_)
    return 32;
#else
#error "Unsupported architecture"
    return 0;
#endif
}

// Returns true for FP / SIMD register ids on the current architecture.
bool is_dwarf_fp_register(int regid)
{
#if defined(_X86_)
    // System V i386 DWARF: ST0..ST7 = 11..18, XMM0..XMM7 = 21..28,
    //                      MM0..MM7 = 29..36.
    return (regid >= 11 && regid <= 18)
        || (regid >= 21 && regid <= 28)
        || (regid >= 29 && regid <= 36);
#elif defined(_AMD64_)
    // System V AMD64 DWARF: XMM0..XMM15 = 17..32, ST0..ST7 = 33..40,
    //                       MM0..MM7 = 41..48, XMM16..XMM31 = 67..82.
    return (regid >= 17 && regid <= 32)
        || (regid >= 33 && regid <= 40)
        || (regid >= 41 && regid <= 48)
        || (regid >= 67 && regid <= 82);
#elif defined(_ARM64_)
    // AArch64 DWARF: V0..V31 = 64..95.
    return regid >= 64 && regid <= 95;
#else
    (void)regid;
    return false;
#endif
}

static void fp_print_operation(_FP_OPERATION_CODE op)
{
    char const *opname = "<unknown>";
    switch (op) {
    case _FpCodeUnspecified:  opname = "Unspecified"; break;
    case _FpCodeAdd:          opname = "Add"; break;
    case _FpCodeSubtract:     opname = "Subtract"; break;
    case _FpCodeMultiply:     opname = "Multiply"; break;
    case _FpCodeDivide:       opname = "Divide"; break;
    case _FpCodeSquareRoot:   opname = "SquareRoot"; break;
    case _FpCodeRemainder:    opname = "Remainder"; break;
    case _FpCodeCompare:      opname = "Compare"; break;
    case _FpCodeConvert:      opname = "Convert"; break;
    case _FpCodeRound:        opname = "Round"; break;
    case _FpCodeTruncate:     opname = "Truncate"; break;
    case _FpCodeFloor:        opname = "Floor"; break;
    case _FpCodeCeil:         opname = "Ceil"; break;
    case _FpCodeAcos:         opname = "Acos"; break;
    case _FpCodeAsin:         opname = "Asin"; break;
    case _FpCodeAtan:         opname = "Atan"; break;
    case _FpCodeAtan2:        opname = "Atan2"; break;
    case _FpCodeCabs:         opname = "Cabs"; break;
    case _FpCodeCos:          opname = "Cos"; break;
    case _FpCodeCosh:         opname = "Cosh"; break;
    case _FpCodeExp:          opname = "Exp"; break;
    case _FpCodeFabs:         opname = "Fabs"; break;
    case _FpCodeFmod:         opname = "Fmod"; break;
    case _FpCodeFrexp:        opname = "Frexp"; break;
    case _FpCodeHypot:        opname = "Hypot"; break;
    case _FpCodeLdexp:        opname = "Ldexp"; break;
    case _FpCodeLog:          opname = "Log"; break;
    case _FpCodeLog10:        opname = "Log10"; break;
    case _FpCodeModf:         opname = "Modf"; break;
    case _FpCodePow:          opname = "Pow"; break;
    case _FpCodeSin:          opname = "Sin"; break;
    case _FpCodeSinh:         opname = "Sinh"; break;
    case _FpCodeTan:          opname = "Tan"; break;
    case _FpCodeTanh:         opname = "Tanh"; break;
    case _FpCodeY0:           opname = "Y0"; break;
    case _FpCodeY1:           opname = "Y1"; break;
    case _FpCodeYn:           opname = "Yn"; break;
    case _FpCodeLogb:         opname = "Logb"; break;
    case _FpCodeNextafter:    opname = "Nextafter"; break;
    case _FpCodeNegate:       opname = "Negate"; break;
    case _FpCodeFmin:         opname = "Fmin"; break;
    case _FpCodeFmax:         opname = "Fmax"; break;
    case _FpCodeConvertTrunc: opname = "ConvertTrunc"; break;
    case _XMMIAddps:          opname = "Addps"; break;
    case _XMMIAddss:          opname = "Adadss"; break;
    case _XMMISubps:          opname = "Subaps"; break;
    case _XMMISubss:          opname = "Subsas"; break;
    case _XMMIMulps:          opname = "Mulpsa"; break;
    case _XMMIMulss:          opname = "Mullss"; break;
    case _XMMIDivps:          opname = "Divps"; break;
    case _XMMIDivss:          opname = "Divss"; break;
    case _XMMISqrtps:         opname = "Sqrtps"; break;
    case _XMMISqrtss:         opname = "Sqrtss"; break;
    case _XMMIMaxps:          opname = "Maxps"; break;
    case _XMMIMaxss:          opname = "Maxss"; break;
    case _XMMIMinps:          opname = "Minps"; break;
    case _XMMIMinss:          opname = "Minss"; break;
    case _XMMICmpps:          opname = "Cmpps"; break;
    case _XMMICmpss:          opname = "Cmpss"; break;
    case _XMMIComiss:         opname = "Comiss"; break;
    case _XMMIUComiss:        opname = "UComiss"; break;
    case _XMMICvtpi2ps:       opname = "Cvtpi2ps"; break;
    case _XMMICvtsi2ss:       opname = "Cvtsi2ss"; break;
    case _XMMICvtps2pi:       opname = "Cvtps2pi"; break;
    case _XMMICvtss2si:       opname = "Cvtss2si"; break;
    case _XMMICvttps2pi:      opname = "Cvttps2pi"; break;
    case _XMMICvttss2si:      opname = "Cvttss2si"; break;
    case _XMMIAddsubps:       opname = "Addsubps"; break;
    case _XMMIHaddps:         opname = "Haddps"; break;
    case _XMMIHsubps:         opname = "Hsubps"; break;
    case _XMMIRoundps:        opname = "Roundps"; break;
    case _XMMIRoundss:        opname = "Roundss"; break;
    case _XMMIDpps:           opname = "Dpps"; break;
    case _XMMI2Addpd:         opname = "Addpd"; break;
    case _XMMI2Addsd:         opname = "Addsd"; break;
    case _XMMI2Subpd:         opname = "Subpd"; break;
    case _XMMI2Subsd:         opname = "Subsd"; break;
    case _XMMI2Mulpd:         opname = "Mulpd"; break;
    case _XMMI2Mulsd:         opname = "Mulsd"; break;
    case _XMMI2Divpd:         opname = "Divpd"; break;
    case _XMMI2Divsd:         opname = "Divsd"; break;
    case _XMMI2Sqrtpd:        opname = "Sqrtpd"; break;
    case _XMMI2Sqrtsd:        opname = "Sqrtsd"; break;
    case _XMMI2Maxpd:         opname = "Maxpd"; break;
    case _XMMI2Maxsd:         opname = "Maxsd"; break;
    case _XMMI2Minpd:         opname = "Minpd"; break;
    case _XMMI2Minsd:         opname = "Minsd"; break;
    case _XMMI2Cmppd:         opname = "Cmppd"; break;
    case _XMMI2Cmpsd:         opname = "Cmpsd"; break;
    case _XMMI2Comisd:        opname = "Comisd"; break;
    case _XMMI2UComisd:       opname = "UComisd"; break;
    case _XMMI2Cvtpd2pi:      opname = "Cvtpd2pi"; break;
    case _XMMI2Cvtsd2si:      opname = "Cvtsd2si"; break;
    case _XMMI2Cvttpd2pi:     opname = "Cvttpd2pi"; break;
    case _XMMI2Cvttsd2si:     opname = "Cvttsd2si"; break;
    case _XMMI2Cvtps2pd:      opname = "Cvtps2pd"; break;
    case _XMMI2Cvtss2sd:      opname = "Cvtss2sd"; break;
    case _XMMI2Cvtpd2ps:      opname = "Cvtpd2ps"; break;
    case _XMMI2Cvtsd2ss:      opname = "Cvtsd2ss"; break;
    case _XMMI2Cvtdq2ps:      opname = "Cvtdq2ps"; break;
    case _XMMI2Cvttps2dq:     opname = "Cvttps2dq"; break;
    case _XMMI2Cvtps2dq:      opname = "Cvtps2dq"; break;
    case _XMMI2Cvttpd2dq:     opname = "Cvttpd2dq"; break;
    case _XMMI2Cvtpd2dq:      opname = "Cvtpd2dq"; break;
    case _XMMI2Addsubpd:      opname = "Addsubpd"; break;
    case _XMMI2Haddpd:        opname = "Haddpd"; break;
    case _XMMI2Hsubpd:        opname = "Hsubpd"; break;
    case _XMMI2Roundpd:       opname = "Roundpd"; break;
    case _XMMI2Roundsd:       opname = "Roundsd"; break;
    case _XMMI2Dppd:          opname = "Dppd"; break;
    default: break;
    }
    fputs(opname, stdout);
}

static void fp_print_value(_FPIEEE_VALUE const &val)
{
    switch (val.Format) {
    case _FpFormatFp32:
        printf("%f", val.Value.Fp32Value);
        break;
    case _FpFormatFp64:
        printf("%f", val.Value.Fp64Value);
        break;
    case _FpFormatFp80:
        printf("0x%.4X%.4X%.4X%.4X%.4X",
            val.Value.Fp80Value.W[4],
            val.Value.Fp80Value.W[3],
            val.Value.Fp80Value.W[2],
            val.Value.Fp80Value.W[1],
            val.Value.Fp80Value.W[0]);
        break;
    case _FpFormatFp128:
        printf("0x%.8lX%.8lX%.8lX%.8lX",
            val.Value.Fp128Value.W[3],
            val.Value.Fp128Value.W[2],
            val.Value.Fp128Value.W[1],
            val.Value.Fp128Value.W[0]);
        break;
    case _FpFormatI16:
        printf("%d", val.Value.I16Value);
        break;
    case _FpFormatI32:
        printf("%d", val.Value.I32Value);
        break;
    case _FpFormatI64:
        printf("%lld", *reinterpret_cast<int64_t const *>(&val.Value.I64Value));
        break;
    case _FpFormatU16:
        printf("%u", val.Value.U16Value);
        break;
    case _FpFormatU32:
        printf("%u", val.Value.U32Value);
        break;
    case _FpFormatU64:
        printf("%llu", *reinterpret_cast<uint64_t const *>(&val.Value.U64Value));
        break;
    case _FpFormatBcd80:
        printf("0x%.4X%.4X%.4X%.4X%.4X",
            val.Value.Bcd80Value.W[4],
            val.Value.Bcd80Value.W[3],
            val.Value.Bcd80Value.W[2],
            val.Value.Bcd80Value.W[1],
            val.Value.Bcd80Value.W[0]);
        break;
    case _FpFormatCompare:
        printf("%s", val.Value.CompareValue == _FpCompareEqual ? "==" :
            val.Value.CompareValue == _FpCompareGreater ? ">" :
            val.Value.CompareValue == _FpCompareLess ? "<" : "unordered");
        break;
    default:
        printf("<unknown>");
        break;
    }
}

static int fp_exception_printer(_FPIEEE_RECORD *record)
{
    printf("\nFloating-point operation: ");
    fp_print_operation(_FP_OPERATION_CODE(record->Operation));
    putchar('\n');
    if (record->Operand1.OperandValid) {
        printf("Operand 1: ");
        fp_print_value(record->Operand1);
        putchar('\n');
    }
    if (record->Operand2.OperandValid) {
        printf("Operand 2: ");
        fp_print_value(record->Operand2);
        putchar('\n');
    }
    if (record->Result.OperandValid) {
        printf("Result: ");
        fp_print_value(record->Result);
        putchar('\n');
    }

    return EXCEPTION_EXECUTE_HANDLER;
}

// Get the previous frame address
uint64_t get_previous_frame(uint64_t frame)
{
    // assume the same for all supported architectures
#if defined(_X86_) || defined(_AMD64_) || defined(_ARM64_)
    return *reinterpret_cast<uint64_t *>(frame);
#else
#error "Unsupported architecture"
    return 0;
#endif
}

// Get the return address from the frame address
uint64_t get_return_address(uint64_t frame)
{
#if defined(_X86_)
    return *reinterpret_cast<uint64_t *>(frame + 4);
#elif defined(_AMD64_)
    return *reinterpret_cast<uint64_t *>(frame + 8);
#elif defined(_ARM64_)
    return *reinterpret_cast<uint64_t *>(frame + 8);
#else
#error "Unsupported architecture"
    return 0;
#endif
}

static LONG mdl_vectored_exception_handler(struct _EXCEPTION_POINTERS *exception_info)
{
    uint64_t exception_addr = reinterpret_cast<uint64_t>(
        exception_info->ExceptionRecord->ExceptionAddress);

    // skip exception if not a invalid floating-point operation
    char const *exception_code_name = "<unknown>";
    switch (exception_info->ExceptionRecord->ExceptionCode) {
    case STATUS_FLOAT_DENORMAL_OPERAND:
        exception_code_name = "denormal operand";
        break;
    case STATUS_FLOAT_DIVIDE_BY_ZERO:
        exception_code_name = "divide by zero";
        break;
    case STATUS_FLOAT_INEXACT_RESULT:
        exception_code_name = "inexact result";
        break;
    case STATUS_FLOAT_INVALID_OPERATION:
        exception_code_name = "invalid operation";
        break;
    case STATUS_FLOAT_OVERFLOW:
        exception_code_name = "overflow";
        break;
    case STATUS_FLOAT_UNDERFLOW:
        exception_code_name = "underflow";
        break;
    case STATUS_FLOAT_MULTIPLE_FAULTS:
        exception_code_name = "multiple faults";
        break;
    case STATUS_FLOAT_MULTIPLE_TRAPS:
        exception_code_name = "multiple traps";
        break;
    default:
        // do crash for all other exceptions
        return EXCEPTION_EXECUTE_HANDLER;
    }

    // Serialize crash reporting across threads: if two JIT threads fault
    // simultaneously, their printf/stack-trace output would otherwise
    // interleave into illegible garbage. The lock guard's destructor runs
    // before we return EXCEPTION_EXECUTE_HANDLER, so any other faulting
    // threads waiting on the mutex get to print their own diagnostic
    // before the process is torn down.
    //
    // Function-local static initialization is thread-safe under C++11+.
    {
        static std::mutex s_crash_print_mutex;
        std::lock_guard<std::mutex> print_lock(s_crash_print_mutex);

        printf("\n\nFloating point exception occurred:\n"
            "Exception code: 0x%.8lX (%s)\n"
            "Exception address: 0x%.16llX\n",
            exception_info->ExceptionRecord->ExceptionCode,
            exception_code_name,
            exception_addr);

        uint64_t cur_addr = exception_addr;
        uint64_t cur_frame = get_frame_pointer(exception_info->ContextRecord);

        if (inside_jitted_code(exception_addr)) {
            // exception happened in the jitted code, print stack trace
            print_stack_trace(cur_addr, cur_frame, exception_info->ContextRecord);
        }

        // print details about the invalid floating-point operation
        _fpieee_flt(
        exception_info->ExceptionRecord->ExceptionCode,
        exception_info,
        fp_exception_printer);
    }
    // abort execution
    return EXCEPTION_EXECUTE_HANDLER;
}

// Bits Jit_fp_scope touches in the FP control word: invalid op,
// divide-by-zero, overflow. Note the inverted Win32 semantics -- setting an
// _EM_* bit *masks* the exception, so to enable the trap we *clear* these
// bits.
static unsigned const FP_EXC_MASK_BITS =
    _EM_INVALID | _EM_ZERODIVIDE | _EM_OVERFLOW;

// Arm FP-exception traps for the lifetime of the scope. The previous mask
// is captured into m_saved and restored verbatim on destruction so host
// code outside JIT execution keeps its original (typically masked) FP
// semantics.
Jit_fp_scope::Jit_fp_scope()
: m_saved(0)
, m_active(false)
{
    // _clearfp() resets any sticky status flags first so a pending flag
    // from earlier code doesn't immediately fire on the next FP op.
    _clearfp();

    unsigned prev = 0;
    if (_controlfp_s(&prev, 0u, FP_EXC_MASK_BITS) == 0) {
        m_saved  = prev;
        m_active = true;
    }
}

Jit_fp_scope::~Jit_fp_scope()
{
    if (m_active) {
        // Put back exactly the bits we touched, leaving everything else
        // alone in case host code has changed the FP env in the meantime.
        unsigned cur = 0;
        _controlfp_s(&cur, m_saved, FP_EXC_MASK_BITS);
    }
}

// Enable the exception handler
void *enable_exception_handler()
{
    return AddVectoredExceptionHandler(1, mdl_vectored_exception_handler);
}

// Disable the exception handler.
void disable_exception_handler(void *exception_handler_handle)
{
    if (exception_handler_handle == nullptr) {
        return;
    }
    RemoveVectoredExceptionHandler(exception_handler_handle);
}

} // mdl
} // mi

#endif // _WIN32