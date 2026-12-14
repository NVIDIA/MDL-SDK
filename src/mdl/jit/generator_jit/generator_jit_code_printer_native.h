/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
#ifndef MDL_GENERATOR_JIT_CODE_PRINTER_NATIVE_H
#define MDL_GENERATOR_JIT_CODE_PRINTER_NATIVE_H 1

#include <memory>

#include <mi/base/handle.h>

#include <mi/mdl/mdl_printers.h>

#include <mdl/compiler/compilercore/compilercore_cc_conf.h>
#include <mdl/compiler/compilercore/compilercore_allocator.h>
#include <mdl/compiler/compilercore/compilercore_printers.h>

namespace llvm {
class MCAsmInfo;
class MCContext;
class MCDisassembler;
class MCInstPrinter;
class MCInstrInfo;
class MCRegisterInfo;
class MCSubtargetInfo;
}  // llvm

namespace mi {
namespace mdl {

class IMDL;
class Jitted_code;

///
/// An IPrinter_interface that disassembles the JIT-compiled machine code
/// of an IGenerated_code_lambda_function (the native CPU backend's
/// IGenerated_code_executable). Reads instruction bytes directly from
/// the SectionMemoryManager-owned memory at their runtime addresses (no
/// copy) and queries the Dwarf_helper that already indexes every loaded
/// JIT object for symbol entries and DWARF line info. When the object
/// was compiled with MDL_NOTE_OPT_FULL_DEBUG, source-file:line comments
/// are emitted in front of each instruction whose line differs from the
/// previous one.
///
class JIT_code_printer_native : public Allocator_interface_implement<IPrinter_interface>
{
    typedef Allocator_interface_implement<IPrinter_interface> Base;
    friend class Allocator_builder;
public:
    /// Print a disassembly of `code` (which must be a native
    /// IGenerated_code_lambda_function) to `printer`. Silently returns
    /// without output if `code` is of a different kind, has no JIT
    /// entry points, or the host MC stack could not be built.
    void print(Printer *printer, mi::base::IInterface const *code) const MDL_FINAL;

private:
    /// Constructor. Builds the host MC stack (target lookup,
    /// MCInstrInfo / MCRegisterInfo / MCAsmInfo / MCSubtargetInfo,
    /// MCContext, MCDisassembler, MCInstPrinter) once. If any of those
    /// fails, the instance is left in a disabled state and print()
    /// produces no output.
    ///
    /// \param alloc        the allocator
    /// \param jitted_code  the JIT singleton whose Dwarf_helper is queried
    /// \param mdl          the MDL compiler instance; used to recover
    ///                     source text for compiler-owned modules
    ///                     (::math, ::base, ...).
    ///                     May be NULL, in which case builtin-source
    ///                     interleaving is silently skipped.
    /// \param emit_bytes   if true, each disassembled instruction is
    ///                     prefixed with up to 10 raw opcode bytes (and
    ///                     padding to keep the mnemonic column aligned);
    ///                     if false (default), only the address and the
    ///                     instruction are emitted.
    JIT_code_printer_native(
        IAllocator  *alloc,
        Jitted_code *jitted_code,
        IMDL        *mdl,
        bool         emit_bytes);

    /// Destructor. Out-of-line so unique_ptr<incomplete LLVM MC types>
    /// can use a forward declaration in this header.
    ~JIT_code_printer_native();

    // Not copyable.
    JIT_code_printer_native(JIT_code_printer_native const &) = delete;
    JIT_code_printer_native &operator=(JIT_code_printer_native const &) = delete;

    /// MC stack built once on construction; reused for all print() calls
    /// on this instance. All entries are null when the host target could
    /// not be initialized.
    std::unique_ptr<llvm::MCInstrInfo>     m_mii;
    std::unique_ptr<llvm::MCRegisterInfo>  m_mri;
    std::unique_ptr<llvm::MCAsmInfo>       m_mai;
    std::unique_ptr<llvm::MCSubtargetInfo> m_sti;
    std::unique_ptr<llvm::MCContext>       m_mc_ctx;
    std::unique_ptr<llvm::MCDisassembler>  m_disasm;
    std::unique_ptr<llvm::MCInstPrinter>   m_printer;

    /// Source of the Dwarf_helper used to resolve runtime addresses.
    /// Not owning: lifetime is tied to the Jitted_code singleton, which
    /// outlives every Generated_code_lambda_function that holds a handle
    /// to it (and therefore outlives any printer the lambda spawns).
    Jitted_code *m_jitted_code;

    /// The MDL compiler instance. If non-null, used to create debug info from the builtin modules.
    mi::base::Handle<IMDL> m_mdl;

    /// If true, print() prefixes each instruction with its raw opcode bytes.
    bool m_emit_bytes;
};

}  // mdl
}  // mi

#endif  // MDL_GENERATOR_JIT_CODE_PRINTER_NATIVE_H
