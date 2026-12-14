/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <cinttypes>
#include <string>
#include <vector>

#include <mi/base/handle.h>
#include <mi/mdl/mdl_generated_executable.h>

// winnt.h defines X86 as 1 which conflicts with llvm::WinEH::EncodingType::X86
#ifdef X86
#  undef X86
#endif

#include <llvm/ADT/ArrayRef.h>
#include <llvm/ADT/Triple.h>
#include <llvm/DebugInfo/DIContext.h>
#include <llvm/DebugInfo/DWARF/DWARFContext.h>
#include <llvm/MC/MCAsmInfo.h>
#include <llvm/MC/MCContext.h>
#include <llvm/MC/MCDisassembler/MCDisassembler.h>
#include <llvm/MC/MCInst.h>
#include <llvm/MC/MCInstPrinter.h>
#include <llvm/MC/MCInstrInfo.h>
#include <llvm/MC/MCRegisterInfo.h>
#include <llvm/MC/MCSubtargetInfo.h>
#include <llvm/MC/MCTargetOptions.h>
#include <llvm/Support/Format.h>
#include <llvm/Support/Host.h>
#include <llvm/Support/TargetRegistry.h>
#include <llvm/Support/raw_ostream.h>

#include <mdl/compiler/compilercore/compilercore_allocator.h>
#include <mdl/codegenerators/generator_code/generator_code_source_cache.h>

#include "generator_jit_exceptions.h"
#include "generator_jit_generated_code.h"
#include "generator_jit_llvm.h"
#include "generator_jit_code_printer_native.h"

namespace mi {
namespace mdl {

namespace {

/// One frame of an inlined source location. Frame 0 of a chain is the
/// outermost (the line the user actually wrote); deeper frames are
/// where it ended up after inlining.
struct Frame {
    string   fname;
    uint32_t line;

    /// Constructor.
    ///
    /// \param alloc  the allocator to be used
    explicit Frame(IAllocator *alloc) : fname(alloc), line(0) {}

    /// Constructor.
    ///
    /// \param alloc  the allocator to be used
    /// \param name   the name of the frame
    /// \param l      the line number of the frame
    Frame(IAllocator *alloc, char const *name, uint32_t l)
    : fname(name, alloc), line(l)
    {
    }

    friend bool operator==(Frame const &a, Frame const &b)
    {
        return a.line == b.line && a.fname == b.fname;
    }

    friend bool operator!=(Frame const &a, Frame const &b)
    {
        return !(a == b);
    }
};

}  // namespace

// Constructor. Builds the host MC stack once; on failure, leaves all
// unique_ptrs null and print() becomes a no-op (apart from a one-line
// diagnostic written to `printer`).
JIT_code_printer_native::JIT_code_printer_native(
    IAllocator  *alloc,
    Jitted_code *jitted_code,
    IMDL        *mdl,
    bool         emit_bytes)
: Base(alloc)
, m_jitted_code(jitted_code)
, m_mdl(mi::base::make_handle_dup(mdl))
, m_emit_bytes(emit_bytes)
{
    std::string triple_str = llvm::sys::getDefaultTargetTriple();
    std::string error_str;
    llvm::Target const *target =
        llvm::TargetRegistry::lookupTarget(triple_str, error_str);
    if (target == nullptr) {
        return;
    }

    m_mii.reset(target->createMCInstrInfo());
    m_mri.reset(target->createMCRegInfo(triple_str));
    llvm::MCTargetOptions mc_options;
    m_mai.reset(target->createMCAsmInfo(*m_mri, triple_str, mc_options));
    m_sti.reset(target->createMCSubtargetInfo(triple_str, "", ""));
    if (!m_mii || !m_mri || !m_mai || !m_sti) {
        // Roll back so print() sees a uniformly disabled state.
        m_mii.reset();
        m_mri.reset();
        m_mai.reset();
        m_sti.reset();
        return;
    }

    m_mc_ctx = std::make_unique<llvm::MCContext>(
        m_mai.get(), m_mri.get(), /*MOFI=*/nullptr);
    m_disasm.reset(target->createMCDisassembler(*m_sti, *m_mc_ctx));

    // Prefer Intel syntax on x86 (variant 1) — matches what most native
    // debuggers display.
    unsigned syntax_variant = m_mai->getAssemblerDialect();
    if (llvm::Triple(triple_str).isX86()) {
        syntax_variant = 1;
    }
    m_printer.reset(target->createMCInstPrinter(
        llvm::Triple(triple_str),
        syntax_variant,
        *m_mai,
        *m_mii,
        *m_mri));

    if (!m_disasm || !m_printer) {
        m_disasm.reset();
        m_printer.reset();
        return;
    }

    // Print immediates and address constants in C-style hex (e.g. 0x1ec2b130228)
    // instead of decimal. Matches what most debuggers show and lines up nicely
    // with the hex byte dump we already emit on every line.
    m_printer->setPrintImmHex(true);
    m_printer->setPrintHexStyle(llvm::HexStyle::C);

    // Resolve PC-relative branch immediates against the address we pass to
    // printInst() so we get the absolute jump target ("jmp 0x...230a")
    // instead of the raw offset baked into the encoding ("jmp 0x2"). The
    // JIT has no symbols to cross-reference, so the absolute address is
    // the only handle the reader has to correlate jumps with earlier or
    // later instructions in the same dump.
    m_printer->setPrintBranchImmAsAddress(true);
}

// Out-of-line so unique_ptr<incomplete MC types> in the header works.
JIT_code_printer_native::~JIT_code_printer_native() = default;

// Print the disassembly of `code` to `printer`. See the header for the
// preconditions; failure modes go to `printer` as `; <message>` so that
// the consumer always gets *something* to look at.
void JIT_code_printer_native::print(
    Printer                  *printer,
    mi::base::IInterface const *code) const
{
    // Routing: cast to the public lambda interface to verify the kind,
    // then static_cast to the concrete implementation to reach the JIT
    // entry-point list. Both pointers refer to the same object.
    mi::base::Handle<IGenerated_code_lambda_function const> lambda_iface(
        code->get_interface<IGenerated_code_lambda_function>());
    if (!lambda_iface.is_valid_interface()) {
        printer->print("; JIT_code_printer_native: not a lambda function\n");
        return;
    }

    Generated_code_lambda_function const *lambda =
        impl_cast<Generated_code_lambda_function>(lambda_iface.get());

    // Pull any non-null entry-point address; one is enough because every
    // add_module() call produces exactly one JITDylib and one object.
    void const *route_addr = nullptr;
    for (size_t i = 0, n = lambda->get_jitted_function_count(); i < n; ++i) {
        if (void const *a = lambda->get_jitted_function_address(i)) {
            route_addr = a;
            break;
        }
    }
    if (route_addr == nullptr) {
        printer->print("; JIT_code_printer_native: no JIT entry points\n");
        return;
    }

    if (m_disasm == nullptr || m_printer == nullptr) {
        printer->print("; JIT_code_printer_native: host MC stack unavailable\n");
        return;
    }

    Dwarf_helper *dwarf = m_jitted_code != nullptr
        ? m_jitted_code->get_dwarf_helper() : nullptr;
    if (dwarf == nullptr) {
        printer->print("; JIT_code_printer_native: no Dwarf_helper available\n");
        return;
    }

    uint64_t route = reinterpret_cast<uint64_t>(route_addr);
    std::vector<Dwarf_helper::Function_entry> const *entries =
        dwarf->get_function_entries(route);
    if (entries == nullptr) {
        printer->print("; JIT_code_printer_native: no symbol entries for this lambda\n");
        return;
    }

    llvm::DWARFContext *context = dwarf->get_dwarf_context(route);
    uint32_t flags             = dwarf->get_module_option_flags(route);
    bool     emit_source_lines = (flags & MDL_NOTE_OPT_FULL_DEBUG) != 0
                              && context != nullptr;

    IAllocator *alloc = get_allocator();

    // Per-call source cache. All loaded source bytes live in the
    // cache's internal arena and are dropped wholesale when print()
    // returns. Lookups are O(1) per path after the first miss, so the
    // typical disassembly that touches < 20 distinct files pays at
    // most that many file opens.
    Source_cache source_cache(alloc, m_mdl.get());

    // Reusable per-line emission buffer. Reserves up front so the
    // typical 60-120-char MDL line doesn't grow the storage; we keep
    // it outside the per-instruction loop so its capacity is shared
    // across all chain transitions in this print() call.
    vector<char>::Type emit_buf(alloc);
    emit_buf.reserve(256);

    for (Dwarf_helper::Function_entry const &fe : *entries) {
        {
            char hdr[512];
            std::snprintf(
                hdr,
                sizeof(hdr),
                "\n; Function: %s  (addr=0x%" PRIx64 ", size=%" PRIu64 ")\n",
                fe.Name.c_str(),
                fe.Address,
                fe.Size);
            printer->print(hdr);
        }

        uint8_t const *bytes = reinterpret_cast<uint8_t const *>(fe.Address);
        llvm::ArrayRef<uint8_t> all_bytes(bytes, fe.Size);

        // Tracked across instructions: the full inline chain
        // (outermost -> innermost) we last printed for this function.
        // We only re-emit comments when the chain actually changes,
        // which keeps the listing readable for long runs of instructions
        // that all map to the same source location.
        vector<Frame>::Type prev_chain(alloc);
        vector<Frame>::Type cur_chain(alloc);

        uint64_t pos = 0;
        while (pos < fe.Size) {
            uint64_t pc = fe.Address + pos;

            if (emit_source_lines) {
                // Ask LLVM to join the DWARF compile-unit directory with the
                // file-table basename. MDL stores the directory in the
                // include_directories table and only the basename in the
                // file entry, so the default (RawValue) specifier returns
                // just the basename, which we cannot open as a stream.
                llvm::DILineInfoSpecifier spec(
                    llvm::DILineInfoSpecifier::FileLineInfoKind::AbsoluteFilePath);

                // Walk the full inline chain instead of just the topmost
                // location. LLVM orders frames innermost-first (frame 0 is
                // the leaf the PC physically lives in, the last frame is
                // the original call site), so we iterate in reverse to
                // get the natural outer -> inner order.
                llvm::DIInliningInfo chain =
                    context->getInliningInfoForAddress(
                        llvm::object::SectionedAddress{pc, fe.SectionIndex},
                        spec);

                cur_chain.clear();
                uint32_t const n_frames = chain.getNumberOfFrames();
                cur_chain.reserve(n_frames);
                for (uint32_t i = n_frames; i > 0; --i) {
                    llvm::DILineInfo const &f = chain.getFrame(i - 1);
                    if (f.Line == 0) {
                        continue;
                    }
                    Frame frame(alloc, f.FileName.c_str(), f.Line);
                    // Function_context::Create_debug_file prepends a
                    // single '/' to sentinel fnames ("::abs_name",
                    // "<string>/<id>") so LLVM's AbsoluteFilePath
                    // resolver treats them as POSIX-absolute and
                    // returns them verbatim instead of joining them
                    // with the linked-in libbsdf compile-unit's
                    // comp_dir. Strip the marker so the rest of the
                    // printer sees the clean form ("::math" again).
                    if (frame.fname.size() >= 2 && frame.fname[0] == '/'
                        && (frame.fname[1] == ':' || frame.fname[1] == '<'))
                    {
                        // Iterator form so this stays valid under both
                        // std::basic_string and the in-tree simple_string
                        // (USE_OWN_STRING build), the latter of which
                        // lacks the (pos, n) overload.
                        frame.fname.erase(
                            frame.fname.begin(), frame.fname.begin() + 1);
                    }
                    cur_chain.push_back(frame);
                }

                if (!cur_chain.empty() && cur_chain != prev_chain) {
                    bool first = true;
                    for (Frame const &fl : cur_chain) {
                        char src[1024];
                        std::snprintf(
                            src,
                            sizeof(src),
                            first ? "; %s:%u\n" : ";   inlined: %s:%u\n",
                            fl.fname.c_str(),
                            fl.line);
                        printer->print(src);

                        // Interleave only the outermost frame's source
                        // (the line the user actually wrote, before any
                        // inlining). The "; inlined: ..." markers already
                        // pinpoint where each deeper frame lives, and
                        // walking the source for every nesting level
                        // would balloon the output -- chains regularly
                        // run 3-5 deep through libbsdf and stdlib
                        // helpers.
                        //
                        // Source lines are nul-terminated into the
                        // reusable emit_buf so we can hand the printer a
                        // single C string regardless of line length. The
                        // 1024-byte snprintf above is fine for the
                        // path+line header but cannot hold arbitrary
                        // user source (esp. one-liner df:: expressions).
                        if (first) {
                            Source_cache::Source_view sv =
                                source_cache.get_line(fl.fname, fl.line);
                            if (sv.size > 0) {
                                static char const prefix[] = ";   src: ";
                                size_t const plen = sizeof(prefix) - 1;
                                emit_buf.clear();
                                emit_buf.insert(
                                    emit_buf.end(),
                                    prefix, prefix + plen);
                                emit_buf.insert(
                                    emit_buf.end(),
                                    sv.data, sv.data + sv.size);
                                emit_buf.push_back('\n');
                                emit_buf.push_back('\0');
                                printer->print(emit_buf.data());
                            }
                        }
                        first = false;
                    }
                    prev_chain.swap(cur_chain);
                }
            }

            llvm::MCInst inst;
            uint64_t inst_size = 0;
            llvm::MCDisassembler::DecodeStatus status =
                m_disasm->getInstruction(
                    inst,
                    inst_size,
                    all_bytes.slice(pos),
                    pc,
                    llvm::nulls());

            std::string out_str;
            llvm::raw_string_ostream out(out_str);
            out << llvm::format("  %016" PRIx64 ": ", pc);

            if (status == llvm::MCDisassembler::Success) {
                if (m_emit_bytes) {
                    // Up to 10 hex bytes inline, then pad to keep the
                    // mnemonic column aligned.
                    uint64_t const max_hex = 10;
                    uint64_t const n = std::min(inst_size, max_hex);
                    for (uint64_t i = 0; i < n; ++i) {
                        out << llvm::format("%02x ", all_bytes[pos + i]);
                    }
                    for (uint64_t i = n; i < max_hex; ++i) {
                        out << "   ";
                    }
                }
                m_printer->printInst(&inst, pc, "", *m_sti, out);
                out << "\n";
                pos += inst_size;
            } else {
                if (m_emit_bytes) {
                    out << llvm::format("%02x ", all_bytes[pos]);
                }
                out << "<unknown>\n";
                ++pos;
            }

            out.flush();
            printer->print(out_str.c_str());
        }
    }
}

}  // mdl
}  // mi
