/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_GENERATOR_JIT_LLVM_EXCEPTIONS_H
#define MDL_GENERATOR_JIT_LLVM_EXCEPTIONS_H 1

#include <cstdint>
#include <string>
#include <map>
#include <vector>

#include <llvm/ExecutionEngine/JITEventListener.h>

namespace llvm {
class DWARFContext;
class DIInliningInfo;
struct DILineInfo;
}

namespace mi {
namespace mdl {

struct Local {
    std::string Name;
    std::string Value;
};

// ---------------------------------------------------------------------------
// Module marker note ("module options" descriptor)
//
// The JIT emits a small ELF note record into a dedicated section of every
// generated object file. The crash reporter (and any other consumer of the
// `notifyObjectLoaded` callback) can query the parsed flag word to find out
// which build options the module was generated with, without having to
// thread that state through out-of-band channels.
//
// On COFF (Windows) the same section name is still produced, with the same
// byte content; only the ELF "SHT_NOTE" semantic is lost. Mach-O (macOS) needs
// a "segment,section" specifier, so there the note goes into a dedicated Mach-O
// section (see MDL_NOTE_SECTION_MACHO); the descriptor bytes are identical. The
// reader looks the section up by name -- using the Mach-O section name on Mach-O
// objects and the ELF/COFF name otherwise -- and parses its bytes, so the
// mechanism works on every object format.
// ---------------------------------------------------------------------------

/// Name of the section that holds the module marker note on ELF and COFF. This
/// is also the exact string passed to GlobalVariable::setSection there.
inline constexpr char const *MDL_NOTE_SECTION_NAME = ".note.nvidia.mdl";

/// Section specifier passed to GlobalVariable::setSection on Mach-O, which
/// requires the "<segment>,<section>" form (each field <= 16 chars).
inline constexpr char const *MDL_NOTE_SECTION_MACHO = "__DATA,__mdl_note";

/// The bare Mach-O section name (the part after the comma). This is what
/// llvm::object::SectionRef::getName() returns for Mach-O sections, so the
/// reader matches against this on Mach-O objects.
inline constexpr char const *MDL_NOTE_SECTION_MACHO_NAME = "__mdl_note";

/// Vendor name placed into the note's "name" field (NUL-terminated, padded
/// to a 4-byte boundary as per ELF note conventions).
inline constexpr char const *MDL_NOTE_NAME = "NVIDIA";

/// Note record types written to MDL_NOTE_SECTION_NAME.
enum Mdl_note_type : uint32_t {
    /// Descriptor is a single uint32_t flag word; bits are taken from
    /// `Mdl_note_options_flags`.
    MDL_NOTE_TYPE_OPTIONS = 1,
};

/// Flag bits used in the descriptor of MDL_NOTE_TYPE_OPTIONS records.
enum Mdl_note_options_flags : uint32_t {
    /// Module was generated with floating-point exception trapping in mind.
    MDL_NOTE_OPT_FP_TRAP = 1u << 0,
    /// Module was generated with full debug information.
    MDL_NOTE_OPT_FULL_DEBUG = 1u << 1,
    /// Module was generated with spectral support.
    MDL_NOTE_OPT_SPECTRAL = 1u << 2,
};

/// Get the instruction pointer from the CPU context.
///
/// \param context  the CPU context
///
/// \return the instruction pointer
///
/// This function is used to get the instruction pointer from the CPU context.
uint64_t get_instruction_pointer(void const *context);

/// Get the frame pointer from the CPU context.
///
/// \param context  the CPU context
///
/// \return the frame pointer
///
/// This function is used to get the frame pointer from the CPU context.
uint64_t get_frame_pointer(void const *context);

/// Get the value of a 64-bit dwarf register.
///
/// \param regid        the DWARFregister id
/// \param context      the CPU context
///
/// \return the value of the register
///
/// This function is used to get the value of a 64-bit dwarf register from the
/// CPU context.
uint64_t get_dwarf_reg_64(int regid, void const *context);

/// Get the value of a 128-bit dwarf register.
///
/// \param regid        the DWARF register id
/// \param context      the CPU context
///
/// On entry the destination \p reg is zero-filled; on return it holds the
/// raw 128 bits of the requested register (XMM on x86/x86_64, NEON V on
/// AArch64). For unsupported register ids the value is left as zero.
bool get_dwarf_reg_128(uint32_t reg[4], int regid, void const *context);

/// Returns true if the given DWARF register id refers to a floating-point /
/// SIMD register on the current target architecture (XMM/ST/MM on x86 /
/// x86_64, NEON V on AArch64). Used to route register reads to
/// get_dwarf_reg_128 instead of get_dwarf_reg_64.
bool is_dwarf_fp_register(int regid);

/// Get the index of the last general purpose CPU register.
uint8_t last_gp_register();

/// Get the previous frame address
///
/// \param frame  the frame address
///
/// \return the previous frame address
///
/// This function is used to get the previous frame address.
uint64_t get_previous_frame(uint64_t frame);

/// Get the return address from the frame address
///
/// \param frame  the frame address
///
/// \return the return address
///
/// This function is used to get the return address from the frame address.
uint64_t get_return_address(uint64_t frame);

/// Enable the exception handler
///
/// \return the exception handler handle
void *enable_exception_handler();

/// Disable the exception handler.
///
/// \param handle  the exception handler handle
void disable_exception_handler(void *handle);

class Dwarf_helper : public llvm::JITEventListener {
    friend void print_stack_trace(
        uint64_t   exception_addr,
        uint64_t   frame_addr,
        void const *cpu_context);

    friend bool inside_jitted_code(uint64_t address);

public:
    /// An entry in the function entries map for a jitted function in the object file.
    struct Function_entry {
        /// The address of the function.
        uint64_t Address;
        /// The size of the function.
        uint64_t Size;
        /// The section index of the function (i.e. index of the .text section).
        uint64_t SectionIndex;
        /// The module option flags.
        uint32_t ModuleOptionFlags;
        /// The mangled symbol name (used as the header line by the native
        /// disassembler).
        std::string Name;

        /// The constructor.
        Function_entry(
            uint64_t          address,
            uint64_t          size,
            uint64_t          section_index,
            uint32_t          module_option_flags,
            std::string       name)
        : Address(address)
        , Size(size)
        , SectionIndex(section_index)
        , ModuleOptionFlags(module_option_flags)
        , Name(std::move(name))
        {}
    };

    /// Constructor.
    ///
    /// \param enable_exceptions  true to enable exception handling
    Dwarf_helper(bool enable_exceptions);

    /// Destructor.
    ~Dwarf_helper();

    /// Returns true if the given address is part of the jitted code.
    ///
    /// \param address  the address to check
    ///
    /// \return true if the address is part of the jitted code, false otherwise
    ///
    /// This function is used to check if the given address is part of the jitted code.
    bool inside_jitted_code(uint64_t address) const;

    /// Returns true if the object that contains \p address was tagged with
    /// the FP-trap marker note when it was JIT-compiled. Returns false if
    /// the address does not belong to any tracked object or if the object
    /// was not tagged.
    bool is_fp_trap_marked(uint64_t address) const;

    /// Returns the ObjectKey and Function_entry containing `address`,
    /// or {0, nullptr} if no jitted object contains it.
    std::pair<ObjectKey, Function_entry const *>
    resolve_address(uint64_t address) const;

    /// Returns the Function_entry vector for the object containing `address`,
    /// or nullptr if none. Entries are sorted by Address.
    std::vector<Function_entry> const *get_function_entries(uint64_t address) const;

    /// Returns the DWARFContext for the object containing `address`,
    /// or nullptr if none / not available.
    llvm::DWARFContext *get_dwarf_context(uint64_t address) const;

    /// Returns the marker option flags for the object containing `address`,
    /// or 0 if none.
    uint32_t get_module_option_flags(uint64_t address) const;

private:
    /// Find the function entry E with the greatest E.Address <= address
    /// such that address < E.Address + E.Size. Returns nullptr if none.
    ///
    /// \param entries  the entries to search, sorted by Address
    /// \param address  the address to look up
    static Function_entry const *lookup_function(
        std::vector<Function_entry> const &entries,
        uint64_t                          address);

    /// Get locals for a given address.
    ///
    /// \param address        the address
    /// \param cpu_context    the CPU context
    ///
    /// \return the locals
    ///
    /// This function is used to get locals for a given address.
    std::vector<Local> get_locals_for_address(
        uint64_t   address,
        void const *cpu_context);

    /// Returns debug line info for the given address if it is part of the jitted code.
    ///
    /// \param address  The address to get line info for
    ///
    /// \return the line info
    ///
    /// This function is used to get line info for a given address.
    llvm::DILineInfo get_line_info_for_addr(uint64_t address);

    /// Returns debug inlining info for the given address if it is part of the jitted code.
    ///
    /// \param address  The address to get inlining info for
    ///
    /// \return the inlining info
    ///
    /// This function is used to get inlining info for a given address.
    llvm::DIInliningInfo get_inlining_info_for_addr(uint64_t address);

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

    /// notifyObjectLoaded - Called after an object has had its sections allocated
    /// and addresses assigned to all symbols. Note: Section memory will not have
    /// been relocated yet. notifyFunctionLoaded will not be called for
    /// individual functions in the object.
    ///
    /// \param K            The key of the object
    /// \param Obj          The object file
    /// \param L            The loaded object info
    ///
    /// ELF-specific information
    /// The ObjectImage contains the generated object image
    /// with section headers updated to reflect the address at which sections
    /// were loaded and with relocations performed in-place on debug sections.
    void notifyObjectLoaded(
        ObjectKey                                 K,
        llvm::object::ObjectFile const            &Obj,
        llvm::RuntimeDyld::LoadedObjectInfo const &L) override;

    /// notifyFreeingObject - Called just before the memory associated with
    /// a previously emitted object is released.
    void notifyFreeingObject(ObjectKey K) override;

private:
    /// If true, exception handling is enabled.
    bool m_enable_exceptions;

    std::map<ObjectKey, std::unique_ptr<llvm::DWARFContext> > m_debug_context_map;
    std::map<ObjectKey, llvm::object::OwningBinary<llvm::object::ObjectFile> > m_debug_object_map;
    std::map<ObjectKey, std::vector<Function_entry> > m_function_entries;

    /// Per-object option flags parsed from the MDL marker note (see
    /// MDL_NOTE_TYPE_OPTIONS). Objects without a note are simply absent
    /// from the map (queried with `m_module_option_flags.count(K)`).
    std::map<ObjectKey, uint32_t> m_module_option_flags;

    void *m_exception_handler_handle;

    static Dwarf_helper *g_dwarf_helper;
};


} // namespace mdl
} // namespace mi

#endif // MDL_GENERATOR_JIT_LLVM_EXCEPTIONS_H
