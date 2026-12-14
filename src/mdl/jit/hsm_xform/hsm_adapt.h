/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef MDL_JIT_HSM_XFORM_HSM_ADAPT_H
#define MDL_JIT_HSM_XFORM_HSM_ADAPT_H

#include <memory>
#include <string>
#include <vector>

#include <llvm/IR/LLVMContext.h>

namespace llvm {
class DataLayout;
class Module;
class StructType;
class Type;
class Twine;
class ValueMapTypeRemapper;
class raw_ostream;
}

namespace libbsdf_hsm {

/// Color representation of the libbsdf build being adapted.
///
/// Selects which per-handle payload types count as handle-slot arrays:
/// \c rgb recognizes only `%struct.float3`; \c spectral additionally recognizes
/// `%struct.Spectral_sample_struct`. The spectral payload is never recognized in
/// \c rgb mode, so the two builds cannot be confused.
enum class Color_mode {
    RGB,       ///< RGB build: per-handle color is `%struct.float3`.
    SPECTRAL   ///< Spectral build: color is `%struct.Spectral_sample_struct` or `%struct.float3`.
};

/// One handle-slot array field inside a named libbsdf data struct.
struct Array_field_site {
    std::string struct_name;  ///< Identified LLVM struct name, e.g. "struct.BSDF_evaluate_data".
    unsigned field_index;     ///< Zero-based element index of the `[N x T]` handle-slot field.
};

/// Parametric HSM sites discovered by comparing two fixed-HSM libbsdf modules.
struct Adapt_sites {
    unsigned from_n;                              ///< Handle-slot count of the base module.
    std::vector<Array_field_site> array_fields;   ///< Handle-slot array fields to resize.
    unsigned bound_icmp_count;                    ///< Classified `ult (sub …), from_n` bounds.
};

/// Owns an LLVM context/module and diagnostics for fixed-HSM libbsdf adaptation.
///
/// Empty/unloaded state is valid: construct, then \c load_bitcode. Fresh adapters
/// (distinct contexts) are used when comparing against a reference module.
class Hsm_adapter
{
public:
    /// Construct an unloaded adapter that reports diagnostics to \p diagnostics.
    ///
    /// \param diagnostics  Error/note stream (typically \c llvm::errs())
    /// \param mode         Color mode selecting which payloads are handle-slot
    ///                     arrays (RGB float3 vs. spectral samples)
    Hsm_adapter(llvm::raw_ostream &diagnostics, Color_mode mode);

    Hsm_adapter(Hsm_adapter const &) = delete;
    Hsm_adapter &operator=(Hsm_adapter const &) = delete;

    /// Destroy the owned module and context.
    ~Hsm_adapter();

    /// Load a bitcode file into this adapter's context.
    ///
    /// \param path  Path of the `.bc` file
    ///
    /// \return true on success, false on open/parse failure or if a module is
    ///         already loaded
    bool load_bitcode(char const *path);

    /// Take ownership of an already-parsed module (in the caller's context).
    ///
    /// Alternative to \c load_bitcode for callers that hold the libbsdf module in
    /// memory (for example the JIT backend). The morph clones within the module's
    /// own \c LLVMContext, so the adapter's own context stays unused.
    ///
    /// \param module  Module to adopt; must be non-null and none already loaded
    ///
    /// \return true on success, false if a module is already loaded or \p module
    ///         is null
    bool set_module(std::unique_ptr<llvm::Module> module);

    /// Relinquish ownership of the (adapted or loaded) module.
    ///
    /// \return The owned module, or null if none is loaded
    std::unique_ptr<llvm::Module> take_module();

    /// Discover parametric HSM sites by comparing this (base) module to \p ref.
    ///
    /// Checks that both modules expose the same named handle-slot array fields and,
    /// for \p to_n != 1, the same number of classified handle-bound icmps.
    ///
    /// \param ref     Reference adapter built for \p to_n slots
    /// \param from_n  Handle-slot count of this (base) module
    /// \param to_n    Handle-slot count of \p ref
    /// \param out     Filled with the discovered sites on success
    ///
    /// \return true on success, false on structural mismatch
    bool discover_sites(
        Hsm_adapter const &ref,
        unsigned          from_n,
        unsigned          to_n,
        Adapt_sites       &out);

    /// Adapt this adapter's module from array/bound size \p from_n to \p to_n.
    ///
    /// Creates opaque replacement structs for the handle-slot data layouts, clones
    /// the module through a type remapper, and rewrites classified handle-bound
    /// icmps. On success, \c m_module is replaced by the adapted module.
    ///
    /// \param to_n          Target handle-slot count
    /// \param from_n        Source handle-slot count
    /// \param dump_ir_path  Optional path; when non-null, writes the adapted module
    ///                      as LLVM IR text after morph (diagnostic aid)
    ///
    /// \return true on success, false on failure
    bool adapt(
        unsigned   to_n,
        unsigned   from_n,
        char const *dump_ir_path);

    /// Compare this (adapted) module to a clang-built reference adapter.
    ///
    /// For \p to_n == 1, rewrites the reference's `icmp eq` handle bounds into the
    /// morph's `ult (sub …), 1` form before comparing. Layouts and bound counts must
    /// always match; full IR-text equality is required for \p to_n != 1 and is
    /// accepted as a soft note for hsm1.
    ///
    /// \param ref   Clang-built reference for the same \p to_n
    /// \param to_n  Handle-slot count both modules should describe
    ///
    /// \return true if the adapted module matches the reference
    bool verify_matches(
        Hsm_adapter const &ref,
        unsigned          to_n);

    /// Write applicator header and site tables into \p out_dir.
    ///
    /// Emits `libbsdf_hsm_adapt.h` and `libbsdf_hsm_adapt.inc`. The directory must
    /// already exist; nothing is written into the source tree.
    ///
    /// \param sites           Discovered sites from discover_sites()
    /// \param out_dir         Destination directory (IntDir / CMake generated/)
    /// \param copyright_year  Year stamped into the generated header banner
    ///
    /// \return true if both files were written
    bool emit_adapt_sources(
        Adapt_sites const &sites,
        char const        *out_dir,
        unsigned          copyright_year);

    /// Write this adapter's module as LLVM bitcode to \p out_path.
    ///
    /// \param out_path  Destination `.bc` path
    ///
    /// \return true on success, false if unloaded or the file cannot be written
    bool write_bitcode(char const *out_path);

    /// Code-only fingerprint of the loaded module: normalized IR text after
    /// stripping every metadata attachment (debug info and TBAA), the debug
    /// intrinsics, named metadata, and instruction/block names.
    ///
    /// Two modules that differ only in metadata -- most importantly a `-g`
    /// build versus the same build without `-g` -- produce identical
    /// fingerprints, so equality is an llvm-diff-style "same code ignoring
    /// metadata" check. Operates on a clone; the loaded module is unchanged.
    ///
    /// \return Normalized IR text, or an empty string if no module is loaded
    std::string code_fingerprint() const;

private:
    class Hsm_type_remapper;

    /// Print one diagnostic line to \c m_errs and return false.
    ///
    /// \param message  Diagnostic text (newline appended)
    ///
    /// \return false
    bool error(llvm::Twine const &message);

    /// Copy \p src into a new module in the same LLVMContext, rewriting every type
    /// through \p type_remapper.
    ///
    /// Mirrors llvm::CloneModule(), which does not accept a type remapper: globals
    /// and functions must be created with already-remapped types, because neither a
    /// GlobalVariable's value type nor a Function's signature can be changed after
    /// construction.
    ///
    /// Global aliases and ifuncs are not supported and are reported as an error;
    /// libbsdf has none.
    ///
    /// \param src            Source module to clone
    /// \param type_remapper  Maps each source type to its replacement
    ///
    /// \return The cloned module, or nullptr on failure
    std::unique_ptr<llvm::Module> clone_module_with_type_remap(
        llvm::Module const         &src,
        llvm::ValueMapTypeRemapper &type_remapper);

    /// Collect every `[n x T]` handle-slot array field in the known handle-slot
    /// data structs of \p module, where an accepted payload T depends on
    /// \c m_mode (RGB float3 vs. spectral samples).
    ///
    /// \param module  Module to scan
    /// \param n       Required array length
    /// \param out     Cleared and filled with sites on success
    ///
    /// \return true if at least one site was found
    bool collect_array_sites(
        llvm::Module const            &module,
        unsigned                      n,
        std::vector<Array_field_site> &out);

    /// Rewrite hsm1-style `icmp eq %handle_offset, %handle` into
    /// `icmp ult (sub %handle, %handle_offset), 1` for structural compare.
    ///
    /// \param module  Module to mutate in place (typically a clone of the clang
    ///                hsm1 reference)
    ///
    /// \return true if at least one bound was rewritten
    bool canonicalize_hsm1_bounds(
        llvm::Module &module);

    /// Build one target handle-slot struct body and its alignas(16) padding.
    ///
    /// \param st        Source handle-slot data struct
    /// \param from_n    Source handle-slot count
    /// \param to_n      Target handle-slot count
    /// \param dl        Data layout used to size the padding
    /// \param remapper  Type remapper for non-array fields
    /// \param elems     Cleared and filled with the new body on success
    ///
    /// \return true if the body was built
    bool build_adapted_struct_elements(
        llvm::StructType          *st,
        unsigned                  from_n,
        unsigned                  to_n,
        llvm::DataLayout const    &dl,
        Hsm_type_remapper         &remapper,
        std::vector<llvm::Type *> &elems);

    /// Create the target handle-slot structs and register their type mappings.
    ///
    /// \param from_n    Source handle-slot count
    /// \param to_n      Target handle-slot count
    /// \param remapper  Remapper that receives the primary mappings
    ///
    /// \return true if all three handle-slot structs were registered
    bool create_adapted_structs(
        unsigned          from_n,
        unsigned          to_n,
        Hsm_type_remapper &remapper);

    /// Correct the layout-encoding metadata that still describes the \p from_n
    /// layout after the structs have been morphed to \p to_n, rather than
    /// discarding it: struct-path TBAA member byte offsets (and their access
    /// tags) and debug info (DICompositeType sizes, DIDerivedType member
    /// size/offset, DISubrange element counts).
    ///
    /// Freshly built replacement nodes are collected into a seed map and then
    /// applied across the whole module by a deterministic post-order metadata
    /// rewrite, so every reference to a resized node is rerouted.
    ///
    /// \param module  Adapted module to patch in place
    /// \param from_n  Source handle-slot count (for diagnostics)
    /// \param to_n    Target handle-slot count (for diagnostics)
    ///
    /// \return true on success; false (via error()) if the metadata shape does
    ///         not match the morphed struct layout
    bool patch_layout_metadata(
        llvm::Module &module,
        unsigned      from_n,
        unsigned      to_n);

private:
    llvm::LLVMContext m_context;                 ///< Context owning \c m_module.
    std::unique_ptr<llvm::Module> m_module;      ///< Loaded or adapted module; may be null.
    llvm::raw_ostream &m_errs;                   ///< Diagnostic stream.
    Color_mode m_mode;                           ///< RGB/spectral payload selection.
};

/// Morph a fixed-HSM libbsdf module from \p from_n handle slots to \p to_n.
///
/// Reusable entry point for callers that already hold the base module in memory
/// (the JIT backend loads the embedded `hsm8` bitcode, then morphs it to the
/// requested fixed slot count). The returned module lives in the same
/// \c LLVMContext as \p module. This performs the morph only; verification
/// against a clang-built reference is a build-time concern handled by the
/// libbsdf_hsm_patch tool.
///
/// \param module       Base module (typically `hsm8`); ownership is taken
/// \param to_n         Target handle-slot count (1, 2, or 4)
/// \param from_n       Source handle-slot count (typically 8)
/// \param mode         Color mode selecting handle-slot payloads (RGB/spectral)
/// \param diagnostics  Stream for error messages
///
/// \return The morphed module, or null on failure (a diagnostic is emitted)
std::unique_ptr<llvm::Module> adapt_libbsdf_fixed_handle_slots(
    std::unique_ptr<llvm::Module> module,
    unsigned                      to_n,
    unsigned                      from_n,
    Color_mode                    mode,
    llvm::raw_ostream            &diagnostics);

}  // namespace libbsdf_hsm

#endif
