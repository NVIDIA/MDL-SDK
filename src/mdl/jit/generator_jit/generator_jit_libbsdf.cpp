/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file

#include "pch.h"

#include <string>
#include <vector>

#include <zlib.h>

#include <llvm/ADT/SmallVector.h>
#include <llvm/Bitcode/BitcodeReader.h>
#include <llvm/Bitcode/BitcodeWriter.h>
#include <llvm/IR/LLVMContext.h>
#include <llvm/IR/Module.h>
#include <llvm/Support/MemoryBuffer.h>
#include <llvm/Support/raw_ostream.h>

#include "mdl/compiler/compilercore/compilercore_tools.h"
#include "mdl/compiler/compilercore/compilercore_assert.h"
#include "mdl/compiler/compilercore/compilercore_errors.h"

#include "generator_jit_llvm.h"

// The fixed handle-slot morph engine (LLVM-only static library mdl-jit-hsm_xform).
#include "mdl/jit/hsm_xform/hsm_adapt.h"

// Combined, auto-generated registry of the embedded libbsdf bitcode variants.
// Only the variants that are actually embedded appear here; a requested fixed
// handle-slot count that is absent is morphed at runtime from the hsm8 variant.
#include "libbsdf_bitcode.h"

namespace mi {
namespace mdl {

namespace {

// Find the embedded variant for handle-slot mode/spectral, tolerating the debug
// flag in a single pass: an exact (hsm, spectral, debug) match is returned
// immediately; otherwise the same (hsm, spectral) variant with the other debug
// flag is remembered and returned as a fallback. This lets a debug request
// resolve to the release variant in a build that embeds no debug variants (see
// MDL_EMBED_LIBBSDF_DEBUG). Returns nullptr if (hsm, spectral) is not embedded at
// all. hsm is a Df_handle_slot_mode value (fixed slot count n, or -2/-1).
Libbsdf_bitcode_variant const *find_libbsdf_variant(
    int  hsm,
    bool spectral,
    bool debug)
{
    Libbsdf_bitcode_variant const *fallback = nullptr;
    for (size_t i = 0; i < libbsdf_bitcode_variant_count; ++i) {
        Libbsdf_bitcode_variant const &v = libbsdf_bitcode_variants[i];
        if (v.hsm != hsm || v.spectral != spectral) {
            continue;
        }
        if (v.debug == debug) {
            return &v;
        }
        fallback = &v;
    }
    return fallback;
}

// Parse an embedded bitcode variant into a module in llvm_context, or nullptr.
//
// LLVM's bitcode reader needs the whole bitcode as one contiguous, random-access
// buffer (it seeks via BitstreamCursor::JumpToBit and hands out raw pointers), so
// a streaming/inflating adapter is not possible. Compressed (debug) variants are
// therefore inflated into a temporary buffer that only has to outlive the eager
// parseBitcodeFile() call below - it fully materializes the module, after which
// the buffer is freed on return.
std::unique_ptr<llvm::Module> parse_embedded_bitcode(
    llvm::LLVMContext             &llvm_context,
    Libbsdf_bitcode_variant const &variant)
{
    std::vector<unsigned char> inflated;  // must outlive the parse below
    llvm::StringRef bitcode;

    if (variant.is_compressed) {
        inflated.resize(variant.uncompressed_size);
        uLongf dst_size = uLongf(variant.uncompressed_size);
        int const zr = uncompress(
            inflated.data(), &dst_size,
            variant.code, uLong(variant.code_size));
        if (zr != Z_OK || dst_size != variant.uncompressed_size) {
            return nullptr;
        }
        bitcode = llvm::StringRef((char const *) inflated.data(), dst_size);
    } else {
        bitcode = llvm::StringRef((char const *) variant.code, variant.code_size);
    }

    std::unique_ptr<llvm::MemoryBuffer> mem(llvm::MemoryBuffer::getMemBuffer(
        bitcode,
        "libbsdf",
        /*RequiresNullTerminator=*/ false));

    auto mod = llvm::parseBitcodeFile(*mem.get(), llvm_context);
    if (!mod) {
        return nullptr;
    }
    return std::move(mod.get());
}

}  // anonymous namespace

// Load the libbsdf LLVM module.
//
// The embedded set is decided at build time (see gen_libbsdf.py and the
// generated libbsdf_bitcode.h registry). If the requested variant is embedded,
// it is used directly. Otherwise it must be a fixed handle-slot count, which is
// morphed at runtime from the always-embedded hsm8 variant.
//
// A build may omit the debug variants entirely; find_libbsdf_variant() then
// resolves a debug request to the release variant, so the JIT still runs (only
// libbsdf debug info is lost).
std::unique_ptr<llvm::Module> LLVM_code_generator::load_libbsdf(
    llvm::LLVMContext &llvm_context, mdl::Df_handle_slot_mode hsm)
{
    bool const spectral   = m_enable_libbsdf_spectral;
    bool const debug      = m_enable_full_debug;
    int const  hsm_value  = int(hsm);

    // Use the embedded variant directly if we have it.
    if (Libbsdf_bitcode_variant const *variant =
            find_libbsdf_variant(hsm_value, spectral, debug)) {
        std::unique_ptr<llvm::Module> mod =
            parse_embedded_bitcode(llvm_context, *variant);
        if (!mod) {
            error(PARSING_LIBBSDF_MODULE_FAILED, Error_params(get_allocator()));
            MDL_ASSERT(!"Parsing libbsdf failed");
            return nullptr;
        }
        return mod;
    }

    // Not embedded: only fixed handle-slot counts are morph-derived (their
    // Df_handle_slot_mode value is the slot count n), and only from the
    // guaranteed hsm8 variant. Pointer/none (negative) must always be embedded.
    Libbsdf_bitcode_variant const *base = find_libbsdf_variant(DF_HSM_FIXED_8, spectral, debug);
    if (hsm_value <= 0 || base == nullptr) {
        error(PARSING_LIBBSDF_MODULE_FAILED, Error_params(get_allocator()));
        MDL_ASSERT(!"No embedded libbsdf variant and no morph source available");
        return nullptr;
    }
    unsigned const to_n = unsigned(hsm_value);

    // Morph in a private LLVMContext so the libbsdf type names stay clean.
    //
    // The morph engine identifies the handle-slot structs and their element
    // types (e.g. struct.float3) by exact name. The shared code-generator
    // context already holds many of those names - the type mapper creates
    // struct.float3 up front - so parsing the base variant into it would make
    // LLVM rename the freshly parsed structs (struct.float3.<n>), and the morph
    // would no longer recognize the handle-slot arrays. A private context avoids
    // that collision; the morphed module is round-tripped through bitcode into
    // llvm_context afterwards so it links like any embedded variant.
    llvm::LLVMContext morph_context;
    std::unique_ptr<llvm::Module> base_mod =
        parse_embedded_bitcode(morph_context, *base);
    if (!base_mod) {
        error(PARSING_LIBBSDF_MODULE_FAILED, Error_params(get_allocator()));
        MDL_ASSERT(!"Parsing libbsdf failed");
        return nullptr;
    }

    libbsdf_hsm::Color_mode const color_mode =
        spectral ? libbsdf_hsm::Color_mode::SPECTRAL : libbsdf_hsm::Color_mode::RGB;

    // Capture the morph diagnostics so a failure reason reaches the MDL message
    // log. Writing them to llvm::errs() (as before) loses them in GUI hosts such
    // as the dxr example, which do not surface stderr.
    std::string             morph_diagnostics;
    llvm::raw_string_ostream morph_os(morph_diagnostics);
    std::unique_ptr<llvm::Module> morphed = libbsdf_hsm::adapt_libbsdf_fixed_handle_slots(
        std::move(base_mod), to_n, /*from_n=*/ 8u, color_mode, morph_os);
    morph_os.flush();
    if (!morphed) {
        if (!morph_diagnostics.empty()) {
            error(INTERNAL_JIT_BACKEND_ERROR, morph_diagnostics.c_str());
        }
        error(PARSING_LIBBSDF_MODULE_FAILED, Error_params(get_allocator()));
        MDL_ASSERT(!"Morphing libbsdf handle-slot layout failed");
        return nullptr;
    }

    // Round-trip the morphed module from morph_context into the code-generator
    // context (llvm_context) so it can be linked. Serializing to bitcode and
    // re-parsing is the supported way to move a module across LLVMContexts.
    llvm::SmallVector<char, 0> buffer;
    {
        llvm::raw_svector_ostream os(buffer);
        llvm::WriteBitcodeToFile(*morphed, os);
    }
    morphed.reset();  // release the module owned by morph_context

    std::unique_ptr<llvm::MemoryBuffer> mem(llvm::MemoryBuffer::getMemBuffer(
        llvm::StringRef(buffer.data(), buffer.size()),
        "libbsdf_morphed",
        /*RequiresNullTerminator=*/ false));
    auto reparsed = llvm::parseBitcodeFile(*mem.get(), llvm_context);
    if (!reparsed) {
        error(PARSING_LIBBSDF_MODULE_FAILED, Error_params(get_allocator()));
        MDL_ASSERT(!"Re-parsing morphed libbsdf failed");
        return nullptr;
    }
    return std::move(reparsed.get());
}

}  // mdl
}  // mi
