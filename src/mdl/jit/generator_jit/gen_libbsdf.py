#!/usr/bin/env python
#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# This script generates the combined libbsdf_bitcode.h from one or more
# libbsdf_*.bc inputs. In addition to embedding each bitcode blob as a byte
# array, it emits a small "registry" table describing which variants are
# embedded (color mode, debug flag, handle-slot mode). generator_jit uses that
# table at runtime to decide whether a requested variant is available directly
# or must be morphed from the guaranteed hsm8 variant.

import sys
import os
import re
import zlib

copyright_str = """
/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
"""


def emit_bytes(data, fout):
    """Emit \p data (a bytes object) as a C initializer list into \p fout."""
    i = 0
    fout.write("\t")
    for byte in data:
        if isinstance(byte, str):
            byte = ord(byte)
        fout.write("0x%02x, " % byte)
        if i == 7:
            fout.write("\n\t")
            i = 0
        else:
            i += 1


# zlib compression level for the debug variants. 9 = best ratio; compression
# happens once at build time, so the (larger) time cost is irrelevant.
DEBUG_COMPRESSION_LEVEL = 9


def describe_variant(hsm, spectral, debug):
    """Human-readable one-liner for a variant, e.g. 'spectral hsm8 (debug)'."""
    hsm_token = {-2: "hsmp", -1: "hsmn"}.get(hsm, "hsm%d" % hsm)
    color = "spectral" if spectral else "rgb"
    suffix = " (debug)" if debug else ""
    return "%s %s%s" % (color, hsm_token, suffix)


# Handle-slot mode token -> Df_handle_slot_mode enum value (see
# public/mi/mdl/mdl_target_types.h). The fixed values are the slot count n;
# pointer/none use the enum's negative sentinels.
HSM_VALUES = {
    "hsmp": -2,  # DF_HSM_POINTER
    "hsmn": -1,  # DF_HSM_NONE
    "hsm1":  1,  # DF_HSM_FIXED_1
    "hsm2":  2,  # DF_HSM_FIXED_2
    "hsm4":  4,  # DF_HSM_FIXED_4
    "hsm8":  8,  # DF_HSM_FIXED_8
}


def variant_of(bc_path):
    """Derive (suffix, symbol, hsm, spectral, debug) from a libbsdf_*.bc path.

    Example: libbsdf_spectral_hsm8_debug.bc ->
        suffix   = "_spectral_hsm8_debug"
        symbol   = "libbsdf_bitcode_spectral_hsm8_debug"
        hsm      = 8      (Df_handle_slot_mode value)
        spectral = True
        debug    = True
    """
    bc_name = os.path.basename(bc_path)
    # suffix keeps the leading underscore, drops the trailing ".bc"
    suffix = bc_name[bc_name.find('_'):-3]
    symbol = "libbsdf_bitcode" + suffix

    match = re.search(r"hsm[pn1248]", suffix)
    if match is None:
        raise ValueError("cannot determine handle-slot mode from %s" % bc_name)
    hsm = HSM_VALUES[match.group(0)]

    spectral = "_spectral" in suffix
    debug = suffix.endswith("_debug")
    return suffix, symbol, hsm, spectral, debug


def usage():
    print("Usage: %s <output directory> <inputfile.bc> [<inputfile.bc> ...]"
          % sys.argv[0])
    return 1


def main(args):
    if len(args) < 3:
        return usage()

    out_dir = args[1]
    bc_paths = args[2:]

    variants = [variant_of(bc_path) for bc_path in bc_paths]

    out_path = os.path.join(out_dir, "libbsdf_bitcode.h")
    print("gen_libbsdf: generating %s from %d bitcode variant(s)"
          % (out_path, len(bc_paths)))
    total_bytes = 0
    # One registry row per variant, filled in while emitting the blobs below:
    # (symbol, hsm, spectral, debug, is_compressed, uncompressed_size).
    rows = []
    with open(out_path, "w") as f:
        f.write(copyright_str)
        f.write("\n// Automatically generated. Do not edit.\n")
        f.write("#ifndef LIBBSDF_BITCODE_H\n")
        f.write("#define LIBBSDF_BITCODE_H\n\n")
        f.write("#include <cstddef>\n\n")

        for (suffix, symbol, hsm, spectral, debug), bc_path in zip(
                variants, bc_paths):
            with open(bc_path, "rb") as bc_file:
                raw = bc_file.read()
            uncompressed_size = len(raw)

            # Only the debug variants carry the (large) debug metadata that
            # compresses well; the release variants stay raw so their load path
            # is a plain parse with no decompression cost.
            if debug:
                blob = zlib.compress(raw, DEBUG_COMPRESSION_LEVEL)
                is_compressed = True
            else:
                blob = raw
                is_compressed = False

            f.write("// from libbsdf%s.bc\n" % suffix)
            f.write("static unsigned char const %s[] = {\n" % symbol)
            emit_bytes(blob, f)
            f.write("};\n\n")

            rows.append((symbol, hsm, spectral, debug,
                         is_compressed, uncompressed_size))
            total_bytes += len(blob)

            if is_compressed:
                ratio = (100.0 * len(blob) / uncompressed_size
                         if uncompressed_size else 0.0)
                print("gen_libbsdf:   embedding %-32s (%s, %d -> %d bytes, %.1f%%)"
                      % (os.path.basename(bc_path),
                         describe_variant(hsm, spectral, debug),
                         uncompressed_size, len(blob), ratio))
            else:
                print("gen_libbsdf:   embedding %-32s (%s, %d bytes)"
                      % (os.path.basename(bc_path),
                         describe_variant(hsm, spectral, debug),
                         uncompressed_size))

        f.write("// Registry of embedded libbsdf bitcode variants. generator_jit\n")
        f.write("// looks a requested variant up here; a fixed handle-slot count\n")
        f.write("// that is absent is morphed at runtime from the hsm8 variant.\n")
        f.write("// hsm holds the Df_handle_slot_mode value (see mdl_target_types.h):\n")
        f.write("// the fixed slot count n, or -2 (pointer) / -1 (none).\n")
        f.write("// Debug variants are stored zlib-compressed (is_compressed); code\n")
        f.write("// then points at the compressed blob of code_size bytes that inflates\n")
        f.write("// to uncompressed_size. Release variants are stored raw, so both\n")
        f.write("// sizes are equal and is_compressed is false.\n")
        f.write("struct Libbsdf_bitcode_variant {\n")
        f.write("    int                  hsm;\n")
        f.write("    bool                 spectral;\n")
        f.write("    bool                 debug;\n")
        f.write("    bool                 is_compressed;\n")
        f.write("    unsigned char const *code;\n")
        f.write("    size_t               code_size;\n")
        f.write("    size_t               uncompressed_size;\n")
        f.write("};\n\n")

        f.write("static Libbsdf_bitcode_variant const libbsdf_bitcode_variants[] = {\n")
        for (symbol, hsm, spectral, debug, is_compressed,
             uncompressed_size) in rows:
            f.write("    { %d, %s, %s, %s, %s, sizeof(%s), %d },\n" % (
                hsm,
                "true" if spectral else "false",
                "true" if debug else "false",
                "true" if is_compressed else "false",
                symbol,
                symbol,
                uncompressed_size))
        f.write("};\n\n")

        f.write("static size_t const libbsdf_bitcode_variant_count =\n")
        f.write("    sizeof(libbsdf_bitcode_variants) / "
                "sizeof(libbsdf_bitcode_variants[0]);\n\n")

        f.write("#endif // LIBBSDF_BITCODE_H\n")

    print("gen_libbsdf: wrote %s (%d variant(s), %d bytes embedded)"
          % (out_path, len(variants), total_bytes))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
