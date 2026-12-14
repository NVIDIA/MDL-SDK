#!/usr/bin/env python
#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# This script generates libmdlrt_bitcode.h from libmdlrt.bc

import sys
import os

copyright_str = """
/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
"""

def xxd(filename, fout):
    f = open(filename, "rb")
    bytes = f.read()

    i = 0
    fout.write("\t")
    for byte in bytes:
        if isinstance(byte, str):
            byte = ord(byte)
        fout.write("0x%02x, " % byte)
        if i == 7:
            fout.write("\n\t")
            i = 0
        else:
            i += 1


def usage():
    print("Usage: %s <inputfile> <output directory>" % sys.argv[0])
    return 1


def main(args):
    if len(args) != 3:
        return usage()

    bc_name        = args[1]
    IntDir         = args[2]

    out_name = "libmdlrt_bitcode.h"

    print("Generating %s ..." % out_name)
    with open(os.path.join(IntDir, out_name), "w") as f:
        f.write(copyright_str)
        f.write("\n// Automatically generated from libmdlrt.bc\n\n"
            "static unsigned char const libmdlrt_bitcode[] = {\n")
        xxd(bc_name, f)
        f.write("};\n")

    return 0

if __name__ == "__main__":
    sys.exit(main(sys.argv))
