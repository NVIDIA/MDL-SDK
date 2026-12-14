#!/usr/bin/env python3
#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

'''Modify some settings in Doxyfile according to dot availability and directory structure.'''

import re
import sys

assert len(sys.argv) >= 1+5

input_file         = sys.argv[1]
output_file        = sys.argv[2]

have_dot_arg       = sys.argv[3]
# Quote backslashes from Windows Paths
dot_path_arg       = re.sub(r'\\',r'\\\\',sys.argv[4])
image_path_arg     = sys.argv[5]
dot_batch_size_arg = sys.argv[6]

# A non-empty path causes a warning, even if dot support itself is disabled.
if have_dot_arg == "NO":
    dot_path_arg = ""

buffer = open(input_file, 'r', encoding="utf-8").readlines()
text = ''.join(buffer)

text = re.compile('(HAVE_DOT\\s*=).*$',   re.M).sub('\\1 %s' % have_dot_arg,   text)
text = re.compile('(DOT_PATH\\s*=).*$',   re.M).sub('\\1 %s' % dot_path_arg,   text)
text = re.compile('(IMAGE_PATH\\s*=).*$', re.M).sub('\\1 %s' % image_path_arg, text)
text += 'DOT_BATCH_SIZE = %s\n' % dot_batch_size_arg

open(output_file, 'w', encoding="utf-8").write(text)
