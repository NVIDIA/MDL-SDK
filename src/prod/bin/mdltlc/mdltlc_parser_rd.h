/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDLTLC_PARSER_RD_H
#define MDLTLC_PARSER_RD_H 1

#include <cstddef>
#include <string>

#include "mdltlc_locations.h"

class Compilation_unit;

/// Parse MDLTL source text with the hand-written recursive descent parser.
///
/// The parser builds the MDLTL AST in \p unit. On failure, it returns the
/// first diagnostic and its one-based source line and column.
bool mdltlc_parse_rd(
    Compilation_unit &unit,
    char const       *source,
    size_t            length,
    std::string      &error_message,
    unsigned         &error_line,
    unsigned         &error_column);

#endif
