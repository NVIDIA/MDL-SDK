/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_DOXYGEN_COMMANDS_H
#define MDL_COMPILERCORE_DOXYGEN_COMMANDS_H 1

#include <cstddef>

#include "compilercore_allocator.h"
#include "compilercore_comment_nodes.h"

namespace mi {
namespace mdl {
namespace doc {

/// Get the number of Doxygen commands.
size_t get_doxygen_command_count();

/// Get a Doxygen command by index. The commands are sorted by name in the order of strcmp().
///
/// \param index  the index of the command, must be less than get_doxygen_command_count()
Command_info const *get_doxygen_command(size_t index);

/// Find a Doxygen command by name.
///
/// \param name  the name of the command without the leading marker
///
/// \return the command or nullptr if there is no Doxygen command with this name
Command_info const *find_doxygen_command(Text_ref const &name);

/// Find the Doxygen command that a misspelled name was most probably meant to be.
///
/// This uses the "did you mean" matcher of the compiler (see Levenshtein_matcher), with the rules
/// of Clang for commands: a name of one character is never corrected, and if several commands are
/// equally close there is no result, because this would be a guess.
///
/// \param alloc  the allocator
/// \param name   the name of an unknown command without the leading marker
///
/// \return the command or nullptr if there is none or if there are several candidates
Command_info const *find_similar_doxygen_command(
    IAllocator     *alloc,
    Text_ref const &name);

}  // doc
}  // mdl
}  // mi

#endif
