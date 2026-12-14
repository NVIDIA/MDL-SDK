/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <cstring>

#include "compilercore_doxygen_commands.h"
#include "compilercore_levenshtein_matcher.h"

namespace mi {
namespace mdl {
namespace doc {

namespace {

typedef Command_info CI;

// The Doxygen commands, sorted by name in the order of strcmp() for the binary search. The rows
// are in compilercore_doxygen_commands.inl, which is a part of this array.
CI const s_commands[] = {
#include "compilercore_doxygen_commands.inl"
};

size_t const s_command_count = sizeof(s_commands) / sizeof(s_commands[0]);

/// Compare a name with the name of a command.
///
/// \param name     the name
/// \param command  the name of a command, zero terminated
///
/// \return a value less than, equal to, or greater than zero, as strcmp() does
int compare_name(
    Text_ref const &name,
    char const     *command)
{
    int result = strncmp(name.data(), command, name.size());
    if (result != 0) {
        return result;
    }
    // the name is a prefix of the command name: equal if the command name ends here
    return command[name.size()] == '\0' ? 0 : -1;
}

}  // anonymous

// Get the number of Doxygen commands.
size_t get_doxygen_command_count()
{
    return s_command_count;
}

// Get a Doxygen command by index.
Command_info const *get_doxygen_command(size_t index)
{
    MDL_ASSERT(index < s_command_count && "command index out of range");
    return &s_commands[index];
}

// Find a Doxygen command by name.
Command_info const *find_doxygen_command(Text_ref const &name)
{
    size_t low  = 0;
    size_t high = s_command_count;

    while (low < high) {
        size_t middle = low + (high - low) / 2;
        int    result = compare_name(name, s_commands[middle].get_name());

        if (result == 0) {
            return &s_commands[middle];
        }
        if (result < 0) {
            high = middle;
        } else {
            low = middle + 1;
        }
    }
    return nullptr;
}

// Find the Doxygen command that a misspelled name was most probably meant to be.
Command_info const *find_similar_doxygen_command(
    IAllocator     *alloc,
    Text_ref const &name)
{
    // single character names, like \t or \n, are not typos of commands
    if (name.size() <= 1) {
        return nullptr;
    }

    // several commands that are equally close are no hint: do not guess
    Levenshtein_matcher matcher(alloc, name.data(), name.size(), Levenshtein_matcher::AM_REJECT);

    Command_info const *similar_command = nullptr;
    for (size_t i = 0; i < s_command_count; ++i) {
        char const *command_name = s_commands[i].get_name();

        // the name of a command is not a typo of itself
        if (compare_name(name, command_name) == 0) {
            continue;
        }
        if (matcher.eval_candidate(command_name)) {
            similar_command = &s_commands[i];
        }
    }
    return matcher.has_match() ? similar_command : nullptr;
}

}  // doc
}  // mdl
}  // mi
