/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <cstring>

#include <mi/base/handle.h>
#include <mi/mdl/mdl_streams.h>

#include "mdl/compiler/compilercore/compilercore_mdl.h"
#include "mdl/compiler/compilercore/compilercore_tools.h"

#include "generator_code_source_cache.h"

namespace mi {
namespace mdl {

/// Range of bytes covering one source line in a Source_file's buffer.
/// `end` is exclusive and points either at the trailing '\n' (which is
/// itself not stored in any range) or at one past the final byte of the
/// file when the last line is not terminated by a newline.
struct Source_cache::Line_range {
    unsigned start;
    unsigned end;
};

/// In-memory snapshot of a source file. Owns nothing -- `data` and
/// `ranges` both point into the cache's arena. `ranges` carries a
/// sentinel entry at index 0 so callers can index by 1-based DWARF
/// line numbers without offset arithmetic; lines `1 .. n_lines` are
/// populated.
struct Source_cache::Source_file {
    char const *data;
    Line_range *ranges;
    unsigned    size;
    unsigned    n_lines;
};

// Constructor.
Source_cache::Source_cache(IAllocator *alloc, IMDL *mdl)
: m_alloc(alloc)
, m_mdl(mi::base::make_handle_dup(mdl))
, m_arena(alloc)
, m_cache(0, Cache_map::hasher(), Cache_map::key_equal(), alloc)
{
}

// Destructor.
Source_cache::~Source_cache() = default;

// Open the right IInput_stream for `path`.
IInput_stream *Source_cache::open_stream(char const *path)
{
    if (!m_mdl.is_valid_interface()) {
        return nullptr;
    }
    MDL *core = impl_cast<MDL>(m_mdl.get());

    // Builtin / translator-owned module. The leading "::" is the same
    // key MDL::get_builtin_file() expects, so no munging.
    if (path[0] == ':' && path[1] == ':') {
        return core->get_builtin_file(path);
    }

    // String-loaded module: the original text is not retained on the
    // MDL side, so there's nothing to recover.
    if (path[0] == '<' && std::strncmp(path + 1, "string>/", 8) == 0) {
        return nullptr;
    }

    // Treat as an on-disk path. The Windows CRT inside fopen() tolerates
    // mixed forward/back slashes (which is what LLVM's DWARF
    // AbsoluteFilePath resolver hands us when comp_dir uses '/' and the
    // file table basename was emitted with '\'), so we don't normalise.
    return core->create_file_input_stream(path);
}

// Slurp `stream` into the arena and build a line index.
Source_cache::Source_file const *Source_cache::build_source_file(
    IInput_stream *stream)
{
    Arena_builder builder(m_arena);
    Source_file *sf = builder.create<Source_file>();
    sf->data    = nullptr;
    sf->ranges  = nullptr;
    sf->size    = 0;
    sf->n_lines = 0;

    if (stream == nullptr) {
        return sf;
    }

    // IInput_stream has no seek/size facility, so we slurp into a
    // throwaway IAllocator-backed buffer first, then copy into the
    // arena. The scratch buffer dies with this function, so even for
    // libbsdf.cpp (~390 KB) the peak transient footprint is one ~400 KB
    // block on top of the arena copy.
    //
    // '\r' bytes are dropped on read so CRLF and LF files yield
    // identical line indexing (and editor line numbers line up either
    // way).
    vector<char>::Type scratch(m_alloc);
    for (int ch; (ch = stream->read_char()) != -1; ) {
        if (ch != '\r') {
            scratch.push_back(static_cast<char>(ch));
        }
    }
    if (scratch.empty()) {
        return sf;
    }

    size_t const size = scratch.size();
    char *data = static_cast<char *>(m_arena.allocate(size));
    std::memcpy(data, scratch.data(), size);
    sf->data = data;
    sf->size = static_cast<unsigned>(size);

    // Newline count, then adjust for a trailing '\n' that would
    // otherwise spawn a phantom empty line.
    unsigned n_lines = 1;
    for (size_t i = 0; i < size; ++i) {
        if (data[i] == '\n') {
            ++n_lines;
        }
    }
    if (data[size - 1] == '\n') {
        --n_lines;
    }
    sf->n_lines = n_lines;

    Line_range *ranges = static_cast<Line_range *>(
        m_arena.allocate(sizeof(Line_range) * (size_t(n_lines) + 1)));
    ranges[0].start = 0;
    ranges[0].end   = 0;
    sf->ranges = ranges;

    unsigned line       = 1;
    unsigned line_start = 0;
    for (unsigned i = 0; i < size; ++i) {
        if (data[i] == '\n') {
            ranges[line].start = line_start;
            ranges[line].end   = i;  // exclude '\n'
            ++line;
            line_start = i + 1;
        }
    }
    if (line_start < size) {
        // file didn't end with '\n'; close out the trailing line.
        ranges[line].start = line_start;
        ranges[line].end   = static_cast<unsigned>(size);
    }
    return sf;
}

// Return the bytes of one source line, lazily loading the file.
Source_cache::Source_view Source_cache::get_line(
    string const &path,
    unsigned      lineno)
{
    Source_view out;

    Cache_map::iterator it = m_cache.find(path);
    if (it == m_cache.end()) {
        mi::base::Handle<IInput_stream> stream(open_stream(path.c_str()));
        Source_file const *sf = build_source_file(stream.get());
        it = m_cache.insert(Cache_map::value_type(path, sf)).first;
    }

    Source_file const *sf = it->second;
    if (sf == nullptr || lineno == 0 || lineno > sf->n_lines) {
        return out;
    }

    Line_range const &r = sf->ranges[lineno];
    out.data = sf->data + r.start;
    out.size = size_t(r.end) - size_t(r.start);
    return out;
}

}  // mdl
}  // mi
