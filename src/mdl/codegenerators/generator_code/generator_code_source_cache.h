/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_GENERATOR_CODE_SOURCE_CACHE_H
#define MDL_GENERATOR_CODE_SOURCE_CACHE_H 1

#include "mdl/compiler/compilercore/compilercore_cc_conf.h"
#include "mdl/compiler/compilercore/compilercore_allocator.h"
#include "mdl/compiler/compilercore/compilercore_memory_arena.h"

#include <mi/base/handle.h>

namespace mi {
namespace mdl {

class IMDL;
class IInput_stream;

/// Loads MDL source bytes by absolute file path and indexes them by line
/// number for fast random access. Handles all three flavours of "absolute
/// path" that turn up in MDL DWARF info:
///
///   "::abs_name"     -- compiler-owned / translator-owned builtin
///                       module, fetched via MDL::get_builtin_file().
///   "<string>/<id>"  -- string-loaded module, currently not recoverable; returned
///                       as empty.
///   anything else    -- assumed to be an on-disk file and opened via
///                       MDL::create_file_input_stream().
///
/// All loaded bytes live in an internal Memory_arena and stay valid for
/// the lifetime of the cache; get_line() returns non-owning views into it.
/// File contents are loaded lazily on first lookup and never freed before
/// the cache itself, so the cache should be sized to a single
/// disassembly / dump session.
class Source_cache {
public:
    /// Non-owning view of one source line. `data` is NOT nul-terminated
    /// and points into the cache's internal arena; do not free. Both
    /// fields are zero when the requested path/line cannot be resolved.
    struct Source_view {
        char const *data;
        size_t      size;

        /// Constructor.
        ///
        /// \param data  the data to be viewed
        /// \param size  the size of the data
        Source_view(char const *data = nullptr, size_t size = 0)
        : data(data)
        , size(size)
        {}
    };

    /// Constructor.
    ///
    /// \param alloc  the allocator to be used
    /// \param mdl    the MDL compiler, used to open builtin modules and on-disk files
    Source_cache(
        IAllocator *alloc,
         IMDL      *mdl);

    /// Destructor. Drops the arena and the cache map.
    ~Source_cache();

    // Not copyable.
    Source_cache(Source_cache const &) MDL_DELETED_FUNCTION;
    Source_cache &operator=(Source_cache const &) MDL_DELETED_FUNCTION;

    /// Return the bytes of line `lineno` (1-based) in `path`, or
    /// {nullptr, 0} when the source cannot be recovered (unknown path,
    /// out-of-range line, string-loaded module, ...). Loads the file
    /// lazily on first lookup; subsequent lookups for the same path
    /// are O(1) regardless of the line.
    Source_view get_line(
        string const &path,
        unsigned     lineno);

private:
    struct Line_range;
    struct Source_file;

    /// Open the right IInput_stream for `path` (builtin / string / on-disk).
    IInput_stream *open_stream(char const *path);

    /// Slurp `stream` into the arena and build a line index. Returns an
    /// arena-allocated Source_file; never NULL, but `data`/`ranges` are
    /// NULL when the stream was empty or NULL.
    Source_file const *build_source_file(IInput_stream *stream);

private:
    /// Allocator used for the arena chunks and Cache_map nodes.
    IAllocator             *m_alloc;

    /// MDL compiler instance for opening builtin modules and on-disk
    /// files. May be NULL.
    mi::base::Handle<IMDL>  m_mdl;

    /// Backing store for every loaded file's bytes and line index.
    /// Cleared wholesale when this cache is destroyed.
    Memory_arena            m_arena;

    typedef hash_map<
        string, Source_file const *, string_hash<string>
    >::Type Cache_map;

    /// mapping of path -> Source_file. Lazily populated; entries are never evicted.
    Cache_map               m_cache;
};

}  // mdl
}  // mi

#endif  // MDL_GENERATOR_CODE_SOURCE_CACHE_H
