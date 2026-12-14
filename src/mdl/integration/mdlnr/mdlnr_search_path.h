/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_INTERGRATION_MDLNR_SEARCH_PATH_H
#define MDL_INTERGRATION_MDLNR_SEARCH_PATH_H 1

#include <string>

#include <mi/base/interface_implement.h>
#include <mi/mdl/mdl_mdl.h>
#include <mdl/compiler/compilercore/compilercore_allocator.h>

namespace mi { namespace mdl { class IMDL; } }

namespace MI {
namespace MDLC {

/// A search path helper for neuray.
class MDL_search_path : public mi::mdl::Allocator_interface_implement<mi::mdl::IMDL_search_path>
{
    typedef mi::mdl::Allocator_interface_implement<mi::mdl::IMDL_search_path> Base;
    friend class mi::mdl::Allocator_builder;
public:
    /// Get the number of search paths.
    ///
    /// \param set  the path set
    virtual size_t get_search_path_count(Path_set set) const;

    /// Get the i'th search path.
    ///
    /// \param set  the path set
    /// \param i    index of the path
    virtual char const *get_search_path(Path_set set, size_t i) const;

public:
    /// Factory.
    ///
    /// \param alloc  the allocator.
    static MDL_search_path *create(mi::mdl::IAllocator *alloc);

private:
    /// Constructor.
    ///
    /// \param alloc  the allocator.
    explicit MDL_search_path(mi::mdl::IAllocator *alloc);

private:
    mutable std::string tmp;
};

}  // MDLC
}  // MI

#endif // MDL_INTERGRATION_MDLNR_SEARCH_PATH_H
