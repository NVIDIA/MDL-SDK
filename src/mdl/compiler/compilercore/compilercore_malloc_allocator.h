/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_MALLOC_ALLOCATOR_H
#define MDL_COMPILERCORE_MALLOC_ALLOCATOR_H 1

#include <mi/base/lock.h>
#include <mi/base/interface_implement.h>

#include "compilercore_cc_conf.h"
#include "compilercore_allocator.h"

namespace mi {
namespace mdl {

/// A very simple allocator interface using malloc/free.
class MallocAllocator MDL_FINAL : public mi::base::Interface_implement<mi::mdl::IAllocator>
{
    typedef mi::base::Interface_implement<mi::mdl::IAllocator> Base;
public:
    void *malloc(mi::Size size) MDL_FINAL;

    void free(void *memory) MDL_FINAL;

    /// Decrements the reference count.
    Uint32 release() const MDL_FINAL;

    /// Create a net MallocAllocator.
    static MallocAllocator *create_instance();

private:
    /// Constructor.
    MallocAllocator();

    /// Destructor.
    ~MallocAllocator() MDL_FINAL;
};

/// An allocator based on new/delete.
class NewAllocator MDL_FINAL : public mi::base::Interface_implement<mi::base::IAllocator>
{
public:
    void *malloc(mi::Size size) MDL_FINAL;

    void free(void *memory) MDL_FINAL;

    /// Create a new NewAllocator.
    static NewAllocator *create_instance();

private:
    /// Constructor.
    NewAllocator();

    /// Destructor.
    ~NewAllocator() MDL_FINAL;
};

}  // mdl
}  // mi

#endif // MDL_COMPILERCORE_MALLOC_ALLOCATOR_H
