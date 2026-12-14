/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <cstdio>
#include <cstdlib>

#include <mi/base/interface_implement.h>

#include "compilercore_malloc_allocator.h"

namespace mi {
namespace mdl {

void *MallocAllocator::malloc(mi::Size size)
{
    void *res = ::malloc(size);
    if (res == NULL && size != 0) {
        fprintf(stderr, "*** Memory exhausted.\n");
        abort();
    }
    return res;
}

void MallocAllocator::free(void *memory)
{
    ::free(memory);
}

// Decrements the reference count.
Uint32 MallocAllocator::release() const
{
    Uint32 cnt = Base::release();
    if (cnt == 1) {
        // we have reached our self-reference, kick this object.
        this->~MallocAllocator();
        // don't do this normally
        ::free((void *)this);
    }
    return cnt;
}

// Create a new MallocAllocator.
MallocAllocator *MallocAllocator::create_instance() {
    MallocAllocator *p = (MallocAllocator *)::malloc(sizeof(MallocAllocator));

    if (p != NULL)
        new (p) MallocAllocator;
    return p;
}

MallocAllocator::MallocAllocator()
: Base(/*initial=*/2)
{
}

MallocAllocator::~MallocAllocator()
{
}

void *NewAllocator::malloc(mi::Size size)
{
    return new char[size];
}

void NewAllocator::free(void *memory)
{
    delete[] (char*) memory;
}


// Create a new NewAllocator.
NewAllocator *NewAllocator::create_instance() {
    return new NewAllocator;
}

NewAllocator::NewAllocator()
{
}

NewAllocator::~NewAllocator()
{
}

}  // mdl
}  // mi
