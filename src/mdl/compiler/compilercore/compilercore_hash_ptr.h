/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_HASH_PTR_H
#define MDL_COMPILERCORE_HASH_PTR_H 1

#include <cstddef>

namespace mi {
namespace mdl {

/// A hash functor for pointers.
template <typename T>
class Hash_ptr {
public:
    size_t operator()(T const *p) const {
        size_t t = (size_t)p;
        return ((t) / (sizeof(size_t) * 2)) ^ (t >> 16);
    }
};

/// A hash functor for void pointers.
template <>
class Hash_ptr<void> {
public:
    size_t operator()(void const *p) const {
        size_t t = (size_t)p;
        return (t)  ^ (t >> 4);
    }
};

/// A hash functor for void const pointers.
template <>
class Hash_ptr<void const> {
public:
    size_t operator()(void const *p) const {
        size_t t = (size_t)p;
        return (t)  ^ (t >> 4);
    }
};

/// An Equal functor for pointers.
template <typename T>
struct Equal_ptr {
    inline unsigned operator()(const T *a, const T *b) const {
        return a == b;
    }
};

}  // mdl
}  // mi

#endif // MDL_COMPILERCORE_HASH_PTR_H
