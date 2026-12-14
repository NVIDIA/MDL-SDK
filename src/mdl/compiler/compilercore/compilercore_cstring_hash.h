/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_CSTRING_HASH_H
#define MDL_COMPILERCORE_CSTRING_HASH_H 1

#include <cstring>

namespace mi {
namespace mdl {

/// A functor for comparing C-strings.
struct cstring_equal_to {
    bool operator()(char const *x, char const *y) const {
        return strcmp(x, y) == 0;
    }
};

/// A functor for hashing C-strings.
struct cstring_hash {
    size_t operator()(char const *s) const {
        size_t h = 0;
        for (; *s != '\0'; ++s)
            h = 5 * h + *s;
        return h;
    }
};

}  // mdl
}  // mi

#endif
