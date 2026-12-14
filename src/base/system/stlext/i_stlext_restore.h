/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief Utility class to backup and restore temporarily overwritten values.

#ifndef BASE_SYSTEM_STLEXT_RESTORE_H
#define BASE_SYSTEM_STLEXT_RESTORE_H

#include <base/system/main/platform.h>
#include "i_stlext_concepts.h"

namespace MI {
namespace STLEXT {


/** \brief Stores and restores a value.

 This class stores a value on construction and restores it when the object
 goes out of scope. This allows saving and restoring values that are
 temporarily overwritten.
 */
template <typename T>
class Store : private Non_copyable
{
public:
    /// Copy the original value.
    MI_FORCE_INLINE Store(T& t)
    : m_addr(t), m_val(t)
    {}

    /// Copy the original value and overwrite it.
    MI_FORCE_INLINE Store(T& t, const T& new_value)
    : m_addr(t), m_val(t)
    {
        t = new_value;
    }

    /// Restore the original value.
    MI_FORCE_INLINE void restore()
    { m_addr = m_val; }

    /// Restore the original value.
    MI_FORCE_INLINE ~Store()
    { restore(); }

private:
    T&  m_addr; ///< address
    T   m_val;  ///< value
};


}}


#endif //BASE_SYSTEM_STLEXT_RESTORE_H
