/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file
/// \brief Helper function to avoid "unused variable" warnings.

#ifndef BASE_SYSTEM_NO_UNUSED_VARIABLE_WARNING_H
#define BASE_SYSTEM_NO_UNUSED_VARIABLE_WARNING_H

namespace MI { namespace STLEXT {

/**
 * \brief Access a given variable in order to avoid "unused variable" warnings.
 *
 * This function helps to avoid "unused variable" warnings from the compiler in
 * a portable and overhead-free fashion, which is mainly useful in code that
 * has to rely on conditional compilation, i.e. debug vs. release builds. The
 * function is used as follows:
 *
 * <pre>
 *   int i;
 *   no_unused_variable_warning_please(i);
 * </pre>
 */

template <class T>
inline void no_unused_variable_warning_please(T & /* ignored */)
{
}

}} // namespace MI::STLEXT

#endif  // BASE_SYSTEM_NO_UNUSED_VARIABLE_WARNING_H
