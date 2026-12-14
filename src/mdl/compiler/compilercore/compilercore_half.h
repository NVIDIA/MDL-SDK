/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_COMPILERCORE_HALF_H
#define MDL_COMPILERCORE_HALF_H 1

#include <cstdint>

namespace mi {
namespace mdl {

/// Convert an IEEE 754 single float to an IEEE 754-2008 half float.
///
/// \param f  bitwise representation of the single float value
uint16_t bit_single_to_half(uint32_t f);

/// Convert an IEEE 754-2008 half float to an IEEE 754 single float.
///
/// \param h  bitwise representation of the half float value
uint32_t bit_half_to_single(uint16_t h);

}  // mdl
}  // mi

#endif
