/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#ifndef MDL_LIBMDLRT_H
#define MDL_LIBMDLRT_H

extern "C" void mdl_emission_color(
    float       target[3],
    float const wavelenghts[],
    float const amplitudes[],
    unsigned    num_values);

extern "C" void mdl_reflection_color(
    float       target[3],
    float const wavelenghts[],
    float const amplitudes[],
    unsigned    num_values);

extern "C" void mdl_blackbody(float sRGB[3], float kelvin);

#endif // MDL_LIBMDLRT_H
