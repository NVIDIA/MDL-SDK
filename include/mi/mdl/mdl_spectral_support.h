/******************************************************************************
 * Copyright 2025 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file mi/mdl/mdl_spectral_support.h
/// \brief Defines the size of the spectral samples.
#ifndef MDL_SPECTRAL_SUPPORT_H
#define MDL_SPECTRAL_SUPPORT_H 1

/// The default number of elements in a spectral sample. This value can be configured via the CMake
/// option MDL_DF_SPECTRAL_SAMPLES_OVERRIDE.
#ifndef MDL_DF_SPECTRAL_SAMPLES
#define MDL_DF_SPECTRAL_SAMPLES 5
#endif

#endif // MDL_SPECTRAL_SUPPORT_H
