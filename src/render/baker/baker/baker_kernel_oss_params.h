/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/// \file
/// \brief Host/device shared parameter struct for the open-source-release
///        CUDA baker kernel.

#ifndef RENDER_BAKER_BAKER_BAKER_KERNEL_OSS_PARAMS_H
#define RENDER_BAKER_BAKER_BAKER_KERNEL_OSS_PARAMS_H

namespace MI {
namespace BAKER {

struct Bake_params_oss {
    unsigned int   width;
    unsigned int   height;
    unsigned int   num_samples;
    unsigned int   state_flags;
    unsigned int   is_environment; // bool
    unsigned int   is_bool_target; // 1 when pixel type is Sint8 (MDL bool expression)
    float          du;
    float          dv;
    float          min_u;
    float          max_u;
    float          min_v;
    float          max_v;
    float          animation_time;
};

} // namespace BAKER
} // namespace MI

#endif // RENDER_BAKER_BAKER_BAKER_KERNEL_OSS_PARAMS_H
