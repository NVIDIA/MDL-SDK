/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef RENDER_BAKER_BAKER_BAKER_SHARED_H
#define RENDER_BAKER_BAKER_BAKER_SHARED_H

#ifndef __CUDACC__
namespace MI { namespace BAKER {
#endif

// Number of texture spaces supported by the baker. MDL code to bake can use an
// arbitrary number of texture spaces; the baker maps them all to a default one
// that corresponds to the coordinates we are baking to. 16 is relatively
// conservative.
constexpr unsigned BAKER_TEXTURE_SPACES = 16;

enum Baker_state_flags {
    BAKER_STATE_POSITION_DIRECTION = 1u << 0  // state::position() is direction for spherical environment map
};

#ifndef __CUDACC__
} } // namespace MI::BAKER
#endif

#endif // RENDER_BAKER_BAKER_BAKER_SHARED_H
