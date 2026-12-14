/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

/// \file
/// \brief Host-side glue for the CUDA baker: links the embedded PTX with the
///        MDL-generated PTX, uploads textures, launches the bake kernel, and reads
///        the result back. Loads the CUDA driver on demand and links the runtime statically.

#ifndef RENDER_BAKER_BAKER_BAKER_CUDA_OSS_H
#define RENDER_BAKER_BAKER_BAKER_CUDA_OSS_H

#include <mi/base/handle.h>
#include <mi/base/types.h>

// CUDA forward declaration; matches <cuda.h>, which only baker_cuda_oss.cpp
// pulls in.
struct CUctx_st;
typedef struct CUctx_st *CUcontext;

namespace nvcuda { class Driver_functions; }

namespace mi { namespace neuraylib {
    class ICanvas;
    class ITarget_code;
} }

namespace MI {

namespace DB { class Transaction; }

namespace BAKER {

class Baker_module_impl;

/// One-shot CUDA baker for the open-source MDL SDK release. Constructed,
/// invoked once via bake_texture(), then destroyed. All CUDA failures are
/// converted to a false return from bake_texture(); the caller then falls
/// back to the CPU path.
class Baker_cuda_oss {
public:
    Baker_cuda_oss(
        const Baker_module_impl           *baker_module,
        int                                dev_id,
        mi::neuraylib::ITarget_code const *target_code,
        mi::neuraylib::ICanvas            *texture,
        unsigned int                       samples,
        mi::Float32                        min_u,
        mi::Float32                        max_u,
        mi::Float32                        min_v,
        mi::Float32                        max_v,
        mi::Float32                        animation_time,
        float                             *constant_target,
        unsigned int                       constant_target_components,
        unsigned int                       state_flags,
        bool                               is_environment,
        bool                               want_constant_detection);

    ~Baker_cuda_oss();

    Baker_cuda_oss(const Baker_cuda_oss&) = delete;
    Baker_cuda_oss& operator=(const Baker_cuda_oss&) = delete;

    /// Returns true if the construction itself succeeded (CUDA context
    /// obtained and pushed). If false, do not call bake_texture(); construct
    /// the CPU path instead.
    bool is_ready() const { return m_ready; }

    /// Executes the bake on the GPU. Returns false on any CUDA failure; the
    /// canvas/constant_target is left unchanged in that case.
    bool bake_texture(DB::Transaction* transaction);

    /// Whether the last bake_texture() found a uniform result. Only valid
    /// if want_constant_detection was set at construction.
    bool are_all_pixels_equal() const { return m_all_pixels_equal; }

private:
    const nvcuda::Driver_functions                       *m_cuda;
    CUcontext                                            m_pushed_ctx = nullptr;
    mi::base::Handle<mi::neuraylib::ITarget_code const>  m_target_code;
    mi::base::Handle<mi::neuraylib::ICanvas>             m_texture;  // null when baking a constant
    unsigned int                                         m_samples;
    mi::Float32                                          m_min_u, m_max_u, m_min_v, m_max_v;
    mi::Float32                                          m_animation_time;
    float                                               *m_constant_target;
    unsigned int                                         m_constant_target_components;
    unsigned int                                         m_state_flags;
    bool                                                 m_is_environment;
    bool                                                 m_want_constant_detection;
    bool                                                 m_ready = false;
    bool                                                 m_all_pixels_equal = false;
};

} // namespace BAKER
} // namespace MI

#endif // RENDER_BAKER_BAKER_BAKER_CUDA_OSS_H
