/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/** \file
 ** \brief
 **/

#ifndef RENDER_MDL_RUNTIME_I_MDLRT_LIGHT_PROFILE_H
#define RENDER_MDL_RUNTIME_I_MDLRT_LIGHT_PROFILE_H

#include <mi/neuraylib/typedefs.h>

#include <base/data/db/i_db_tag.h>
#include <base/data/db/i_db_access.h>
#include <io/scene/lightprofile/i_lightprofile.h>

namespace MI {

namespace DB { class Transaction; }

namespace MDLRT {

class Light_profile
{
public:
    typedef DB::Typed_tag<LIGHTPROFILE::Lightprofile> Tag_type;

    Light_profile() = default;

    Light_profile(Tag_type const &tag, DB::Transaction *trans);
    virtual ~Light_profile();

    float get_power() const { return m_light_profile->get_power(); }

    float get_maximum() const { return m_light_profile->get_maximum(); }

    bool is_valid() const { return m_light_profile->is_valid(); }

    mi::Float32 evaluate(const mi::Float32_2& theta_phi) const;
    mi::Float32_3 sample(const mi::Float32_3& xi) const;
    mi::Float32 pdf(const mi::Float32_2& theta_phi) const;

protected:
    // the underlying light profile
    DB::Access<LIGHTPROFILE::Lightprofile>       m_light_profile;
    DB::Access<LIGHTPROFILE::Lightprofile_impl>  m_light_profile_impl;

    size_t  m_res_t = 0, m_res_p = 0;       // angular resolution of the grid
    float   m_start_t, m_start_p;           // start of the grid
    float   m_delta_t, m_delta_p;           // angular step size
    float   m_inv_delta_t, m_inv_delta_p;   // inverse step size
    float   m_candela_multiplier;           // factor to rescale the normalized data
    float   m_total_power;                  // power of the light source to be able to rescale

    float*  m_cdf_data = nullptr;           // CDFs for sampling a light profile
};

}  // MDLRT
}  // MI

#endif //RENDER_MDL_RUNTIME_I_MDLRT_LIGHT_PROFILE_H
