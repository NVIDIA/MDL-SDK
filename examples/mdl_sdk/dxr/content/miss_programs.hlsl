/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "content/common.hlsl"
#include "content/environment.hlsl"

// ------------------------------------------------------------------------------------------------
// defined in the global root signature
// ------------------------------------------------------------------------------------------------

// Environment map and sample data for importance sampling
// Texture2D<float4> environment_texture : register(t0,space1);
// StructuredBuffer<Environment_sample_data> environment_sample_buffer : register(t1,space1);

// ------------------------------------------------------------------------------------------------
// miss program for RayType::Radiance
// ------------------------------------------------------------------------------------------------

[shader("miss")]
void RadianceMissProgram(inout RadianceHitInfo payload : SV_RayPayload)
{
    float light_pdf;
    float3 radiance = environment_evaluate( // (see common.hlsl)
        WorldRayDirection(),                // assuming WorldRayDirection() to be normalized
        light_pdf);

    // to incorporate the point light selection probability
    if (scene_constants.point_light_enabled == 1)
        light_pdf *= 0.5f;

    // MIS weight for non-specular BSDF events
    const float mis_weight = (payload.last_bsdf_pdf == DIRAC)
        ? 1.0f
        : payload.last_bsdf_pdf / (payload.last_bsdf_pdf + light_pdf);

    #if defined(MDL_SPECTRAL_RENDERING)
    {
        Spectral_sample rad_s = rgb_to_spectral(radiance, payload.spectral_wavelengths, true);
        Spectral_sample contrib = mulcc(payload.weight, mulcf(rad_s, mis_weight));
        payload.contribution += spectral_to_rgb(contrib, payload.spectral_wavelengths, false);
    }
    #else
    payload.contribution += payload.weight * radiance * mis_weight;
    #endif
    add_flag(payload.flags, FLAG_DONE);
}

// ------------------------------------------------------------------------------------------------
// miss program for RayType::Shadow
// ------------------------------------------------------------------------------------------------

[shader("miss")]
void ShadowMissProgram(inout ShadowHitInfo payload : SV_RayPayload)
{
    payload.isHit = false;
}
