/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "libbsdf_internal.h"

// These functions are not implemented and will be replaced during DF instantiation
BSDF_PARAM bool get_material_thin_walled(State *state);
BSDF_PARAM color_sample get_material_ior(State *state);

#include "libbsdf_utilities.h"
#include "libbsdf_multiscatter.h"
namespace multiscatter = mi::libdf::multiscatter;

#ifdef MDL_DF_SPECTRAL_ENABLE
#ifndef MDL_DF_SPECTRAL_SAMPLES
#error Definition of MDL_DF_SPECTRAL_SAMPLES missing
#endif
#endif


namespace
{
    template<typename DF_sample_data>
    BSDF_INLINE color_sample get_df_over_pdf(const DF_sample_data* data);
    template<> BSDF_INLINE color_sample get_df_over_pdf(const BSDF_sample_data* data) {
        return data->bsdf_over_pdf; }

    template<> BSDF_INLINE color_sample get_df_over_pdf(const EDF_sample_data* data) {
        return data->edf_over_pdf; }
    template<typename DF_sample_data>
    BSDF_INLINE void set_df_over_pdf(DF_sample_data* data, color_sample df_over_pdf);
    template<> BSDF_INLINE void set_df_over_pdf(BSDF_sample_data* data, color_sample df_over_pdf) {
        data->bsdf_over_pdf = df_over_pdf; }

    template<> BSDF_INLINE void set_df_over_pdf(EDF_sample_data* data, color_sample df_over_pdf) {
        data->edf_over_pdf = df_over_pdf;}

    template<typename DF_evaluate_data>
    BSDF_INLINE float get_cos(const DF_evaluate_data* data);
    template<> BSDF_INLINE float get_cos(const BSDF_evaluate_data* data) { return 0.0f; }
    template<> BSDF_INLINE float get_cos(const EDF_evaluate_data* data) { return data->cos; }
    template<typename DF_evaluate_data>
    BSDF_INLINE void set_cos(DF_evaluate_data* data, float cos);
    template<> BSDF_INLINE void set_cos(BSDF_evaluate_data* data, float cos) { }
    template<> BSDF_INLINE void set_cos(EDF_evaluate_data* data, float cos) { data->cos = cos; }
    template<> BSDF_INLINE void set_cos(EDF_pdf_data* data, float cos) { }
}


/////////////////////////////////////////////////////////////////////
// general bsdf
/////////////////////////////////////////////////////////////////////

BSDF_INLINE void add_elemental_bsdf_evaluate_contribution(
    BSDF_evaluate_data *data,
    const int handle,
    const color_sample &diffuse,
    const color_sample &glossy)
{
    #if MDL_DF_HANDLE_SLOT_MODE == BSDF_HSMN
        data->bsdf_diffuse += diffuse;
        data->bsdf_glossy += glossy;
    #elif MDL_DF_HANDLE_SLOT_MODE == BSDF_HSMP
        const int index = handle - data->handle_offset;
        if (index >= 0 && index < data->handle_count) {
            data->bsdf_diffuse[index] += diffuse;
            data->bsdf_glossy[index] += glossy;
        }
    #else
        const int index = handle - data->handle_offset;
        if (index >= 0 && index < MDL_DF_HANDLE_SLOT_MODE) {
            data->bsdf_diffuse[index] += diffuse;
            data->bsdf_glossy[index] += glossy;
        }
    #endif
}

BSDF_INLINE void add_elemental_bsdf_auxiliary_contribution(
    BSDF_auxiliary_data *data,
    const int handle,
    const color_sample &inherited_weight,
    const color_sample &albedo_diffuse,
    const color_sample &albedo_glossy,
    const float3 &normal,
    const float glossy_roughness_u,
    const float glossy_roughness_v)
{
    // compute the roughness for the auxiliary buffer
    // the output is non-squared roughness
    const float avg_weight = luminance(inherited_weight);
    const float3 weighted_roughness = make<float3>(
            avg_weight * glossy_roughness_u,
            avg_weight * glossy_roughness_v,
            avg_weight);
    // the z component sums the weights, the caller will divide by z if not zero

    #if MDL_DF_HANDLE_SLOT_MODE == BSDF_HSMN
        data->albedo_diffuse += inherited_weight * albedo_diffuse;
        data->albedo_glossy += inherited_weight * albedo_glossy;
        data->normal += avg_weight * normal;
        data->roughness += weighted_roughness;
    #elif MDL_DF_HANDLE_SLOT_MODE == BSDF_HSMP
    const int index = handle - data->handle_offset;
    if (index >= 0 && index < data->handle_count)
    {
        data->albedo_diffuse[index] += inherited_weight * albedo_diffuse;
        data->albedo_glossy[index] += inherited_weight * albedo_glossy;
        data->normal[index] += avg_weight * normal;
        data->roughness[index] += weighted_roughness;
    }
    #else
    const int index = handle - data->handle_offset;
    if (index >= 0 && index < MDL_DF_HANDLE_SLOT_MODE)
    {
        data->albedo_diffuse[index] += inherited_weight * albedo_diffuse;
        data->albedo_glossy[index] += inherited_weight * albedo_glossy;
        data->normal[index] += avg_weight * normal;
        data->roughness[index] += weighted_roughness;
    }
    #endif
    // (safe) normalization has to happen before reaching the data back to application
}

BSDF_INLINE void add_elemental_edf_evaluate_contribution(
    EDF_evaluate_data *data,
    const int handle,
    const color_sample &edf)
{
    #if MDL_DF_HANDLE_SLOT_MODE == BSDF_HSMN
        data->edf += edf;
    #elif MDL_DF_HANDLE_SLOT_MODE == BSDF_HSMP
        const int index = handle - data->handle_offset;
        if (index >= 0 && index < data->handle_count)
            data->edf[index] += edf;
    #else
        const int index = handle - data->handle_offset;
        if (index >= 0 && index < MDL_DF_HANDLE_SLOT_MODE) {
            data->edf[index] += edf;
        }
    #endif
}

BSDF_INLINE void diffuse_sample(
    BSDF_sample_data *data,
    State *state,
    const Geometry &g,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float roughness,
    const bool transmit,
    const bool lambert_sphere,
    const int handle)
{
    const float cos_alpha = math::max(math::dot(g.n.shading_normal, g.n.geometry_normal), 0.0f);

    const float area_a = (float)(M_PI * 0.5);             // one hemisphere is fully valid
    const float area_b = (float)(M_PI * 0.5) * cos_alpha; // the other is partially shadowed by the geometric normal
    const float area = area_a + area_b;

    bool flip = false;
    // cosine_hemisphere_sample() uniformly samples the disk, need to swap some samples from area 'b' to 'a'
    // (such that the ratio matches the valid area)
    const float prob_flip = (2.0f * area_a / area - 1.0f);
    flip = (data->xi.x < prob_flip);
    if (flip)
        data->xi.x /= prob_flip;
    else
        data->xi.x = saturate_below_one((data->xi.x - prob_flip) / (1.0f - prob_flip));

    float3 local_dir = cosine_hemisphere_sample(make_float2(data->xi.x, data->xi.y));

    float3 x_axis, z_axis;
    // use coordinate system that separates area 'a' and 'b' (x_axis is the separating line)
    if (cos_alpha < 0.999f) {
        x_axis = math::normalize(math::cross(g.n.geometry_normal, g.n.shading_normal));
        z_axis = math::cross(x_axis, g.n.shading_normal);
    } else {
        // don't care, we essentially sample the full hemisphere then anyway
        x_axis = g.x_axis;
        z_axis = g.z_axis;
    }

    if (local_dir.z > 0.0f) {
        if (flip)
            local_dir.z = -local_dir.z;
        else {
            // samples in area 'b' need to be transformed to the unshadowed part of 'b'
            local_dir.z *= cos_alpha;
            local_dir.y = math::sqrt(math::max(1.0f - local_dir.x * local_dir.x - local_dir.z * local_dir.z, 0.0f));
        }
    }
    if (transmit) {
        // for transmission the shadowed part is on the other side
        local_dir.y = -local_dir.y;
        // and we need to flip the direction downwards
        local_dir.z = -local_dir.z;
    }
    data->k2 = math::normalize(
        x_axis * local_dir.x + g.n.shading_normal * local_dir.y + z_axis * local_dir.z);

    if ((math::dot(data->k2, g.n.geometry_normal) <= 0.0f) != transmit) {
        absorb(data);
        return;
    }

    if (lambert_sphere) {
        data->bsdf_over_pdf = lambert_sphere_brdf(data->k1, data->k2, math::max(math::dot(data->k1, g.n.shading_normal), 0.0f), local_dir.y, tint) * area;
    }
    else {
        data->bsdf_over_pdf = tint;
        if (roughness > 0.0f) {
            const float2 factor = eval_oren_nayar(data->k2, data->k1, g.n.shading_normal, roughness);
            data->bsdf_over_pdf *= factor.x;
            data->bsdf_over_pdf += multiscatter_tint * factor.y;
        }
    }

    if (BSDF::calc_pdf_in_sample())
        data->pdf = make_pdf_sample(math::abs(local_dir.y) / area);
    data->event_type = transmit ? BSDF_EVENT_DIFFUSE_TRANSMISSION : BSDF_EVENT_DIFFUSE_REFLECTION;
    data->handle = handle;
}

BSDF_INLINE void diffuse_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float roughness,
    const bool transmit,
    const bool lambert_sphere,
    const int handle)
{
    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float sign = transmit ? -1.0f : 1.0f;
    if (sign * math::dot(data->k2, geometry_normal) <= 0.0f) {
        absorb(data);
        return;
    }
    const float cos_alpha = math::max(math::dot(shading_normal, geometry_normal), 0.0f);
    const float pdf_proj = 1.0f / ((float)(M_PI * 0.5) + (float)(M_PI * 0.5) * cos_alpha);

    const float nk2 = math::max(sign * math::dot(data->k2, shading_normal), 0.0f);
    const float pdf = nk2 * pdf_proj;

    color_sample bsdf_diffuse = make<color_sample>(0.f);
    if (nk2 > 0.0f) {
        if (lambert_sphere)
            bsdf_diffuse = lambert_sphere_brdf(data->k1, data->k2, math::max(math::dot(data->k1, shading_normal),0.0f), nk2, tint) * 2.0f / (1.0f + cos_alpha) * nk2;
        else {
            bsdf_diffuse = tint * pdf;
            if (roughness > 0.0f) {
                const float2 factor = eval_oren_nayar(data->k1, data->k2, shading_normal, roughness);
                bsdf_diffuse *= factor.x;
                bsdf_diffuse += multiscatter_tint * (factor.y * pdf);
            }
        }
    }

    add_elemental_bsdf_evaluate_contribution(
        data, handle, bsdf_diffuse * inherited_weight, make<color_sample>(0.0f));
    data->pdf = make_pdf_sample(pdf);
}

template <typename Data>
BSDF_INLINE void diffuse_pdf(
    Data *data,
    State *state,
    const float3 &inherited_normal,
    const bool transmit)
{
    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float sign = transmit ? -1.0f : 1.0f;
    if (sign * math::dot(data->k2, geometry_normal) <= 0.0f) {
        absorb(data);
        return;
    }
    const float cos_alpha = math::max(math::dot(shading_normal, geometry_normal), 0.0f);
    const float pdf_proj = 1.0f / ((float)(M_PI * 0.5) + (float)(M_PI * 0.5) * cos_alpha);

    const float nk2 = math::max(sign * math::dot(data->k2, shading_normal), 0.0f);
    data->pdf = make_pdf_sample(nk2 * pdf_proj);
}

template <typename Data>
BSDF_INLINE void elemental_bsdf_auxiliary(
    Data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint_diffuse,
    const color_sample &tint_glossy,
    const float glossy_roughness_u,
    const float glossy_roughness_v,
    const int handle)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        absorb(data);
        return;
    }

    add_elemental_bsdf_auxiliary_contribution(
        data,
        handle,
        inherited_weight,
        saturate(tint_diffuse), // diffuse albedo
        saturate(tint_glossy), // glossy albedo
        g.n.shading_normal,
        glossy_roughness_u,
        glossy_roughness_v);
}

/////////////////////////////////////////////////////////////////////
// Hair BSDFs
/////////////////////////////////////////////////////////////////////
#include "libbsdf_hair.h"

/////////////////////////////////////////////////////////////////////
// bsdf()
/////////////////////////////////////////////////////////////////////

BSDF_API void black_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal)
{
    absorb(data);
}

BSDF_API void black_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight)
{
    absorb(data);
}

BSDF_API void black_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal)
{
    absorb(data);
}

BSDF_API void black_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const int handle)
{
    elemental_bsdf_auxiliary(
        data, state, inherited_normal, inherited_weight, make<color_sample>(0.0f), make<color_sample>(0.0f), 0.0f, 0.0f, handle);
}


/////////////////////////////////////////////////////////////////////
// bsdf diffuse_reflection_bsdf(
//     color           tint              = color(1.0),
//     float           roughness         = 0.0,
//     color           multiscatter_tint = color(0.0),
//     uniform string  handle            = ""
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void diffuse_reflection_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const float roughness,
    const color_sample &multiscatter_tint,
    const int handle)
{
    Geometry g;
    if (!is_allowed_reflect(data) ||
            !get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        absorb(data);
        return;
    }

    diffuse_sample(data, state, g, saturate(tint), multiscatter_tint, roughness,
        /*transmit=*/false, /*lambert_sphere=*/false, handle);
}

BSDF_API void diffuse_reflection_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const float roughness,
    const color_sample &multiscatter_tint,
    const int handle)
{
    if (!is_allowed_reflect(data)) {
        absorb(data);
        return;
    }

    diffuse_evaluate(
        data, state, inherited_normal, inherited_weight,
        saturate(tint), multiscatter_tint, roughness,
        /*transmit=*/false, /*lambert_sphere=*/false, handle);
}

BSDF_API void diffuse_reflection_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const float roughness,
    const color_sample &multiscatter_tint,
    const int handle)
{
    if (!is_allowed_reflect(data)) {
        absorb(data);
        return;
    }

    diffuse_pdf(data, state, inherited_normal, /*transmit=*/false);
}

BSDF_API void diffuse_reflection_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const float roughness,
    const color_sample &multiscatter_tint,
    const int handle)
{
    if (is_allowed_reflect(data)) {
        // For the auxiliary functions we are interested only in glossy roughness.
        // Returning zero here since it's more valuable to denoisers to only
        // have glossy roughness.
        // In case the renderer needs to account for diffuse contributions in the
        // roughness, weighting by albedo should provide plausible results:
        // e.g. roughness_mod =
        //          (luminance(albedo_diffuse) + roughness * luminance(albedo_glossy)) /
        //          (luminance(albedo_diffuse) + luminance(albedo_glossy))
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            tint, make<color_sample>(0.0f),
            0.0f, 0.0f,
            handle);
    }
}


/////////////////////////////////////////////////////////////////////
// bsdf dusty_diffuse_reflection_bsdf(
//     color           tint      = color(1.0),
//     uniform string  handle    = ""
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void dusty_diffuse_reflection_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const int handle)
{
    Geometry g;
    if (!is_allowed_reflect(data) ||
            !get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        absorb(data);
        return;
    }

    diffuse_sample(
        data, state, g, saturate(tint),
        /*multiscatter_tint=*/make<color_sample>(0.0f), /*roughness=*/0.0f,
        /*transmit=*/false, /*lambert_sphere=*/true, handle);
}

BSDF_API void dusty_diffuse_reflection_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const int handle)
{
    if (!is_allowed_reflect(data)) {
        absorb(data);
        return;
    }

    diffuse_evaluate(
        data, state, inherited_normal, inherited_weight,
        saturate(tint), /*multiscatter_tint=*/make<color_sample>(0.0f), /*roughness=*/0.0f,
        /*transmit=*/false, /*lambert_sphere=*/true, handle);
}

BSDF_API void dusty_diffuse_reflection_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const int handle)
{
    if (!is_allowed_reflect(data)) {
        absorb(data);
        return;
    }

    diffuse_pdf(data, state, inherited_normal, /*transmit=*/false);
}

BSDF_API void dusty_diffuse_reflection_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const int handle)
{
    if (is_allowed_reflect(data)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight, tint,
            make<color_sample>(0.0f), 0.0f, 0.0f, handle);
    }
}


/////////////////////////////////////////////////////////////////////
// bsdf diffuse_transmission_bsdf(
//     color           tint   = color(1.0),
//     uniform string  handle = ""
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void diffuse_transmission_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const int handle)
{
    Geometry g;
    if (!is_allowed_transmit(data) ||
            !get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        absorb(data);
        return;
    }

    diffuse_sample(
        data, state, g, saturate(tint),
        /*multiscatter_tint=*/make<color_sample>(0.0f), /*roughness=*/0.0f,
        /*transmit=*/true, /*lambert_sphere=*/false, handle);
}

BSDF_API void diffuse_transmission_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const int handle)
{
    if (!is_allowed_transmit(data)) {
        absorb(data);
        return;
    }

    diffuse_evaluate(
        data, state, inherited_normal, inherited_weight,
        saturate(tint), /*multiscatter_tint=*/make<color_sample>(0.0f),  /*roughness=*/0.0f,
        /*transmit=*/true, /*lambert_sphere=*/false, handle);
}

BSDF_API void diffuse_transmission_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const int handle)
{
    if (!is_allowed_transmit(data)) {
        absorb(data);
        return;
    }

    diffuse_pdf(data, state, inherited_normal, /*transmit=*/true);
}

BSDF_API void diffuse_transmission_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const int handle)
{
    if (is_allowed_transmit(data)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight, tint,
            make<color_sample>(0.0f), 0.0f, 0.0f, handle);
    }
}


/////////////////////////////////////////////////////////////////////
// bsdf specular_bsdf(
//     color                tint = color(1.0),
//     scatter_mode         mode = scatter_reflect,
//     backscatter_modifier backscatter = backscatter_node,
//     uniform string       handle = ""
// )
/////////////////////////////////////////////////////////////////////

// no Fresnel effect
class Fresnel_function_none {
public:
    Fresnel_function_none() {}

    template<typename Data>
    BSDF_INLINE color_sample eval(float &w, const Data *state, const float kh) const {
        w = 1.0f;
        return make<color_sample>(1.0f);
    }
};

// dielectric Fresnel
class Fresnel_function_default {
public:
    Fresnel_function_default() {}

    template<typename Data>
    BSDF_INLINE color_sample eval(float &w, const Data *state, const float kh) const {
#ifdef MDL_DF_SPECTRAL_ENABLE
        const color_sample eta = state->ior2 / state->ior1;
        const color_sample f = ior_fresnel(eta, kh);
        w = f.values[0];
        return f;
#else
        const float eta = math::average(state->ior2) / math::average(state->ior1);
        w = ior_fresnel(eta, kh);
        return make<color_sample>(w);
#endif
    }
};

// thin-film-coated dielectric Fresnel
class Fresnel_function_coated {
public:
    BSDF_INLINE
    Fresnel_function_coated(
        State *state,
        const float coat_thickness, const color_sample &coat_ior) :
#ifdef MDL_DF_SPECTRAL_ENABLE
        m_lambda(state->get_wavelengths()),
#endif
        m_coat_thickness(coat_thickness),
        m_coat_ior(average(coat_ior)) { // using scalar IOR for simplicity //!! TODO SPECTRAL
    }

    template<typename Data>
    BSDF_INLINE color_sample eval(float &w, const Data *data, const float kh) const {
#ifdef MDL_DF_SPECTRAL_ENABLE
        if (m_coat_thickness <= 0.0f || m_coat_ior == 1.0f) {
            const color_sample eta = data->ior2 / data->ior1;
            const color_sample f = ior_fresnel(eta, kh);
            w = f.values[0];
            return f;
        } else {
            const color_sample val = thin_film_factor(
                m_lambda,
                m_coat_thickness, m_coat_ior,
                //!! TODO: spectral
                data->ior2.values[0], data->ior1.values[0],
                kh);
            w = val.values[0];
            return val;
        }
#else
        if (m_coat_thickness <= 0.0f || m_coat_ior == 1.0f) {
            const float eta = math::average(data->ior2) / math::average(data->ior1);
            w = ior_fresnel(eta, kh);
            return make<color_sample>(w);
        } else {
            const color_sample val = thin_film_factor(
                m_coat_thickness, m_coat_ior,
                math::average(data->ior2), math::average(data->ior1),
                kh);
            w = math::average(val);
            return val;
        }
#endif
    }

private:
#ifdef MDL_DF_SPECTRAL_ENABLE
    color_sample m_lambda;
#endif
    float m_coat_ior, m_coat_thickness;
};

template <typename Fresnel_function>
BSDF_INLINE void specular_sample(
    const Fresnel_function &fresnel_function,
    BSDF_sample_data *data,
    State *state,
    const Normals &n,
    const bool thin_walled,
    const color_sample &tint,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float nk1 = math::dot(n.shading_normal, data->k1);
    if (nk1 < 0.0f) {
        absorb(data);
        return;
    }

    data->pdf = make_pdf_sample(0.0f);

    // compute probability of selection refraction over reflection
    float f_refl;
    color_sample f_refl_c;
    switch (mode) {
        case scatter_reflect:
            f_refl_c = make<color_sample>(1.0f);
            f_refl = 1.0f;
            break;
        case scatter_transmit:
            f_refl_c = make<color_sample>(0.0f);
            f_refl = 0.0f;
            break;
        case scatter_reflect_transmit:
            f_refl_c = fresnel_function.eval(f_refl, data, nk1);
            break;
    }

    // handle allowed mode
    if (!adapt_reflect_prob_for_allowed_mode(data, mode, &f_refl)) {
        absorb(data);
        return;
    }

    // reflection
    if ((mode == scatter_reflect) ||
        ((mode == scatter_reflect_transmit) &&
         data->xi.x < f_refl))
    {
        data->k2 = (nk1 + nk1) * n.shading_normal - data->k1;

        data->event_type = BSDF_EVENT_SPECULAR_REFLECTION;

        data->bsdf_over_pdf = tint * f_refl_c / f_refl;
    } else {
        // refraction
        // total internal reflection should only be triggered for scatter_transmit
        // (since we should fall in the code-path above otherwise)
        bool tir = false;
        bool dispersion = false;
        if (thin_walled) // single-sided -> propagate old direction
            data->k2 = -data->k1;
        else {
            const float2 refraction_ior = get_refraction_ior(dispersion, data);
            data->k2 = refract(data->k1, n.shading_normal, refraction_ior.x / refraction_ior.y, nk1, tir);
        }

        data->event_type = tir ? BSDF_EVENT_SPECULAR_REFLECTION : BSDF_EVENT_SPECULAR_TRANSMISSION;

        const float inv_prob = 1.0f / (1.0f - f_refl);
#ifdef MDL_DF_SPECTRAL_ENABLE
        data->bsdf_over_pdf.values[0] = tint.values[0] * (1.0f - f_refl_c.values[0]) * inv_prob;
        if (dispersion) {
            for (unsigned int i = 1; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
                data->bsdf_over_pdf.values[i] = 0.0f;
        } else {
            for (unsigned int i = 1; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
                data->bsdf_over_pdf.values[i] = tint.values[i] * (1.0f - f_refl_c.values[i]) * inv_prob;
        }
#else
        data->bsdf_over_pdf = tint * (make<color_sample>(1.0f) - f_refl_c) * inv_prob;
#endif
    }

    // can apply backscattering reflection on k2 in the end, this is equivalent to reflecting k1 beforehand
    data->k2 = apply_backscatter(
        data->k2, backscatter, data->event_type == BSDF_EVENT_SPECULAR_REFLECTION, n.shading_normal,
        (data->event_type == BSDF_EVENT_SPECULAR_REFLECTION) ? nk1 : math::abs(math::dot(data->k2, n.shading_normal)), false);

    // check if the resulting direction is on the correct side of the actual geometry
    const float gnk2 = math::dot(data->k2, n.geometry_normal) * (
        data->event_type == BSDF_EVENT_SPECULAR_REFLECTION ? 1.0f : -1.0f);
    if (gnk2 <= 0.0f) {
        absorb(data);
        return;
    }
    data->handle = handle;
}

BSDF_API void specular_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    Normals n;
    get_oriented_normals(
        n.shading_normal, n.geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    process_ior(data, state);
    const bool thin_walled = get_material_thin_walled(state);

    const Fresnel_function_default fresnel_function;
    specular_sample(fresnel_function, data, state, n, thin_walled, saturate(tint), mode, backscatter, handle);
}

BSDF_API void specular_bsdf_evaluate(
    BSDF_evaluate_data *data,
    const State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    absorb(data);
}

BSDF_API void specular_bsdf_pdf(
    BSDF_pdf_data *data,
    const State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    absorb(data);
}

BSDF_API void specular_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    if (is_allowed_scatter_mode(data, mode)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, 1.0f, 1.0f, handle);
    }
}

/////////////////////////////////////////////////////////////////////
// bsdf thin_film(
//     float coating_thickness,
//     color coating_ior,
//     bsdf base = specular_bsdf(
//         color                tint = color(1.0),
//         scatter_mode         mode = scatter_reflect,
//         backscatter_modifier backscatter = backscatter_none
//         uniform string       handle = ""
//     )
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void thin_film_specular_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    Normals n;
    get_oriented_normals(
        n.shading_normal, n.geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    process_ior(data, state);
    const bool thin_walled = get_material_thin_walled(state);

    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);
    specular_sample(fresnel_function, data, state, n, thin_walled, saturate(tint), mode, backscatter, handle);
}

BSDF_API void thin_film_specular_bsdf_evaluate(
    BSDF_evaluate_data *data,
    const State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    absorb(data);
}

BSDF_API void thin_film_specular_bsdf_pdf(
    BSDF_pdf_data *data,
    const State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    absorb(data);
}

BSDF_API void thin_film_specular_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    if (is_allowed_scatter_mode(data, mode)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, 1.0f, 1.0f, handle);
    }
}


//
// Most glossy BSDF models in MDL are microfacet-theory based along the lines of
// "Bruce Walter, Stephen R. Marschner, Hongsong Li, Kenneth E. Torrance - Microfacet Models For
// Refraction through Rough Surfaces" and "Eric Heitz - Understanding the Masking-Shadowing
// Function in Microfacet-Based BRDFs"
//
// The common utility code uses "Distribution", which has to provide:
// sample():      importance sample visible microfacet normals (i.e. including masking)
// eval():        evaluate microfacet distribution
// mask():        compute masking
// shadow_mask(): combine masking for incoming and outgoing directions
//
// It further uses "Fresnel_function" which encapsulates the Fresnel-effect (if any)
//

template <typename Distribution, typename Fresnel_function>
BSDF_INLINE void microfacet_sample(
    const Distribution &ph,
    const Fresnel_function &fresnel_function,
    BSDF_sample_data *data,
    State *state,
    const Geometry &g,
    const bool thin_walled,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    float& nk1)
{
    nk1 = math::abs(math::dot(data->k1, g.n.shading_normal));

    const float3 k10 = make_float3(
        math::dot(data->k1, g.x_axis),
        nk1,
        math::dot(data->k1, g.z_axis));

    // sample half vector / microfacet normal
    const float3 h0 = ph.sample(data->xi, k10);
    if (math::abs(h0.y) == 0.0f)
    {
        absorb(data);
        return;
    }

    // transform to world
    const float3 h = g.n.shading_normal * h0.y + g.x_axis * h0.x + g.z_axis * h0.z;
    const float kh = math::dot(data->k1, h);

    if (kh <= 0.0f) {
        absorb(data);
        return;
    }

    // compute probability of selecting refraction over reflection
    float f_refl;
    color_sample f_refl_c;
    switch (mode) {
        case scatter_reflect:
            f_refl_c = make<color_sample>(1.0f);
            f_refl = 1.0f;
            break;
        case scatter_transmit:
            f_refl_c = make<color_sample>(0.0f);
            f_refl = 0.0f;
            break;
        case scatter_reflect_transmit:
            f_refl_c = fresnel_function.eval(f_refl, data, kh);
            break;
    }

    // handle allowed mode
    if (!adapt_reflect_prob_for_allowed_mode(data, mode, &f_refl)) {
        absorb(data);
        return;
    }

    float prob;
    if ((mode == scatter_reflect) ||
        ((mode == scatter_reflect_transmit) &&
         data->xi.z < f_refl))
    {
        prob = f_refl;
        // BRDF: reflect
        data->k2 = (2.0f * kh) * h - data->k1;
        data->event_type = BSDF_EVENT_GLOSSY_REFLECTION;
        data->xi.z /= f_refl;

        data->bsdf_over_pdf = f_refl_c / f_refl;
    } else {
        prob = 1.0f - f_refl;
        // A sample must not enter a branch with zero selection probability. This can happen
        // when xi.z is exactly one and the Fresnel reflection probability is one. Reject it
        // before forming 1 / prob, which would otherwise turn the zero transmission weight
        // into 0 * Inf = NaN. The positive-form check also rejects a NaN probability.
        if (!(prob > 0.0f)) {
            absorb(data);
            return;
        }
        bool tir = false;
        bool dispersion = false;
        if (thin_walled) {
            // pseudo-BTDF: flip a reflected reflection direction to the back side
            data->k2 = (2.0f * kh) * h - data->k1;
            data->k2 = math::normalize(
                data->k2 - 2.0f * g.n.shading_normal * math::dot(data->k2, g.n.shading_normal));
        } else {
            // BTDF: refract
            const float2 refraction_ior = get_refraction_ior(dispersion, data);
            data->k2 = refract(data->k1, h, refraction_ior.x / refraction_ior.y, kh, tir);
        }
        data->event_type = tir ? BSDF_EVENT_GLOSSY_REFLECTION : BSDF_EVENT_GLOSSY_TRANSMISSION;
        const float inv_prob = 1.0f / prob;
        data->xi.z = saturate_below_one((data->xi.z - f_refl) * inv_prob);

#ifdef MDL_DF_SPECTRAL_ENABLE
        data->bsdf_over_pdf.values[0] = (1.0f - f_refl_c.values[0]) * inv_prob;
        if (dispersion) {
            for (unsigned int i = 1; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
                data->bsdf_over_pdf.values[i] = 0.0f;
        } else {
            for (unsigned int i = 1; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
                data->bsdf_over_pdf.values[i] = (1.0f - f_refl_c.values[i]) * inv_prob;
        }
#else
        data->bsdf_over_pdf = (make<color_sample>(1.0f) - f_refl_c) * inv_prob;
#endif
    }


    const bool refraction = !thin_walled && (data->event_type == BSDF_EVENT_GLOSSY_TRANSMISSION);

    const float nk2 = math::abs(math::dot(data->k2, g.n.shading_normal));
    // the thin-walled pseudo-BTDF is the BRDF mirrored to the back side, so the microfacet terms
    // must use the unmirrored reflection direction, for which dot(k2, h) == kh
    const float k2h = (thin_walled && (data->event_type == BSDF_EVENT_GLOSSY_TRANSMISSION))
        ? kh : math::abs(math::dot(data->k2, h));

    float G1, G2;
    const float G12 = ph.shadow_mask(
        G1, G2, h0.y,
        k10, kh,
        make_float3(math::dot(data->k2, g.x_axis), nk2, math::dot(data->k2, g.z_axis)), k2h,
        refraction);

    if (G12 <= 0.0f) {
        absorb(data);
        return;
    }
    data->bsdf_over_pdf *= G12 / G1;

    // compute pdf
    if (BSDF::calc_pdf_in_sample())
    {
        data->pdf = make_pdf_sample(ph.eval(h0) * G1 * prob);

        if (refraction) {
            bool dispersion;
            const float2 refraction_ior = get_refraction_ior(dispersion, data);
            const float tmp = kh * refraction_ior.x - k2h * refraction_ior.y;
#ifdef  MDL_DF_SPECTRAL_ENABLE
            const float f = kh * k2h / (nk1 * h0.y * tmp * tmp);
            data->pdf.values[0] *= f;
            if (dispersion) {
                for (unsigned int i = 1; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
                    data->pdf.values[i] = 0.0f;
            } else {
                for (unsigned int i = 1; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
                    data->pdf.values[i] *= f;
            }
#else
            data->pdf *= kh * k2h / (nk1 * h0.y * tmp * tmp);
#endif
        }
        else
            data->pdf *= 0.25f / (nk1 * h0.y);
    }

    // can apply backscattering reflection on k2 in the end, this is equivalent to reflecting k1 beforehand
    data->k2 = apply_backscatter(data->k2, backscatter, (data->event_type & BSDF_EVENT_REFLECTION) != 0, g.n.shading_normal, nk2, false);

    // check if the resulting direction is on the correct side of the actual geometry
    const float gnk2 = math::dot(data->k2, g.n.geometry_normal) * (
        data->event_type == BSDF_EVENT_GLOSSY_REFLECTION ? 1.0f : -1.0f);
    if (gnk2 <= 0.0f) {
        absorb(data);
        return;
    }

    data->handle = handle;
}

template <typename Distribution, typename Data, typename Fresnel_function>
BSDF_INLINE color_sample microfacet_evaluate(
    const Distribution &ph,
    const Fresnel_function &fresnel_function,
    Data *data,
    State *state,
    const Geometry &g,
    const bool thin_walled,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    float &nk1,
    float &nk2)
{
    nk1 = math::abs(math::dot(g.n.shading_normal, data->k1));
    nk2 = math::abs(math::dot(g.n.shading_normal, data->k2));

    // BTDF or BRDF eval?
    const bool backside_eval = math::dot(data->k2, g.n.geometry_normal) < 0.0f;

    // nothing to evaluate for given directions?
    if (( backside_eval && (!is_allowed_transmit(data) || (mode == scatter_reflect))) ||
        (!backside_eval && (!is_allowed_reflect(data)  /*|| (mode == scatter_transmit) && (ior.x < ior.y)*/))) //!! TODO SPECTRAL
    {
        absorb(data);
        return make<color_sample>(0.0f);
    }

    const float3 k1 = apply_backscatter(data->k1, backscatter, !backside_eval, g.n.shading_normal, nk1, true);

    bool dispersion;
    const float2 refraction_ior = get_refraction_ior(dispersion, data);

    const float3 h = compute_half_vector(
        k1, data->k2, g.n.shading_normal, refraction_ior, nk2,
        backside_eval, thin_walled);

    // invalid for reflection / refraction?
    const float nh = math::dot(g.n.shading_normal, h);
    const float k1h = math::dot(k1, h);
    // for the thin-walled pseudo-BTDF, h was computed from the reflection direction mirrored back
    // to the front side, so use that direction here as well (as -dot(k2, h) would be
    // 2 * nk2 * nh - k1h, which wrongly rejects valid directions and can be -0.0, making the
    // v-cavities masking -inf)
    const float k2h = (backside_eval && thin_walled)
        ? math::dot(data->k2 + g.n.shading_normal * (nk2 + nk2), h)
        : math::dot(data->k2, h) * (backside_eval ? -1.0f : 1.0f);
    if (nh < 0.0f || k1h < 0.0f || k2h < 0.0f) {
        absorb(data);
        return make<color_sample>(0.0f);
    }

    float f_refl;
    color_sample f_refl_c;
    bool tir = false;
    switch (mode) {
        case scatter_reflect:
            f_refl_c = make<color_sample>(1.0f);
            f_refl = 1.0f;
            break;
        case scatter_transmit:
            if (!backside_eval) {
                // for scatter_transmit: only allow TIR with BRDF eval
                tir = is_tir(refraction_ior, k1h); //!! TODO SPECTRAL: check
                if (!tir) {
                    absorb(data);
                    return make<color_sample>(0.0f);
                } else {
                    f_refl_c = make<color_sample>(1.0f);
                    f_refl = 1.0f;
                }
            } else {
                f_refl_c = make<color_sample>(0.0f);
                f_refl = 0.0f;
            }
            break;
        case scatter_reflect_transmit:
            f_refl_c = fresnel_function.eval(f_refl, data, k1h);
            break;
    }

    // handle allowed mode
    if (!adapt_reflect_prob_for_allowed_mode(data, mode, &f_refl, tir)) {
        absorb(data);
        return make<color_sample>(0.0f);
    }

    // compute BSDF and pdf
    float pdf = ph.eval(make_float3(math::dot(g.x_axis, h), nh, math::dot(g.z_axis, h)));

    float G1, G2;
    //const float k2h = math::abs(math::dot(data->k2, h));
    const bool refraction = !thin_walled && backside_eval;
    const float G12 = ph.shadow_mask(
        G1, G2, nh,
        make_float3(math::dot(g.x_axis, k1), nk1, math::dot(g.z_axis, data->k1)), k1h,
        make_float3(math::dot(g.x_axis, data->k2), nk2, math::dot(g.z_axis, data->k2)), k2h,
        refraction);

    if (refraction) {
        // refraction pdf and BTDF
        const float tmp = k1h * refraction_ior.x - k2h * refraction_ior.y;
        pdf *= k1h * k2h / (nk1 * nh * tmp * tmp);
    } else {
        // reflection pdf and BRDF (and pseudo-BTDF for thin-walled)
        pdf *= 0.25f / (nk1 * nh);
    }

    const float bsdf_val = pdf * G12;
    pdf *= (backside_eval ? (1.0f - f_refl) : f_refl) * G1;
    data->pdf = make_pdf_sample(pdf);

    color_sample bsdf;
    if (backside_eval) {
#ifdef MDL_DF_SPECTRAL_ENABLE
        bsdf.values[0] = (1.0f - f_refl_c.values[0]) * bsdf_val;
        if (dispersion) {
            for (unsigned int i = 1; i < MDL_DF_SPECTRAL_SAMPLES; ++i) {
                bsdf.values[i] = 0.0f;
                data->pdf.values[i] = 0.0f;
            }
        } else {
            for (unsigned int i = 1; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
                bsdf.values[i] = (1.0f - f_refl_c.values[i]) * bsdf_val;
        }
#else
        bsdf = (make<color_sample>(1.f) - f_refl_c) * bsdf_val;
#endif
    } else
        bsdf = f_refl_c * bsdf_val;

    return bsdf;
}

template <typename Distribution, typename Fresnel_function>
BSDF_INLINE void microfacet_sample(
    const Distribution &ph,
    const Fresnel_function &fresnel_function,
    BSDF_sample_data *data,
    State *state,
    const Geometry& g,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const BSDF_type type,
    const float roughness_u,
    const float roughness_v,
    const unsigned multiscatter_texture_id,
    const BSDF *multiscatter = nullptr,
    const float3 &multiscatter_normal = make_float3(0.0f, 0.0f, 0.0f))
{
    process_ior(data, state);
    const bool thin_walled = get_material_thin_walled(state);
    const Df_flags allowed_mode = get_allowed_scatter_mode(data);
    const bool microfacet_allowed = is_allowed_scatter_mode(data, mode);

    if (multiscatter_texture_id != 0 && multiscatter != nullptr)
    {
        // if we have a non-diffuse multiscatter component, we weight it conservatively by
        // 1 - max(rho(k1), rho(k2)) and cannot use the rejection mechanism as we don't have
        // enough random numbers available

        const bool multiscatter_allowed = multiscatter->has_allowed_components(allowed_mode);
        if (!microfacet_allowed && !multiscatter_allowed) {
            absorb(data);
            return;
        }

        float nk1 = math::abs(math::dot(data->k1, g.n.shading_normal));

        const float2 clamp = make<float2>(0.0f, 1.0f);
        float3 coord = make<float3>(
            multiscatter::compute_lookup_coordinate_x(type, nk1),
            multiscatter::compute_lookup_coordinate_y(type, roughness_u, roughness_v),
            multiscatter::compute_lookup_coordinate_z(
                type,
                /*eta=*/-1.0f)); // currently only used for sheen, no need to supply eta

        const float rho1 = state->tex_lookup_float3_3d(
            multiscatter_texture_id, coord, 0, 0, 0, clamp, clamp, clamp, 0.0f).x;

        if (microfacet_allowed && (!multiscatter_allowed || data->xi.z < rho1))
        {
            // sample microfacet

            const float microfacet_prob = multiscatter_allowed ? rho1 : 1.0f;

            // Only update random number, if microfacet and multiscatter are allowed
            if (multiscatter_allowed) {
                data->xi.z /= rho1;
            }

            microfacet_sample(
                ph, fresnel_function, data, state, g, thin_walled, mode, backscatter, handle, nk1);
            if (data->event_type == BSDF_EVENT_ABSORB)
                return;

            data->bsdf_over_pdf *= tint / microfacet_prob;

            if (BSDF::calc_pdf_in_sample() && microfacet_prob < 1.0f)
            {
                BSDF_pdf_data pdf_data = to_pdf_data(data);
                multiscatter->pdf(&pdf_data, state, multiscatter_normal);
                // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
                data->pdf = pdf_data.pdf + microfacet_prob * (data->pdf - pdf_data.pdf);
            }
        }
        else
        {
            // sample multiscatter

            const float microfacet_prob = microfacet_allowed ? rho1 : 0.0f;

            // Only update random number, if microfacet and multiscatter are allowed
            if (microfacet_allowed) {
                data->xi.z = saturate_below_one((data->xi.z - rho1) / (1.0f - rho1));
            }

            multiscatter->sample(data, state, multiscatter_normal);
            if (data->event_type == BSDF_EVENT_ABSORB)
                return;

            float nk2 = math::abs(math::dot(g.n.shading_normal, data->k2));
            coord.x = multiscatter::compute_lookup_coordinate_x(type, nk2);
            const float rho2 = state->tex_lookup_float3_3d(
                multiscatter_texture_id, coord, 0, 0, 0, clamp, clamp, clamp, 0.0f).x;

            data->bsdf_over_pdf *=
                multiscatter_tint * (1.0f - math::max(rho1, rho2)) / (1.0f - microfacet_prob);

            if (BSDF::calc_pdf_in_sample() && microfacet_prob > 0.0f) {
                BSDF_pdf_data pdf_data = to_pdf_data(data);
                microfacet_evaluate(
                    ph, fresnel_function, &pdf_data, state, g, thin_walled, mode, backscatter, nk1, nk2);
                // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
                data->pdf = data->pdf + microfacet_prob * (pdf_data.pdf - data->pdf);
            }
        }

        return;
    }

    // diffuse multiscatter case (roughness = 0)

    const bool diffuse_multiscatter_allowed = is_allowed_reflect(allowed_mode);
    if (!microfacet_allowed &&
        (multiscatter_texture_id == 0 || mode == scatter_transmit || !diffuse_multiscatter_allowed))
    {
        absorb(data);
        return;
    }

    // sample the single scattering (glossy) BSDF
    float nk1;
    if (microfacet_allowed) {
        microfacet_sample(
            ph, fresnel_function, data, state, g, thin_walled, mode, backscatter, handle, nk1);

        if (multiscatter_texture_id == 0 || mode == scatter_transmit ||
            !diffuse_multiscatter_allowed)
        {
            data->bsdf_over_pdf *= tint;
            return;
        }
    } else {
        nk1 = math::abs(math::dot(data->k1, g.n.shading_normal));
        data->event_type = BSDF_EVENT_ABSORB;
    }

    // sample, in case the multi-scattering part is sampled, k2 will change and rho1 will be > 0
    const float rho1 = multiscatter::sample(
        state, type, roughness_u, roughness_v, nk1,
        multiscatter::get_eta((!thin_walled && (mode != scatter_reflect)), data),
        multiscatter_texture_id, data, g, tint, multiscatter_tint, mode);

    // recompute glossy pdf for new direction
    if (BSDF::calc_pdf_in_sample() && rho1 > 0.0f)
    {
        BSDF_pdf_data pdf_data = to_pdf_data(data);
        float nk2;
        microfacet_evaluate(
            ph, fresnel_function, &pdf_data, state, g, thin_walled, mode, backscatter, nk1, nk2);

        // incorporate multi-scatter part to pdf for the new k2
        multiscatter::sample_update_single_scatter_probability(data, pdf_data.pdf, rho1, nk2);
    }
}

template <typename Distribution, typename Fresnel_function>
BSDF_INLINE void microfacet_sample(
    const Distribution &ph,
    const Fresnel_function &fresnel_function,
    BSDF_sample_data *data,
    State *state,
    const float3 &normal,
    const float3 &tangent_u,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const BSDF_type type,
    const float roughness_u,
    const float roughness_v,
    const unsigned multiscatter_texture_id,
    const BSDF *multiscatter = nullptr,
    const float3 &multiscatter_normal = make_float3(0.0f, 0.0f, 0.0f))
{
    Geometry g;
    if (!get_geometry(g, normal, tangent_u, data->k1, state))
    {
        absorb(data);
        return;
    }

    microfacet_sample(
        ph, fresnel_function, data, state, g, tint, multiscatter_tint, mode, backscatter, handle, type,
        roughness_u, roughness_v, multiscatter_texture_id, multiscatter, multiscatter_normal);
}

struct float3_float {
    color_sample x;
    float y;
};

template <typename Distribution, typename Fresnel_function>
BSDF_INLINE float3_float microfacet_evaluate(
    const Distribution &ph,
    const Fresnel_function &fresnel_function,
    BSDF_evaluate_data *data,
    State *state,
    const Geometry& g,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const BSDF_type type,
    const float roughness_u,
    const float roughness_v,
    const unsigned multiscatter_texture_id,
    float &nk1,
    float &nk2)
{
    process_ior(data, state);
    const bool thin_walled = get_material_thin_walled(state);
    const bool microfacet_allowed = is_allowed_scatter_mode(data, mode);

    const color_sample contrib_single = microfacet_allowed ?
        microfacet_evaluate(ph, fresnel_function, data, state, g, thin_walled, mode, backscatter, nk1, nk2) :
        make<color_sample>(0.0f);

    if (multiscatter_texture_id == 0 || mode == scatter_transmit || !is_allowed_reflect(data))
        return float3_float{contrib_single, 0.0f};

    float2 contrib_multi = multiscatter::evaluate(
        state, type, roughness_u, roughness_v, nk1, nk2,
        multiscatter::get_eta((!thin_walled && (mode != scatter_reflect)), data), multiscatter_texture_id);

    data->pdf *= contrib_multi.x; // * rho1
    if (math::dot(g.n.geometry_normal, data->k2) >= 0.0f)
    {
        data->pdf += make_pdf_sample((1.0f - contrib_multi.x) * (float)(1.0 / M_PI));
    }
    else
        contrib_multi.y = 0.0f; // backside eval

    return float3_float{contrib_single, contrib_multi.y};
}

template <typename Distribution, typename Fresnel_function>
BSDF_INLINE float3_float microfacet_evaluate(
    const Distribution &ph,
    const Fresnel_function &fresnel_function,
    BSDF_evaluate_data *data,
    State *state,
    const float3 &normal,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const BSDF_type type,
    const float roughness_u,
    const float roughness_v,
    const unsigned multiscatter_texture_id)
{
    Geometry g;
    if (!get_geometry(g, normal, tangent_u, data->k1, state)) {
        absorb(data);
        return float3_float{make<color_sample>(0.0f), 0.0f};
    }
    float nk1, nk2;
    return microfacet_evaluate(
        ph, fresnel_function, data, state, g, mode, backscatter, type, roughness_u, roughness_v, multiscatter_texture_id, nk1, nk2);
}

template <typename Distribution, typename Fresnel_function>
BSDF_INLINE float3_float microfacet_evaluate(
    const Distribution &ph,
    const Fresnel_function &fresnel_function,
    BSDF_evaluate_data *data,
    State *state,
    const float3 &normal,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const BSDF_type type,
    const float roughness_u,
    const float roughness_v,
    const unsigned multiscatter_texture_id,
    float &nk1, float &nk2)
{
    Geometry g;
    if (!get_geometry(g, normal, tangent_u, data->k1, state)) {
        absorb(data);
        return float3_float{make<color_sample>(0.0f), 0.0f};
    }
    return microfacet_evaluate(
        ph, fresnel_function, data, state, g, mode, backscatter, type, roughness_u, roughness_v, multiscatter_texture_id, nk1, nk2);
}


template <typename Distribution, typename Fresnel_function>
BSDF_INLINE void microfacet_pdf(
    const Distribution &ph,
    const Fresnel_function &fresnel_function,
    BSDF_pdf_data *data,
    State *state,
    const Geometry& g,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const BSDF_type type,
    const float roughness_u,
    const float roughness_v,
    const unsigned multiscatter_texture_id,
    float &nk1)
{
    process_ior(data, state);
    const bool thin_walled = get_material_thin_walled(state);

    float nk2;
    // note: internally checks and accounts for allowed mode
    microfacet_evaluate(ph, fresnel_function, data, state, g, thin_walled, mode, backscatter, nk1, nk2);

    if (multiscatter_texture_id == 0 || mode == scatter_transmit || !is_allowed_reflect(data))
        return;

    data->pdf = multiscatter::pdf(
        data->pdf,
        state, type, roughness_u, roughness_v, nk1, nk2,
        multiscatter::get_eta((!thin_walled && (mode != scatter_reflect)), data),
        multiscatter_texture_id);
}

template <typename Distribution, typename Fresnel_function>
BSDF_INLINE void microfacet_pdf(
    const Distribution &ph,
    const Fresnel_function &fresnel_function,
    BSDF_pdf_data *data,
    State *state,
    const float3 &normal,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const BSDF_type type,
    const float roughness_u,
    const float roughness_v,
    const unsigned multiscatter_texture_id)
{
    Geometry g;
    if (!get_geometry(g, normal, tangent_u, data->k1, state))
    {
        absorb(data);
        return;
    }
    float nk1;
    microfacet_pdf(
        ph, fresnel_function, data, state, g, mode, backscatter, type, roughness_u, roughness_v, multiscatter_texture_id, nk1);
}

template <typename Distribution, typename Fresnel_function>
BSDF_INLINE void microfacet_pdf(
    const Distribution &ph,
    const Fresnel_function &fresnel_function,
    BSDF_pdf_data *data,
    State *state,
    const float3 &normal,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const BSDF_type type,
    const float roughness_u,
    const float roughness_v,
    const unsigned multiscatter_texture_id,
    float &nk1)
{
    Geometry g;
    get_oriented_normals(
        g.n.shading_normal, g.n.geometry_normal, normal, state->geometry_normal(), data->k1);
    microfacet_pdf(
        ph, fresnel_function, data, state, g, mode, backscatter, type, roughness_u, roughness_v, multiscatter_texture_id, nk1);
}

/////////////////////////////////////////////////////////////////////
// bsdf simple_glossy_bsdf(
//     float                roughness_u,
//     float                roughness_v       = roughness_u,
//     color                tint              = color(1.0),
//     color                multiscatter_tint = color(0.0),
//     float3               tangent_u         = state::texture_tangent_u(0),
//     scatter_mode         mode              = scatter_reflect,
//     backscatter_modifier backscatter       = backscatter_none
//     uniform string       handle            = ""
// )
/////////////////////////////////////////////////////////////////////


// v-cavities masking and and importance sampling utility
// (see "Eric Heitz and Eugene d'Eon - Importance Sampling Microfacet-Based BSDFs with the
// Distribution of Visible Normals")
class Vcavities_masking {
public:
    BSDF_INLINE float3 flip(const float3 &h, const float3 &k, float &xi) const
    {
        const float a = h.y * k.y;
        const float b = h.x * k.x + h.z * k.z;
        const float kh   = math::max(a + b, 0.0f);
        const float kh_f = math::max(a - b, 0.0f);

        const float p_flip = kh_f / (kh + kh_f);
        if (xi < p_flip) {
            xi /= p_flip;
            return make_float3(-h.x, h.y, -h.z);
        } else {
            xi = saturate_below_one((xi - p_flip) / (1.0f - p_flip));
            return h;
        }
    }

    BSDF_INLINE float shadow_mask(
        float &G1, float &G2,
        const float nh,
        const float3 &k1, const float k1h,
        const float3 &k2, const float k2h,
        const bool refraction) const
    {
        G1 = microfacet_mask_v_cavities(nh, k1h, k1.y);
        G2 = microfacet_mask_v_cavities(nh, k2h, k2.y);
        return refraction ?  math::max(G1 + G2 - 1.0f, 0.0f) : math::min(G1, G2);
    }
};

// simple_glossy_bsdf uses a v-cavities-masked Phong distribution
class Distribution_phong_vcavities : public Vcavities_masking {
public:
    BSDF_INLINE Distribution_phong_vcavities(const float roughness_u, const float roughness_v) {
        m_exponent = roughness_to_exponent(
            clamp_roughness(roughness_u), clamp_roughness(roughness_v));
    }

    BSDF_INLINE float3 sample(float4 &xi, const float3 &k) const {
        return flip(hvd_phong_sample(make_float2(xi.x, xi.y), m_exponent), k, xi.z);
    }

    BSDF_INLINE float eval(const float3 &h) const {
        return hvd_phong_eval(m_exponent, h.y, h.x, h.z);
    }

private:
    float2 m_exponent;
};

BSDF_API void simple_glossy_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_phong_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_SIMPLE_GLOSSY_MULTISCATTER);

    microfacet_sample(
        ph, fresnel_function, data, state, inherited_normal, tangent_u,
        saturate(tint), saturate(multiscatter_tint), mode, backscatter, handle,
        SIMPLE_GLOSSY_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void simple_glossy_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_phong_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_SIMPLE_GLOSSY_MULTISCATTER);

    const float3_float contrib = microfacet_evaluate(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        SIMPLE_GLOSSY_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        contrib.y * saturate(multiscatter_tint) * inherited_weight,
        contrib.x * saturate(tint) * inherited_weight);
}

BSDF_API void simple_glossy_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_phong_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_SIMPLE_GLOSSY_MULTISCATTER);

    microfacet_pdf(ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        SIMPLE_GLOSSY_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void simple_glossy_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    if (is_allowed_scatter_mode(data, mode)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, roughness_u, roughness_v, handle);
    }
}

/////////////////////////////////////////////////////////////////////
// bsdf thin_film(
//     float coating_thickness,
//     color coating_ior,
//     bsdf base = simple_glossy_bsdf(
//         float                roughness_u,
//         float                roughness_v       = roughness_u,
//         color                tint              = color(1.0),
//         color                multiscatter_tint = color(0.0),
//         float3               tangent_u         = state->texture_tangent_u(0),
//         scatter_mode         mode              = scatter_reflect,
//         backscatter_modifier backscatter       = backscatter_none,
//         uniform string       handle            = ""
//    )
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void thin_film_simple_glossy_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_phong_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_SIMPLE_GLOSSY_MULTISCATTER);

    microfacet_sample(
        ph, fresnel_function, data, state, inherited_normal, tangent_u,
        saturate(tint), saturate(multiscatter_tint), mode, backscatter, handle,
        SIMPLE_GLOSSY_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void thin_film_simple_glossy_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_phong_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_SIMPLE_GLOSSY_MULTISCATTER);

    const float3_float contrib = microfacet_evaluate(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        SIMPLE_GLOSSY_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        contrib.y * saturate(multiscatter_tint) * inherited_weight,
        contrib.x * saturate(tint) * inherited_weight);
}


BSDF_API void thin_film_simple_glossy_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_phong_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_SIMPLE_GLOSSY_MULTISCATTER);

    microfacet_pdf(ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        SIMPLE_GLOSSY_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void thin_film_simple_glossy_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    if (is_allowed_scatter_mode(data, mode)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, roughness_u, roughness_v, handle);
    }
}


/////////////////////////////////////////////////////////////////////
// bsdf sheen_bsdf(
//     float           roughness,
//     color           tint              = color(1.0),
//     color           multiscatter_tint = color(0.0),
//     bsdf            multiscatter      = diffuse_reflection_bsdf(),
//     uniform string  handle            = ""
// )
/////////////////////////////////////////////////////////////////////

// the sheen bsdf uses a v-cavities-masked sheen (sin^k) distribution
class Distribution_sheen_vcavities : public Vcavities_masking
{
public:
    BSDF_INLINE Distribution_sheen_vcavities(const float roughness)
    {
        m_inv_roughness = 1.0f / clamp_roughness(roughness);
    }

    BSDF_INLINE float3 sample(float4 &xi, const float3 &k) const
    {
        return flip(hvd_sheen_sample(make_float2(xi.x, xi.y), m_inv_roughness), k, xi.z);
    }

    BSDF_INLINE float eval(const float3 &h) const
    {
        return hvd_sheen_eval(m_inv_roughness, h.y);
    }

private:
    float m_inv_roughness;
};


BSDF_API void sheen_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const BSDF &multiscatter,
    const int handle)
{
    const float adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness, roughness)).x;
    const Distribution_sheen_vcavities ph(adapted_roughness);
    const Fresnel_function_none fresnel_function;

    const bool has_multiscatter = !multiscatter.is_black() && !(multiscatter_tint <= 0.f);
    const unsigned int multiscatter_texture_id =
        has_multiscatter ? state->get_bsdf_data_texture_id(BDK_SHEEN_MULTISCATTER) : 0;

    microfacet_sample(
        ph, fresnel_function, data, state, inherited_normal, state->texture_tangent_u(0),
        saturate(tint), saturate(multiscatter_tint),
        scatter_reflect, backscatter_none, handle, SHEEN_BSDF, adapted_roughness, adapted_roughness,
        multiscatter_texture_id,
        multiscatter.is_default_diffuse_reflection() ? nullptr : &multiscatter, inherited_normal);
}

BSDF_API void sheen_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const BSDF &multiscatter,
    const int handle)
{
    const float adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness, roughness)).x;
    const Distribution_sheen_vcavities ph(adapted_roughness);
    const Fresnel_function_none fresnel_function;

    const bool has_multiscatter = !multiscatter.is_black() && !(multiscatter_tint <= 0.0f);
    const unsigned int multiscatter_texture_id =
        has_multiscatter ? state->get_bsdf_data_texture_id(BDK_SHEEN_MULTISCATTER) : 0;

    const bool diffuse_multiscatter = multiscatter.is_default_diffuse_reflection();

    float nk1, nk2;
    const float3_float contrib = microfacet_evaluate(
        ph, fresnel_function, data, state, inherited_normal, state->texture_tangent_u(0),
        scatter_reflect, backscatter_none, SHEEN_BSDF, adapted_roughness, adapted_roughness,
        diffuse_multiscatter ? multiscatter_texture_id : 0, nk1, nk2);

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        contrib.y * saturate(multiscatter_tint) * inherited_weight,
        contrib.x * saturate(tint) * inherited_weight);

    if (has_multiscatter && !diffuse_multiscatter && has_allowed_components(data, multiscatter))
    {
        const float2 clamp = make<float2>(0.0f, 1.0f);
        float3 coord = make<float3>(
            multiscatter::compute_lookup_coordinate_x(SHEEN_BSDF, nk1),
            multiscatter::compute_lookup_coordinate_y(SHEEN_BSDF, roughness, roughness),
            multiscatter::compute_lookup_coordinate_z(SHEEN_BSDF, /*eta=*/-1.0f));
        const float rho1 = state->tex_lookup_float3_3d(multiscatter_texture_id,
            coord, 0, 0, 0, clamp, clamp, clamp, 0.0f).x;
        coord.x = multiscatter::compute_lookup_coordinate_x(SHEEN_BSDF, nk2);
        const float rho2 = state->tex_lookup_float3_3d(multiscatter_texture_id,
            coord, 0, 0, 0, clamp, clamp, clamp, 0.0f).x;

        const pdf_sample pdf = data->pdf;
        const color_sample weight =
            inherited_weight * saturate(multiscatter_tint) * (1.0f - math::max(rho1, rho2));
        multiscatter.evaluate(data, state, inherited_normal, weight);
        // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
        data->pdf = data->pdf + rho1 * (pdf - data->pdf);
    }
}


BSDF_API void sheen_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const BSDF &multiscatter,
    const int handle)
{
    const float adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness, roughness)).x;
    const Distribution_sheen_vcavities ph(adapted_roughness);
    const Fresnel_function_none fresnel_function;

    const bool has_multiscatter = !multiscatter.is_black() && !(multiscatter_tint <= 0.0f);
    const unsigned int multiscatter_texture_id =
        has_multiscatter ? state->get_bsdf_data_texture_id(BDK_SHEEN_MULTISCATTER) : 0;

    const bool diffuse_multiscatter = multiscatter.is_default_diffuse_reflection();

    float nk1;
    microfacet_pdf(
        ph, fresnel_function, data, state, inherited_normal, scatter_reflect, backscatter_none,
        SHEEN_BSDF, adapted_roughness, adapted_roughness,
        diffuse_multiscatter ? multiscatter_texture_id : 0, nk1);

    if (has_multiscatter && !diffuse_multiscatter && has_allowed_components(data, multiscatter))
    {
        const float2 clamp = make<float2>(0.0f, 1.0f);
        float3 coord = make<float3>(
            multiscatter::compute_lookup_coordinate_x(SHEEN_BSDF, nk1),
            multiscatter::compute_lookup_coordinate_y(SHEEN_BSDF, roughness, roughness),
            multiscatter::compute_lookup_coordinate_z(SHEEN_BSDF, /*eta=*/-1.0f));
        const float rho1 = state->tex_lookup_float3_3d(multiscatter_texture_id,
            coord, 0, 0, 0, clamp, clamp, clamp, 0.0f).x;

        const pdf_sample pdf = data->pdf;
        multiscatter.pdf(data, state, inherited_normal);
        // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
        data->pdf = data->pdf + rho1 * (pdf - data->pdf);
    }
}

BSDF_API void sheen_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const BSDF &multiscatter,
    const int handle)
{
    const float nk1 = math::saturate(math::dot(data->k1, inherited_normal));
    float rho1 = 1.0f;
    const bool has_multiscatter = !multiscatter.is_black() && !(multiscatter_tint <= 0.0f);

    if (has_multiscatter && has_allowed_components(data, multiscatter))
    {
        const float2 clamp = make<float2>(0.0f, 1.0f);
        float3 coord = make<float3>(
            multiscatter::compute_lookup_coordinate_x(SHEEN_BSDF, nk1),
            multiscatter::compute_lookup_coordinate_y(SHEEN_BSDF, roughness, roughness),
            multiscatter::compute_lookup_coordinate_z(SHEEN_BSDF, /*eta=*/-1.0f));
         rho1 =
            state->tex_lookup_float3_3d(
                state->get_bsdf_data_texture_id(BDK_SHEEN_MULTISCATTER),
                coord, 0, 0, 0, clamp, clamp, clamp, 0.0f).x;
    }

    elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight, multiscatter_tint * (1.0f - rho1), tint * rho1,
        0.0f, 0.0f, // let sheen behave like diffuse
        handle);
}


/////////////////////////////////////////////////////////////////////
// bsdf backscattering_glossy_reflection_bsdf(
//     float           roughness_u,
//     float           roughness_v       = roughness_u,
//     color           tint              = color(1.0),
//     color           multiscatter_tint = color(0.0),
//     float3          tangent_u         = state->texture_tangent_u(0),
//     uniform string  handle            = ""
// )
/////////////////////////////////////////////////////////////////////

// the backscattering glossy BRDF is inspired by a BRDF model published in
// "The Halfway Vector Disk for BRDF modeling" by Dave Edwards et al.
//
// - it uses a half vector distribution centered around incoming direction constructed using
//   the "scaling projection" and a distribution on the unit disk
// - the distribution is made symmetric by using the minimum of such a half vector distribution
//   constructed from both incoming and outgoing directions
// - further, for the normalization term symmetry is obtained by replacing a division by nk2
//   with a division by max(nk1, nk2)

BSDF_INLINE void backscattering_glossy_sample(
    BSDF_sample_data *data,
    State *state,
    const Geometry &g,
    const float roughness_u,
    const float roughness_v,
    const int handle,
    float &nk1)
{
    const float2 exponent = roughness_to_exponent(
        clamp_roughness(roughness_u), clamp_roughness(roughness_v));

    // sample half vector
    const float2 u = sample_disk_distribution(make_float2(data->xi.x, data->xi.y), exponent);

    const float xk1 = math::dot(g.x_axis, data->k1);
    const float zk1 = math::dot(g.z_axis, data->k1);
    const float2 u1 = u + make_float2(xk1, zk1);

    nk1 = math::dot(data->k1, g.n.shading_normal);
    const float3 h = math::normalize(g.n.shading_normal * nk1 + g.x_axis * u1.x + g.z_axis * u1.y);

    // compute reflection direction
    const float kh = math::dot(data->k1, h);
    data->k2 = h * (kh + kh) - data->k1;

    // check if the resulting direction is on the correct side of the actual geometry
    const float nk2 = math::dot(data->k2, g.n.shading_normal);
    if (nk2 <= 0.0f || math::dot(data->k2, g.n.geometry_normal) <= 0.0f) {
        absorb(data);
        return;
    }

    // compute weight and pdf
    const float nh = math::dot(g.n.shading_normal, h);
    const float inv_nh = 1.0f / nh;
    const float nk1_nh = nk1 * inv_nh;
    const float ph1 = eval_disk_distribution(u.x, u.y, exponent) * nk1_nh * nk1_nh * inv_nh;

    const float nk2_nh = nk2 * inv_nh;
    const float xh = math::dot(g.x_axis, h);
    const float zh = math::dot(g.z_axis, h);
    const float x2 = nk2_nh * xh;
    const float y2 = nk2_nh * zh;
    const float xk2 = math::dot(g.x_axis, data->k2);
    const float zk2 = math::dot(g.z_axis, data->k2);
    const float ph2 = eval_disk_distribution(
        x2 - xk2, y2 - zk2, exponent) * nk2_nh * nk2_nh * inv_nh;

    data->bsdf_over_pdf = make<color_sample>(
        nk2 * math::min(ph1, ph2) / (ph1 * math::max(nk1, nk2)));
    if (BSDF::calc_pdf_in_sample())
        data->pdf = make_pdf_sample(ph1 * 0.25f / kh);

    data->event_type = BSDF_EVENT_GLOSSY_REFLECTION;
    data->handle = handle;
}

BSDF_INLINE float backscattering_glossy_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const Geometry &g,
    const float roughness_u,
    const float roughness_v,
    float &nk1,
    float &nk2)
{
    nk1 = math::dot(data->k1, g.n.shading_normal);
    nk2 = math::dot(data->k2, g.n.shading_normal);
    if (nk2 <= 0.0f) {
        absorb(data);
        return 0.0f;
    }

    const float2 exponent = roughness_to_exponent(
        clamp_roughness(roughness_u), clamp_roughness(roughness_v));

    const float3 h = math::normalize(data->k1 + data->k2);

    const float nh = math::dot(g.n.shading_normal, h);
    const float xh = math::dot(g.x_axis, h);
    const float zh = math::dot(g.z_axis, h);

    const float inv_nh = 1.0f / nh;
    const float nk1_nh = nk1 * inv_nh;
    const float nk2_nh = nk2 * inv_nh;
    const float x1 = nk1_nh * xh;
    const float y1 = nk1_nh * zh;
    const float x2 = nk2_nh * xh;
    const float y2 = nk2_nh * zh;

    const float xk1 = math::dot(data->k1, g.x_axis);
    const float zk1 = math::dot(data->k1, g.z_axis);
    const float ph1 = eval_disk_distribution(
        x1 - xk1, y1 - zk1, exponent) * nk1_nh * nk1_nh * inv_nh;

    const float xk2 = math::dot(data->k2, g.x_axis);
    const float zk2 = math::dot(data->k2, g.z_axis);
    const float ph2 = eval_disk_distribution(
        x2 - xk2, y2 - zk2, exponent) * nk2_nh * nk2_nh * inv_nh;

    const float kh = math::dot(data->k1, h);
    const float f = (0.25f / kh);
    data->pdf = make_pdf_sample(f * ph1);

    return (f * math::min(ph1, ph2) * nk2 / math::max(nk2, nk1));
}

BSDF_API void backscattering_glossy_reflection_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const int handle)
{
    Geometry g;
    if (!is_allowed_reflect(data) || !get_geometry(g, inherited_normal, tangent_u, data->k1, state))
    {
        absorb(data);
        return;
    }

    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    float nk1, nk2;
    const float glossy_contrib = backscattering_glossy_evaluate(
        data, state, g, adapted_roughness.x, adapted_roughness.y, nk1, nk2);
    if (nk2 <= 0.0f || math::dot(g.n.geometry_normal, data->k2) <= 0.0f)
    {
        absorb(data);
        return;
    }

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BACKSCATTERING_GLOSSY_MULTISCATTER);

    float2 multiscatter_contrib;
    if (multiscatter_texture_id == 0)
    {
        multiscatter_contrib = make<float2>(0.0f);
    }
    else
    {
        multiscatter_contrib = multiscatter::evaluate(
            state, BACKSCATTERING_GLOSSY_BSDF,
            adapted_roughness.x, adapted_roughness.y,
            nk1, nk2, -1.0f, multiscatter_texture_id);

        data->pdf = data->pdf * multiscatter_contrib.x +
            make_pdf_sample((1.0f - multiscatter_contrib.x) * (float)(1.0 / M_PI) * nk2);
    }

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        multiscatter_contrib.y * saturate(multiscatter_tint) * inherited_weight,
        glossy_contrib * saturate(tint) * inherited_weight);
}

template <typename Data>
BSDF_INLINE void backscattering_glossy_pdf(
    Data *data,
    State *state,
    const Geometry &g,
    const float roughness_u,
    const float roughness_v,
    float &nk1,
    float &nk2)
{
    nk1 = math::dot(data->k1, g.n.shading_normal);
    nk2 = math::dot(data->k2, g.n.shading_normal);
    if (nk2 <= 0.0f) {
        absorb(data);
        return;
    }

    const float3 h = math::normalize(data->k1 + data->k2);

    const float nh = math::dot(g.n.shading_normal, h);
    const float xh = math::dot(g.x_axis, h);
    const float zh = math::dot(g.z_axis, h);

    const float inv_nh = 1.0f / nh;
    const float nk1_nh = nk1 * inv_nh;
    const float x1 = nk1_nh * xh;
    const float y1 = nk1_nh * zh;

    const float xk1 = math::dot(data->k1, g.x_axis);
    const float zk1 = math::dot(data->k1, g.z_axis);
    const float2 exponent = roughness_to_exponent(
        clamp_roughness(roughness_u), clamp_roughness(roughness_v));
    const float ph1 = eval_disk_distribution(
        x1 - xk1, y1 - zk1, exponent) * nk1_nh * nk1_nh * inv_nh;

    const float kh = math::dot(data->k1, h);
    data->pdf = make_pdf_sample((0.25f / kh) * ph1);
}


BSDF_API void backscattering_glossy_reflection_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const int handle)
{
    Geometry g;
    if (!is_allowed_reflect(data) || !get_geometry(g, inherited_normal, tangent_u, data->k1, state))
    {
        absorb(data);
        return;
    }

    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    // sample the single scattering (glossy) bsdf
    float nk1;
    backscattering_glossy_sample(
        data, state, g, adapted_roughness.x, adapted_roughness.y, handle, nk1);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BACKSCATTERING_GLOSSY_MULTISCATTER);

    if (multiscatter_texture_id == 0) {
        data->bsdf_over_pdf *= tint;
        return;
    }

    // sample, in case the multi-scattering part is sampled, k2 will change and rho1 will be > 0
    const float rho1 = multiscatter::sample(
        state, BACKSCATTERING_GLOSSY_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        nk1, -1.0f, multiscatter_texture_id, data, g, tint, multiscatter_tint, scatter_reflect);

    // recompute glossy pdf for new direction
    if (BSDF::calc_pdf_in_sample() && rho1 > 0.0f)
    {
        BSDF_pdf_data pdf_data = to_pdf_data(data);
        float nk2;
        backscattering_glossy_pdf(
            &pdf_data, state, g, adapted_roughness.x, adapted_roughness.y, nk1, nk2);

        // incorporate multi-scatter part to pdf for the new k2
        multiscatter::sample_update_single_scatter_probability(data, pdf_data.pdf, rho1, nk2);
    }
}

BSDF_API void backscattering_glossy_reflection_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const int handle)
{
    Geometry g;
    if (!is_allowed_reflect(data) || !get_geometry(g, inherited_normal, tangent_u, data->k1, state))
    {
        absorb(data);
        return;
    }

    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    float nk1, nk2;
    backscattering_glossy_pdf(data, state, g, adapted_roughness.x, adapted_roughness.y, nk1, nk2);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BACKSCATTERING_GLOSSY_MULTISCATTER);

    if (multiscatter_texture_id == 0)
        return;

    data->pdf = multiscatter::pdf(
        data->pdf,
        state, BACKSCATTERING_GLOSSY_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        nk1, nk2, -1.0f, multiscatter_texture_id);
}

BSDF_API void backscattering_glossy_reflection_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const int handle)
{
    if (is_allowed_reflect(data)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, roughness_u, roughness_v, handle);
    }
}


/////////////////////////////////////////////////////////////////////
// bsdf microfacet_beckmann_vcavities_bsdf(
//     float                roughness_u,
//     float                roughness_v       = roughness_u,
//     color                tint              = color(1.0),
//     color                multiscatter_tint = color(0.0),
//     float3               tangent_u         = state::texture_tangent_u(0),
//     scatter_mode         mode              = scatter_reflect,
//     backscatter_modifier backscatter       = backscatter_none,
//     uniform string       handle            = ""
// )
/////////////////////////////////////////////////////////////////////

class Distribution_beckmann_vcavities : public Vcavities_masking {
public:
    BSDF_INLINE Distribution_beckmann_vcavities(const float roughness_u, const float roughness_v) {
        m_inv_roughness = make_float2(
            1.0f / clamp_roughness(roughness_u), 1.0f / clamp_roughness(roughness_v));
    }

    BSDF_INLINE float3 sample(float4 &xi, const float3 &k) const {
        return flip(hvd_beckmann_sample(make_float2(xi.x, xi.y), m_inv_roughness), k, xi.z);
    }

    BSDF_INLINE float eval(const float3 &h) const {
        return hvd_beckmann_eval(m_inv_roughness, h.y, h.x, h.z);
    }

private:
    float2 m_inv_roughness;
};


BSDF_API void microfacet_beckmann_vcavities_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_beckmann_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BECKMANN_VC_MULTISCATTER);

    microfacet_sample(
        ph, fresnel_function, data, state, inherited_normal, tangent_u,
        saturate(tint), saturate(multiscatter_tint), mode, backscatter, handle,
        MICROFACET_BECKMANN_VCAVITIES_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void microfacet_beckmann_vcavities_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_beckmann_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BECKMANN_VC_MULTISCATTER);

    const float3_float contrib = microfacet_evaluate(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_BECKMANN_VCAVITIES_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        (saturate(multiscatter_tint) * inherited_weight) * contrib.y,
        (saturate(tint) * inherited_weight) * contrib.x);
}


BSDF_API void microfacet_beckmann_vcavities_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_beckmann_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BECKMANN_VC_MULTISCATTER);

    microfacet_pdf(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_BECKMANN_VCAVITIES_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void microfacet_beckmann_vcavities_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    if (is_allowed_scatter_mode(data, mode)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, roughness_u, roughness_v, handle);
    }
}

/////////////////////////////////////////////////////////////////////
// bsdf thin_film(
//     float coating_thickness,
//     color coating_ior,
//     bsdf base = microfacet_beckmann_vcavities_bsdf(
//         float                roughness_u,
//         float                roughness_v       = roughness_u,
//         color                tint              = color(1.0),
//         color                multiscatter_tint = color(0.0),
//         float3               tangent_u         = state->texture_tangent_u(0),
//         scatter_mode         mode              = scatter_reflect,
//         backscatter_modifier backscatter       = backscatter_none,
//         uniform string       handle            = ""
//     )
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void thin_film_microfacet_beckmann_vcavities_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_beckmann_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BECKMANN_VC_MULTISCATTER);

    microfacet_sample(
        ph, fresnel_function, data, state, inherited_normal, tangent_u,
        saturate(tint), saturate(multiscatter_tint), mode, backscatter, handle,
        MICROFACET_BECKMANN_VCAVITIES_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void thin_film_microfacet_beckmann_vcavities_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_beckmann_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BECKMANN_VC_MULTISCATTER);

    const float3_float contrib = microfacet_evaluate(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_BECKMANN_VCAVITIES_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        (saturate(multiscatter_tint) * inherited_weight) * contrib.y,
        (saturate(tint) * inherited_weight) * contrib.x);
}


BSDF_API void thin_film_microfacet_beckmann_vcavities_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_beckmann_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BECKMANN_VC_MULTISCATTER);

    microfacet_pdf(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_BECKMANN_VCAVITIES_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void thin_film_microfacet_beckmann_vcavities_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    if (is_allowed_scatter_mode(data, mode)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, roughness_u, roughness_v, handle);
    }
}


/////////////////////////////////////////////////////////////////////
// bsdf microfacet_ggx_vcavities_bsdf(
//     float                roughness_u,
//     float                roughness_v       = roughness_u,
//     color                tint              = color(1.0),
//     color                multiscatter_tint = color(0.0),
//     float3               tangent_u         = state->texture_tangent_u(0),
//     scatter_mode         mode              = scatter_reflect,
//     backscatter_modifier backscatter       = backscatter_none,
//     uniform string       handle            = ""
// )
/////////////////////////////////////////////////////////////////////

class Distribution_ggx_vcavities : public Vcavities_masking {
public:
    BSDF_INLINE Distribution_ggx_vcavities(const float roughness_u, const float roughness_v) {
        m_inv_roughness = make_float2(
            1.0f / clamp_roughness(roughness_u), 1.0f / clamp_roughness(roughness_v));
    }

    BSDF_INLINE float3 sample(float4 &xi, const float3 &k) const {
        return flip(hvd_ggx_sample(make_float2(xi.x, xi.y), m_inv_roughness), k, xi.z);
    }

    BSDF_INLINE float eval(const float3 &h) const {
        return hvd_ggx_eval(m_inv_roughness, h.y, h.x, h.z);
    }

private:
    float2 m_inv_roughness;
};

BSDF_API void microfacet_ggx_vcavities_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_ggx_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_GGX_VC_MULTISCATTER);

    microfacet_sample(
        ph, fresnel_function,data, state, inherited_normal, tangent_u,
        saturate(tint), saturate(multiscatter_tint), mode, backscatter, handle,
        MICROFACET_GGX_VCAVITIES_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void microfacet_ggx_vcavities_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_ggx_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_GGX_VC_MULTISCATTER);

    const float3_float contrib = microfacet_evaluate(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_GGX_VCAVITIES_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        (saturate(multiscatter_tint) * inherited_weight) * contrib.y,
        (saturate(tint) * inherited_weight) * contrib.x);
}


BSDF_API void microfacet_ggx_vcavities_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_ggx_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_GGX_VC_MULTISCATTER);

    microfacet_pdf(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_GGX_VCAVITIES_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void microfacet_ggx_vcavities_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    if (is_allowed_scatter_mode(data, mode)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, roughness_u, roughness_v, handle);
    }
}

/////////////////////////////////////////////////////////////////////
// bsdf thin_film(
//     float coating_thickness,
//     color coating_ior,
//     bsdf base = microfacet_ggx_vcavities_bsdf(
//         float                roughness_u,
//         float                roughness_v       = roughness_u,
//         color                tint              = color(1.0),
//         color                multiscatter_tint = color(0.0),
//         float3               tangent_u         = state->texture_tangent_u(0),
//         scatter_mode         mode              = scatter_reflect,
//         backscatter_modifier backscatter       = backscatter_none,
//         uniform string       handle            = ""
//     )
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void thin_film_microfacet_ggx_vcavities_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_ggx_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_GGX_VC_MULTISCATTER);

    microfacet_sample(
        ph, fresnel_function,data, state, inherited_normal, tangent_u,
        saturate(tint), saturate(multiscatter_tint), mode, backscatter, handle,
        MICROFACET_GGX_VCAVITIES_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void thin_film_microfacet_ggx_vcavities_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_ggx_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_GGX_VC_MULTISCATTER);

    const float3_float contrib = microfacet_evaluate(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_GGX_VCAVITIES_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        (saturate(multiscatter_tint) * inherited_weight) * contrib.y,
        (saturate(tint) * inherited_weight) * contrib.x);
}


BSDF_API void thin_film_microfacet_ggx_vcavities_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_ggx_vcavities ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_GGX_VC_MULTISCATTER);

    microfacet_pdf(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_GGX_VCAVITIES_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void thin_film_microfacet_ggx_vcavities_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    if (is_allowed_scatter_mode(data, mode)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, roughness_u, roughness_v, handle);
    }
}

/////////////////////////////////////////////////////////////////////
// bsdf microfacet_beckmann_smith_bsdf(
//     float                roughness_u,
//     float                roughness_v       = roughness_u,
//     color                tint              = color(1.0),
//     color                multiscatter_tint = color(0.0),
//     float3               tangent_u         = state->texture_tangent_u(0),
//     scatter_mode         mode              = scatter_reflect,
//     backscatter_modifier backscatter       = backscatter_none,
//     uniform string       handle            = ""
// )
/////////////////////////////////////////////////////////////////////


class Distribution_beckmann_smith {
public:
    BSDF_INLINE Distribution_beckmann_smith(const float roughness_u, const float roughness_v) {
        m_roughness = make_float2(clamp_roughness(roughness_u), clamp_roughness(roughness_v));
    }

    BSDF_INLINE float3 sample(const float4 &xi, const float3 &k) const {
        return hvd_beckmann_sample_vndf(k, m_roughness, make_float2(xi.x, xi.y));
    }

    BSDF_INLINE float shadow_mask(
        float &G1, float &G2,
        const float nh,
        const float3 &k1, const float k1h,
        const float3 &k2, const float k2h,
        const bool refraction) const {
        G1 = microfacet_mask_smith_beckmann(m_roughness.x, m_roughness.y, k1);
        G2 = microfacet_mask_smith_beckmann(m_roughness.x, m_roughness.y, k2);
        return G1 * G2;
    }


    BSDF_INLINE float eval(const float3 &h) const {
        return hvd_beckmann_eval(
            make_float2(1.0f / m_roughness.x, 1.0f / m_roughness.y), h.y, h.x, h.z);
    }

private:
    float2 m_roughness;
};

BSDF_API void microfacet_beckmann_smith_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_beckmann_smith ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BECKMANN_SMITH_MULTISCATTER);

    microfacet_sample(
        ph, fresnel_function, data, state, inherited_normal, tangent_u,
        saturate(tint), saturate(multiscatter_tint), mode, backscatter, handle,
        MICROFACET_BECKMANN_SMITH_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void microfacet_beckmann_smith_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_beckmann_smith ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BECKMANN_SMITH_MULTISCATTER);

    const float3_float contrib = microfacet_evaluate(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_BECKMANN_SMITH_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        (saturate(multiscatter_tint) * inherited_weight) * contrib.y,
        (saturate(tint) * inherited_weight) * contrib.x);
}


BSDF_API void microfacet_beckmann_smith_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_beckmann_smith ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BECKMANN_SMITH_MULTISCATTER);

    microfacet_pdf(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_BECKMANN_SMITH_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void microfacet_beckmann_smith_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    if (is_allowed_scatter_mode(data, mode)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, roughness_u, roughness_v, handle);
    }
}

/////////////////////////////////////////////////////////////////////
// bsdf thin_film(
//     float coating_thickness,
//     color coating_ior,
//     bsdf microfacet_beckmann_smith_bsdf(
//         float                roughness_u,
//         float                roughness_v       = roughness_u,
//         color                tint              = color(1.0),
//         color                multiscatter_tint = color(0.0),
//         float3               tangent_u         = state->texture_tangent_u(0),
//         scatter_mode         mode              = scatter_reflect,
//         backscatter_modifier backscatter       = backscatter_none,
//         uniform string       handle            = ""
//     )
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void thin_film_microfacet_beckmann_smith_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_beckmann_smith ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BECKMANN_SMITH_MULTISCATTER);

    microfacet_sample(
        ph, fresnel_function, data, state, inherited_normal, tangent_u,
        saturate(tint), saturate(multiscatter_tint), mode, backscatter, handle,
        MICROFACET_BECKMANN_SMITH_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void thin_film_microfacet_beckmann_smith_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_beckmann_smith ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BECKMANN_SMITH_MULTISCATTER);

    const float3_float contrib = microfacet_evaluate(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_BECKMANN_SMITH_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        (saturate(multiscatter_tint) * inherited_weight) * contrib.y,
        (saturate(tint) * inherited_weight) * contrib.x);
}


BSDF_API void thin_film_microfacet_beckmann_smith_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_beckmann_smith ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_BECKMANN_SMITH_MULTISCATTER);

    microfacet_pdf(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_BECKMANN_SMITH_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void thin_film_microfacet_beckmann_smith_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    if (is_allowed_scatter_mode(data, mode)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, roughness_u, roughness_v, handle);
    }
}

/////////////////////////////////////////////////////////////////////
// bsdf microfacet_ggx_smith_bsdf(
//     float                roughness_u,
//     float                roughness_v       = roughness_u,
//     color                tint              = color(1.0),
//     color                multiscatter_tint = color(0.0),
//     float3               tangent_u         = state->texture_tangent_u(0),
//     scatter_mode         mode              = scatter_reflect,
//     backscatter_modifier backscatter       = backscatter_none,
//     uniform string       handle            = ""
// )
/////////////////////////////////////////////////////////////////////


class Distribution_ggx_smith {
public:
    BSDF_INLINE Distribution_ggx_smith(const float roughness_u, const float roughness_v) {
        m_roughness = make_float2(clamp_roughness(roughness_u), clamp_roughness(roughness_v));
    }

    BSDF_INLINE float3 sample(const float4 &xi, const float3 &k) const {
        return hvd_ggx_sample_vndf(k, m_roughness, make_float2(xi.x, xi.y));
    }

    BSDF_INLINE float shadow_mask(
        float &G1, float &G2,
        const float nh,
        const float3 &k1, const float k1h,
        const float3 &k2, const float k2h,
        const bool refraction) const {
        G1 = microfacet_mask_smith_ggx(m_roughness.x, m_roughness.y, k1);
        G2 = microfacet_mask_smith_ggx(m_roughness.x, m_roughness.y, k2);
        return G1 * G2;
    }

    BSDF_INLINE float eval(const float3 &h) const {
        return hvd_ggx_eval(make_float2(1.0f / m_roughness.x, 1.0f / m_roughness.y), h.y, h.x, h.z);
    }


private:
    float2 m_roughness;
};


BSDF_API void microfacet_ggx_smith_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_ggx_smith ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_GGX_SMITH_MULTISCATTER);

    microfacet_sample(
        ph, fresnel_function, data, state, inherited_normal, tangent_u,
        saturate(tint), saturate(multiscatter_tint), mode, backscatter, handle,
        MICROFACET_GGX_SMITH_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void microfacet_ggx_smith_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_ggx_smith ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_GGX_SMITH_MULTISCATTER);

    const float3_float contrib = microfacet_evaluate(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_GGX_SMITH_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        (saturate(multiscatter_tint) * inherited_weight) * contrib.y,
        (saturate(tint) * inherited_weight) * contrib.x);
}


BSDF_API void microfacet_ggx_smith_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_ggx_smith ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_default fresnel_function;

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_GGX_SMITH_MULTISCATTER);

    microfacet_pdf(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_GGX_SMITH_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void microfacet_ggx_smith_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle)
{
    if (is_allowed_scatter_mode(data, mode)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, roughness_u, roughness_v, handle);
    }
}

/////////////////////////////////////////////////////////////////////
// bsdf thin_film(
//     float coating_thickness,
//     color coating_ior,
//     bsdf base = microfacet_ggx_smith_bsdf(
//         float                roughness_u,
//         float                roughness_v       = roughness_u,
//         color                tint              = color(1.0),
//         color                multiscatter_tint = color(0.0),
//         float3               tangent_u         = state->texture_tangent_u(0),
//         scatter_mode         mode              = scatter_reflect,
//         backscatter_modifier backscatter       = backscatter_none,
//         uniform string       handle            = ""
//     )
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void thin_film_microfacet_ggx_smith_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_ggx_smith ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_GGX_SMITH_MULTISCATTER);

    microfacet_sample(
        ph, fresnel_function, data, state, inherited_normal, tangent_u,
        saturate(tint), saturate(multiscatter_tint), mode, backscatter, handle,
        MICROFACET_GGX_SMITH_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void thin_film_microfacet_ggx_smith_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_ggx_smith ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_GGX_SMITH_MULTISCATTER);

    const float3_float contrib = microfacet_evaluate(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_GGX_SMITH_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        (saturate(multiscatter_tint) * inherited_weight) * contrib.y,
        (saturate(tint) * inherited_weight) * contrib.x);
}


BSDF_API void thin_film_microfacet_ggx_smith_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    const Distribution_ggx_smith ph(adapted_roughness.x, adapted_roughness.y);
    const Fresnel_function_coated fresnel_function(state, coating_thickness, coating_ior);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_GGX_SMITH_MULTISCATTER);

    microfacet_pdf(
        ph, fresnel_function, data, state, inherited_normal, tangent_u, mode, backscatter,
        MICROFACET_GGX_SMITH_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        multiscatter_texture_id);
}

BSDF_API void thin_film_microfacet_ggx_smith_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const scatter_mode mode,
    const backscatter_modifier backscatter,
    const int handle,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    if (is_allowed_scatter_mode(data, mode)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, roughness_u, roughness_v, handle);
    }
}


/////////////////////////////////////////////////////////////////////
// bsdf ward_geisler_moroder_bsdf(
//     float           roughness_u,
//     float           roughness_v       = roughness_u,
//     color           tint              = color(1.0),
//     color           multiscatter_tint = color(0.0),
//     float3          tangent_u         = state::texture_tangent_u(0),
//     uniform string  handle            = ""
// )
/////////////////////////////////////////////////////////////////////

// "A New Ward BRDF Model with Bounded Albedo" by David Geisler-Moroder and Arne Duer

BSDF_INLINE void ward_geisler_moroder_sample(
    BSDF_sample_data *data,
    State *state,
    const Geometry &g,
    const float roughness_u,
    const float roughness_v,
    const int handle,
    float &nk1)
{
    const float2 inv_roughness = make_float2(
        1.0f / clamp_roughness(roughness_u), 1.0f / clamp_roughness(roughness_v));

    // importance sampling uses an (unpublished) trick somewhat similar to Heitz' technique for
    // v-cavities masking (it also considers both the sampled half vector and its flipped variant):
    //
    // - the straightforward way of sampling a half vector may yield weights w = brdf / pdf both
    //   greater than 1 and smaller than 1.
    // - if w < 1 we have "weight to spare" and just use the flipped half vector with probability
    //   q = 1 - w
    // - with that, if w would happen to be > 1 on the flipped side, we increase the pdf of sampling
    //   there, decreasing the weight
    // - in fact, using this trick all weights are guaranteed to be <= 1 for the
    //   Ward-Geisler-Moroder BRDF
    // - using the flipped half vector is possible if the half vector distribution is symmetric with
    //   respect to flipping along the normal (which is the case for the anisotropic Beckmann,
    //   Phong, and GGX distributions)

    // sample half vector
    float3 h0 = hvd_beckmann_sample(make_float2(data->xi.x, data->xi.y), inv_roughness);

    nk1 = math::abs(math::dot(data->k1, g.n.shading_normal));
    const float xk1 = math::dot(data->k1, g.x_axis);
    const float zk1 = math::dot(data->k1, g.z_axis);

    // compute weight for flipped and non-flipped variant
    const float a = nk1 * h0.y;
    const float b = xk1 * h0.x + zk1 * h0.z;
          float kh   = a + b;
    const float kh_f = a - b;
          float w   = (kh   > 0.0f) ? math::max(2.0f - nk1 / (h0.y * kh  ), 0.0f) : 0.0f;
    const float w_f = (kh_f > 0.0f) ? math::max(2.0f - nk1 / (h0.y * kh_f), 0.0f) : 0.0f;

    // probabilities of not flipping each variant
    const float q   = math::min(w  , 1.0f);
    const float q_f = math::min(w_f, 1.0f);

    // actual probability of getting the used half vector both flipped and not flipped
    float prob_total;
    if (data->xi.z >= q) { // flip?
        h0.x = -h0.x;
        h0.z = -h0.z;
        kh = kh_f;
        w = w_f;

        data->xi.z = saturate_below_one((data->xi.z - q) / (1.0f - q));
        prob_total = q_f + (1.0f - q);
    } else {
        data->xi.z /= q;
        prob_total = q + (1.0f - q_f);
    }


    const float3 h = g.x_axis * h0.x + g.n.shading_normal * h0.y + g.z_axis * h0.z;
    data->k2 = h * (kh + kh) - data->k1;

    const float nk2 = math::dot(data->k2, g.n.shading_normal);
    if (nk2 <= 0.0f || math::dot(data->k2, g.n.geometry_normal) <= 0.0f) {
        absorb(data);
        return;
    }

    // compute final weight and pdf
    data->bsdf_over_pdf = make<color_sample>(w / prob_total);
    if (BSDF::calc_pdf_in_sample())
        data->pdf = make_pdf_sample(
            hvd_beckmann_eval(inv_roughness, h0.y, h0.x, h0.z) * 0.25f / kh * prob_total);

    data->event_type = BSDF_EVENT_GLOSSY_REFLECTION;
    data->handle = handle;
}

template <typename Data>
BSDF_INLINE float ward_geisler_moroder_shared_eval(
    Data *data,
    State *state,
    const Geometry &g,
    const float roughness_u,
    const float roughness_v,
    float &nk1,
    float &nk2)
{
    nk1 = math::dot(data->k1, g.n.shading_normal);
    nk2 = math::dot(data->k2, g.n.shading_normal);
    if (nk2 <= 0.0f) {
        absorb(data);
        return 0.0f;
    }

    const float2 inv_roughness = make_float2(
        1.0f / clamp_roughness(roughness_u), 1.0f / clamp_roughness(roughness_v));

    const float3 h = math::normalize(data->k1 + data->k2);
    const float3 h0 = make_float3(
        math::dot(g.x_axis, h),
        math::dot(g.n.shading_normal, h),
        math::dot(g.z_axis, h));


    // compute flipping probabilities for pdf
    const float xk1 = math::dot(g.x_axis, data->k1);
    const float zk1 = math::dot(g.z_axis, data->k1);
    const float kh   = h0.y * nk1 + h0.x * xk1 + h0.z * zk1;
    const float kh_f = h0.y * nk1 - h0.x * xk1 - h0.z * zk1;
    const float q   = math::saturate(2.0f - nk1 / (h0.y * kh));
    const float q_f = math::saturate(2.0f - nk1 / (h0.y * kh_f));


    const float ph = hvd_beckmann_eval(inv_roughness, h0.y, h0.x, h0.z) * 0.25f / kh;
    data->pdf = make_pdf_sample(ph * (q + (1.0f - q_f)));

    return ph * nk2 / (kh * h0.y);
}

BSDF_API void ward_geisler_moroder_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const int handle)
{
    Geometry g;
    if (!is_allowed_reflect(data) || !get_geometry(g, inherited_normal, tangent_u, data->k1, state))
    {
        absorb(data);
        return;
    }

    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    // sample the single scattering (glossy) bsdf
    float nk1;
    ward_geisler_moroder_sample(
        data, state, g, adapted_roughness.x, adapted_roughness.y, handle, nk1);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_WARD_GEISLER_MORODER_MULTISCATTER);

    if (multiscatter_texture_id == 0) {
        data->bsdf_over_pdf *= tint;
        return;
    }

    // sample, in case the multi-scattering part is sampled, k2 will change and rho1 will be > 0
    const float rho1 = multiscatter::sample(
        state, WARD_GEISLER_MORODER_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        nk1, -1.0f, multiscatter_texture_id, data, g, tint, multiscatter_tint, scatter_reflect);

    // recompute glossy pdf for new direction
    if (BSDF::calc_pdf_in_sample() && rho1 > 0.0f)
    {
        BSDF_pdf_data pdf_data = to_pdf_data(data);
        float nk2;
        ward_geisler_moroder_shared_eval(
            &pdf_data, state, g, adapted_roughness.x, adapted_roughness.y, nk1, nk2);

        // incorporate multi-scatter part to pdf for the new k2
        multiscatter::sample_update_single_scatter_probability(data, pdf_data.pdf, rho1, nk2);
    }
}


BSDF_API void ward_geisler_moroder_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const int handle)
{
    Geometry g;
    if (!is_allowed_reflect(data) || !get_geometry(g, inherited_normal, tangent_u, data->k1, state))
    {
        absorb(data);
        return;
    }

    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    float nk1, nk2;
    const float glossy_contrib = ward_geisler_moroder_shared_eval(
        data, state, g, adapted_roughness.x, adapted_roughness.y, nk1, nk2);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_WARD_GEISLER_MORODER_MULTISCATTER);

    float2 multiscatter_contrib;
    if (multiscatter_texture_id == 0)
    {
        multiscatter_contrib = make<float2>(0.0f);
    }
    else
    {
        multiscatter_contrib = multiscatter::evaluate(
            state, WARD_GEISLER_MORODER_BSDF,
            adapted_roughness.x, adapted_roughness.y,
            nk1, nk2, -1.0f, multiscatter_texture_id);
        data->pdf *= multiscatter_contrib.x; // * rho1
        if (math::dot(g.n.geometry_normal, data->k2) >= 0.0f)
        {
            data->pdf += make_pdf_sample((1.0f - multiscatter_contrib.x) * (float)(1.0 / M_PI));
        }
        else
            multiscatter_contrib.y = 0.0f; // backside eval
    }

    add_elemental_bsdf_evaluate_contribution(
        data, handle,
        multiscatter_contrib.y * saturate(multiscatter_tint) * inherited_weight,
        glossy_contrib * saturate(tint) * inherited_weight);
}

BSDF_API void ward_geisler_moroder_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const int handle)
{
    Geometry g;
    if (!is_allowed_reflect(data) || !get_geometry(g, inherited_normal, tangent_u, data->k1, state))
    {
        absorb(data);
        return;
    }

    const float2 adapted_roughness = state->adapt_microfacet_roughness(
        make_float2(roughness_u, roughness_v));

    float nk1, nk2;
    ward_geisler_moroder_shared_eval(
        data, state, g, adapted_roughness.x, adapted_roughness.y, nk1, nk2);

    const unsigned int multiscatter_texture_id = (multiscatter_tint <= 0.0f) ? 0 :
        state->get_bsdf_data_texture_id(BDK_WARD_GEISLER_MORODER_MULTISCATTER);

    if (multiscatter_texture_id == 0)
        return;

    data->pdf = multiscatter::pdf(
        data->pdf,
        state, WARD_GEISLER_MORODER_BSDF,
        adapted_roughness.x, adapted_roughness.y,
        nk1, nk2, -1.0f, multiscatter_texture_id);
}

BSDF_API void ward_geisler_moroder_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness_u,
    const float roughness_v,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const float3 &tangent_u,
    const int handle)
{
    if (is_allowed_reflect(data)) {
        elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight,
            make<color_sample>(0.0f), tint, roughness_u, roughness_v, handle);
    }
}

/////////////////////////////////////////////////////////////////////
// bsdf measured_bsdf(
//     bsdf_measurement measurement,
//     float            multiplier = 1.0f,
//     scatter_mode     mode       = scatter_reflect,
//     uniform string   handle     = ""
// )
/////////////////////////////////////////////////////////////////////

BSDF_INLINE void measured_sample(
    BSDF_sample_data *data,
    State *state,
    const Geometry &g,
    const unsigned measurement_id,
    const float multiplier,
    const scatter_mode mode,
    const int handle)
{
    // world to local (assuming an orthonormal base)
    const float3 outgoing = math::normalize(make_float3(
        math::dot(data->k1, g.x_axis),
        math::dot(data->k1, g.n.shading_normal),
        math::dot(data->k1, g.z_axis)));

    // local Cartesian to polar
    const float2 outgoing_polar = make_float2(
        math::acos(outgoing.y),
        math::atan2(outgoing.z, outgoing.x));


    // x - albedo reflectance for outgoing_polar (maximum in case of color channels)
    // y - albedo reflectance for globally over all directions (maximum in case of color channels)
    // z - albedo transmittance for outgoing_polar (maximum in case of color channels)
    // w - albedo transmittance for globally over all directions (maximum in case of color channels)
    float4 max_albedos = state->bsdf_measurement_albedos(measurement_id, outgoing_polar);

    // disable the not selected parts
    if (mode == scatter_mode::scatter_reflect || !is_allowed_transmit(data)) max_albedos.z = 0.0f;
    if (mode == scatter_mode::scatter_transmit || !is_allowed_reflect(data)) max_albedos.x = 0.0f;

    // scale based on the global albedo
    float scale = math::max(0.0f, multiplier);
    if (mode == scatter_mode::scatter_reflect || mode == scatter_mode::scatter_reflect_transmit)
        scale = math::min(scale, 1.0f / max_albedos.y);
    if (mode == scatter_mode::scatter_transmit || mode == scatter_mode::scatter_reflect_transmit)
        scale = math::min(scale, 1.0f / max_albedos.w);

    const float sum = max_albedos.x + max_albedos.z;
    if (sum == 0.0f || scale == 0.0f) {
        absorb(data);
        return;
    }

    Mbsdf_part selected_part;
    float prob = max_albedos.x / sum;
    if (data->xi.z < prob) {
        data->event_type = BSDF_EVENT_GLOSSY_REFLECTION;
        selected_part = Mbsdf_part::mbsdf_data_reflection;
        data->xi.z /= prob;
    } else {
        data->event_type = BSDF_EVENT_GLOSSY_TRANSMISSION;
        selected_part = Mbsdf_part::mbsdf_data_transmission;
        data->xi.z = saturate_below_one((data->xi.z - prob) / (1.0f - prob));
        prob = (1.0f - prob);
    }

    // sample incoming direction
    const float3 incoming_polar_pdf = state->bsdf_measurement_sample(
        measurement_id,
        outgoing_polar,
        xyz(data->xi),
        selected_part);

    const float sign = ((data->event_type == BSDF_EVENT_GLOSSY_TRANSMISSION) ? -1.0f : 1.0f);

    // transform to world
    float2 incoming_polar_sin, incoming_polar_cos;
    math::sincos(make<float2>(incoming_polar_pdf.x, incoming_polar_pdf.y),
                 &incoming_polar_sin,
                 &incoming_polar_cos);
    data->k2 = math::normalize(
        g.x_axis            * incoming_polar_sin.x * incoming_polar_cos.y   +
        sign * g.n.shading_normal  * incoming_polar_cos.x                   +
        g.z_axis            * incoming_polar_sin.x * incoming_polar_sin.y);

    // check for valid a result and sampling beneath the surface
    if (incoming_polar_pdf.x < 0.0f ||
        incoming_polar_cos.x <= 0.0f || math::dot(data->k2, g.n.geometry_normal) * sign <= 0.0f)
    {
        absorb(data);
        return;
    }

    float pdf = incoming_polar_pdf.z * prob;

    float3 bsdf_eval = state->bsdf_measurement_evaluate(
        measurement_id,
        make<float2>(incoming_polar_pdf.x, incoming_polar_pdf.y),
        outgoing_polar,
        selected_part);

    data->bsdf_over_pdf = make_spectral_sample_factor(state, bsdf_eval) *
        (scale * incoming_polar_cos.x / pdf);

    if (BSDF::calc_pdf_in_sample())
        data->pdf = make_pdf_sample(pdf);
    data->handle = handle;
}

BSDF_API void measured_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const unsigned measurement_id,
    const float multiplier,
    const scatter_mode mode,
    const int handle)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        absorb(data);
        return;
    }
    measured_sample(data, state, g, measurement_id, multiplier, mode, handle);
}


template<typename BSDF_x_data>
BSDF_INLINE bool measured_compute_polar(
    BSDF_x_data *data,
    State *state,
    const Normals &n,
    const scatter_mode mode,
    float3& out_incoming,
    float2& out_incoming_polar,
    float2& out_outgoing_polar,
    bool& out_backside_eval)
{
    // local (tangent) space
    float3 x_axis, z_axis;
    float3 y_axis = n.shading_normal;

    // BTDF or BRDF eval?
    out_backside_eval = math::dot(data->k2, n.geometry_normal) < 0.0f;

    if (!get_bumped_basis(x_axis, z_axis, state->texture_tangent_u(0), y_axis)) {
        absorb(data);
        return false;
    }

    // nothing to evaluate for given directions?
    if ((out_backside_eval && (mode == scatter_reflect)) ||
        (!out_backside_eval && (mode == scatter_transmit)))
    {
        absorb(data);
        return false;
    }

    // world to local (assuming an orthonormal base)
    // for transmission the incoming direction is mirrored to the upper hemisphere (like in measured_sample),
    // such that directions on the wrong side of the shading normal are filtered below
    const float sign = out_backside_eval ? -1.0f : 1.0f;
    out_incoming = math::normalize(
        make_float3(
        math::dot(data->k2, x_axis),
        sign * math::dot(data->k2, y_axis),
        math::dot(data->k2, z_axis)));

    const float3 outgoing = math::normalize(
        make_float3(
        math::dot(data->k1, x_axis),
        math::dot(data->k1, y_axis),
        math::dot(data->k1, z_axis)));

    // filter rays below the (shading) surface
    if (out_incoming.y < 0.0f || outgoing.y < 0.0f)
    {
        absorb(data);
        return false;
    }

    // local Cartesian to polar
    out_incoming_polar = make_float2(
        math::acos(out_incoming.y),
        math::atan2(out_incoming.z, out_incoming.x));

    out_outgoing_polar = make_float2(
        math::acos(outgoing.y),
        math::atan2(outgoing.z, outgoing.x));

    return true;
}


BSDF_INLINE void measured_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const Normals &n,
    const color_sample &inherited_weight,
    const unsigned measurement_id,
    const float multiplier,
    const scatter_mode mode,
    const int handle)
{
    float3 incoming;
    float2 incoming_polar;
    float2 outgoing_polar;
    bool backside_eval;
    if (!measured_compute_polar(
        data, state, n, mode, incoming, incoming_polar, outgoing_polar, backside_eval))
            return;

    // x - albedo reflectance for outgoing_polar (maximum in case of color channels)
    // y - albedo reflectance for globally over all directions (maximum in case of color channels)
    // z - albedo transmittance for outgoing_polar (maximum in case of color channels)
    // w - albedo transmittance for globally over all directions (maximum in case of color channels)
    float4 max_albedos = state->bsdf_measurement_albedos(measurement_id, outgoing_polar);

    // disable the not selected parts
    if (mode == scatter_mode::scatter_reflect || !is_allowed_transmit(data)) max_albedos.z = 0.0f;
    if (mode == scatter_mode::scatter_transmit || !is_allowed_reflect(data)) max_albedos.x = 0.0f;

    const float sum = max_albedos.x + max_albedos.z;
    if (sum == 0.0f) {
        absorb(data);
        return;
    }

    Mbsdf_part selected_part;
    float prob = max_albedos.x / sum;
    if (backside_eval) {
        selected_part = Mbsdf_part::mbsdf_data_transmission;
        prob = (1.0f - prob);
    } else {
        selected_part = Mbsdf_part::mbsdf_data_reflection;
    }

    if (prob == 0.0f) {
        absorb(data);
        return;
    }

    // scale based on the global albedo
    float scale = math::max(0.0f, multiplier);
    if (mode == scatter_mode::scatter_reflect || mode == scatter_mode::scatter_reflect_transmit)
        scale = math::min(scale, 1.0f / max_albedos.y);
    if (mode == scatter_mode::scatter_transmit || mode == scatter_mode::scatter_reflect_transmit)
        scale = math::min(scale, 1.0f / max_albedos.w);

    data->pdf = make_pdf_sample(prob * state->bsdf_measurement_pdf(
        measurement_id,
        incoming_polar,
        outgoing_polar,
        selected_part));

    // assuming measured material is glossy
    float3 bsdf_eval = state->bsdf_measurement_evaluate(
        measurement_id,
        incoming_polar,
        outgoing_polar,
        selected_part);

    const color_sample bsdf_glossy = (scale * incoming.y) *
        make_spectral_sample_factor(state, bsdf_eval);

    add_elemental_bsdf_evaluate_contribution(
        data, handle, make<color_sample>(0.0f), bsdf_glossy * inherited_weight);
}

BSDF_API void measured_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const unsigned measurement_id,
    const float multiplier,
    const scatter_mode mode,
    const int handle)
{
    Normals n;
    get_oriented_normals(
        n.shading_normal, n.geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    measured_evaluate(data, state, n, inherited_weight, measurement_id, multiplier, mode, handle);
}

template <typename BSDF_x_data>
BSDF_INLINE void measured_pdf(
    BSDF_x_data *data,
    State *state,
    const Normals &n,
    const unsigned measurement_id,
    const scatter_mode mode)
{
    float3 incoming;
    float2 incoming_polar;
    float2 outgoing_polar;
    bool backside_eval;
    if (!measured_compute_polar(
        data, state, n, mode, incoming, incoming_polar, outgoing_polar, backside_eval))
            return;

    // x - albedo reflectance for outgoing_polar (maximum in case of color channels)
    // y - albedo reflectance for globally over all directions (maximum in case of color channels)
    // z - albedo transmittance for outgoing_polar (maximum in case of color channels)
    // w - albedo transmittance for globally over all directions (maximum in case of color channels)
    float4 max_albedos = state->bsdf_measurement_albedos(measurement_id, outgoing_polar);

    // disable the not selected parts
    if (mode == scatter_mode::scatter_reflect || !is_allowed_transmit(data)) max_albedos.z = 0.0f;
    if (mode == scatter_mode::scatter_transmit || !is_allowed_reflect(data)) max_albedos.x = 0.0f;

    const float sum = max_albedos.x + max_albedos.z;
    if (sum == 0.0f) {
        absorb(data);
        return;
    }

    Mbsdf_part selected_part;
    float prob = max_albedos.x / sum;
    if (backside_eval) {
        selected_part = Mbsdf_part::mbsdf_data_transmission;
        prob = (1.0f - prob);
    } else {
        selected_part = Mbsdf_part::mbsdf_data_reflection;
    }

    if (prob == 0.0f) {
        absorb(data);
        return;
    }

    data->pdf = make_pdf_sample(prob * state->bsdf_measurement_pdf(
        measurement_id,
        incoming_polar,
        outgoing_polar,
        selected_part));
}


BSDF_API void measured_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const unsigned measurement_id,
    const float multiplier,
    const scatter_mode mode,
    const int handle)
{
    Normals n;
    get_oriented_normals(
        n.shading_normal, n.geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    measured_pdf(data, state, n, measurement_id, mode);
}


BSDF_API void measured_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const unsigned measurement_id,
    const float multiplier,
    const scatter_mode mode,
    const int handle)
{
    Normals n;
    get_oriented_normals(
        n.shading_normal, n.geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    // local (tangent) space
    float3 x_axis, z_axis;
    float3 y_axis = n.shading_normal;
    if (!get_bumped_basis(x_axis, z_axis, state->texture_tangent_u(0), y_axis)) {
        absorb(data);
        return;
    }

    // world to local (assuming an orthonormal base)
    const float3 outgoing = math::normalize(
        make_float3(
        math::dot(data->k1, x_axis),
        math::dot(data->k1, y_axis),
        math::dot(data->k1, z_axis)));

    // local Cartesian to polar
    const float2 outgoing_polar = make_float2(
        math::acos(outgoing.y),
        math::atan2(outgoing.z, outgoing.x));

    // filter rays below the surface
    if (outgoing.y < 0.0f)
    {
        absorb(data);
        return;
    }

    // x - albedo reflectance for outgoing_polar (maximum in case of color channels)
    // y - albedo reflectance for globally over all directions (maximum in case of color channels)
    // z - albedo transmittance for outgoing_polar (maximum in case of color channels)
    // w - albedo transmittance for globally over all directions (maximum in case of color channels)
    float4 max_albedos = state->bsdf_measurement_albedos(measurement_id, outgoing_polar);

    // disable the not selected parts
    if (mode == scatter_mode::scatter_reflect || !is_allowed_transmit(data)) max_albedos.z = 0.0f;
    if (mode == scatter_mode::scatter_transmit || !is_allowed_reflect(data)) max_albedos.x = 0.0f;

    const float sum = max_albedos.x + max_albedos.z;
    if (sum == 0.0f) {
        absorb(data);
        return;
    }

    float w_refl = max_albedos.x / sum;
    float w_trans = 1.0f - w_refl;

    // scale based on the global albedo
    float scale = math::max(0.0f, multiplier);
    w_refl *= math::min(scale, 1.0f / max_albedos.y);
    w_trans *= math::min(scale, 1.0f / max_albedos.w);

    // TODO:
    // - evaluate to color RGB albedo
    // - split diffuse and glossy albedo
    // - fit roughness
    add_elemental_bsdf_auxiliary_contribution(
        data,
        handle,
        inherited_weight,
        make<color_sample>(0.0f),  // diffuse albedo, we can't tell, so better glossy
        make<color_sample>(w_refl * max_albedos.x + w_trans * max_albedos.w),  // glossy albedo
        n.shading_normal,
        0.0f,   // unknown
        0.0f);  // unknown
}

/////////////////////////////////////////////////////////////////////
// bsdf microflake_sheen_bsdf(
//     float            roughness,
//     color            tint              = color(1),
//     color            multiscatter_tint = color(0),
//     bsdf             multiscatter      = diffuse_reflection_bsdf(),
//     uniform string   handle            = ""
// )
/////////////////////////////////////////////////////////////////////

// lookup matrix coefficients from data table
BSDF_INLINE float3 get_sheen_ltc_data(State *state, const float nk1, const float alpha)
{
    const unsigned int tex_idx = state->get_bsdf_data_texture_id(BDK_MICROFLAKE_SHEEN_GENERAL);

    const float2 clamp = make<float2>(0.0f, 1.0f);
    return state->tex_lookup_float3_3d(tex_idx, make<float3>(nk1, alpha, 0.0), 0, 0, 0, clamp, clamp, clamp, 0.0f);
}

// helper to compute pdf
BSDF_INLINE float sheen_ltc_pdf(
    const float3 &ab_inv_c,
    const float3 &k)
{
    // M^-1 * k
    const float3 k_o = make_float3(
        ab_inv_c.x * k.x + ab_inv_c.y * k.z,
        ab_inv_c.x * k.y,
        k.z);
    const float ll = math::dot(k_o, k_o);

    // l^3 from jacobian, l for normalization of k_o
    return k.z * ab_inv_c.x * ab_inv_c.x / (ll * ll * (float)M_PI);
}

// create a orthonormal basis (t_x, t_y, shading_normal) where t_x is aligned with k,
// i.e. dot(k, t_x) = sin(theta)
BSDF_INLINE void sheen_ltc_build_basis(
    float3 &t_x,
    float3 &t_y,
    const Geometry &g,
    const float nk,
    const float3 &k)
{
    if (nk < 0.9999f) {
        t_y = math::normalize(math::cross(g.n.shading_normal, k));
        t_x = math::cross(t_y, g.n.shading_normal);
    } else {
        t_x = g.x_axis;
        t_y = g.z_axis;
    }
}

BSDF_API void microflake_sheen_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const BSDF &multiscatter,
    const int handle)
{
    const bool has_sheen = is_allowed_reflect(data);
    const unsigned int multiscatter_texture_id =
        (multiscatter.is_black() ||
         !multiscatter.has_allowed_components(get_allowed_scatter_mode(data)) ||
         (multiscatter_tint <= 0.0f)) ? 0 :
        state->get_bsdf_data_texture_id(BDK_MICROFLAKE_SHEEN_MULTISCATTER);

    Geometry g;
    if ((!has_sheen && multiscatter_texture_id == 0) || !get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state))
    {
        absorb(data);
        return;
    }

    const float nk1 = math::dot(data->k1, g.n.shading_normal);

    float rho1;
    float3 coord;
    const float2 clamp = make<float2>(0.0f, 1.0f);
    if (multiscatter_texture_id) {
        coord = make<float3>(
            multiscatter::compute_lookup_coordinate_x(MICROFLAKE_SHEEN_BSDF, nk1),
            multiscatter::compute_lookup_coordinate_y(MICROFLAKE_SHEEN_BSDF, roughness, roughness),
            multiscatter::compute_lookup_coordinate_z(MICROFLAKE_SHEEN_BSDF, /*eta=*/-1.0f));

        rho1 = state->tex_lookup_float3_3d(
            multiscatter_texture_id, coord, 0, 0, 0, clamp, clamp, clamp, 0.0f).x;
    } else {
        rho1 = 1.0f;
    }

    float3 t_x, t_y;
    float3 ab_inv_c;
    if (has_sheen) {
        sheen_ltc_build_basis(t_x, t_y, g, nk1, data->k1);
        ab_inv_c = get_sheen_ltc_data(state, nk1, roughness);
    }

    if (has_sheen && (!multiscatter_texture_id || (data->xi.z < rho1))) {

        const float3 k2_o = cosine_hemisphere_sample(make_float2(data->xi.x, data->xi.y)); //!! y-up, so flipping y and z in code below (which assumes z for normal)

        const float a = 1.0f / ab_inv_c.x;
        float3 k2_local = make_float3(
            k2_o.x * a - k2_o.y * ab_inv_c.y * a,
            k2_o.z * a,
            k2_o.y);
        const float ll = math::dot(k2_local, k2_local);
        const float l = math::sqrt(ll);
        data->pdf = make_pdf_sample(
            k2_o.y * ll * l * ab_inv_c.x * ab_inv_c.x * (float)(1.0 / M_PI));

        k2_local /= l;

        data->k2 = t_x * k2_local.x + t_y * k2_local.y + g.n.shading_normal * k2_local.z;
        if (math::dot(data->k2, g.n.geometry_normal) <= 0.0f) {
            absorb(data);
            return;
        }

        data->bsdf_over_pdf = make<color_sample>(ab_inv_c.z);
        data->event_type = BSDF_EVENT_GLOSSY_REFLECTION;
        data->handle = handle;

        data->bsdf_over_pdf *= saturate(tint) / rho1;

        if (BSDF::calc_pdf_in_sample() && rho1 < 1.0f)
        {
            BSDF_pdf_data pdf_data = to_pdf_data(data);
            multiscatter.pdf(&pdf_data, state, inherited_normal);
            // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
            data->pdf = pdf_data.pdf + rho1 * (data->pdf - pdf_data.pdf);
        }
    } else {

        const float sheen_prob = has_sheen ? rho1 : 0.0f;

        if (has_sheen) {
            data->xi.z = saturate_below_one((data->xi.z - rho1) / (1.0f - rho1));
        }

        multiscatter.sample(data, state, inherited_normal);
        if (data->event_type == BSDF_EVENT_ABSORB)
            return;

        const float nk2 = math::abs(math::dot(g.n.shading_normal, data->k2));
        coord.x = multiscatter::compute_lookup_coordinate_x(MICROFLAKE_SHEEN_BSDF, nk2);
        const float rho2 = state->tex_lookup_float3_3d(
            multiscatter_texture_id, coord, 0, 0, 0, clamp, clamp, clamp, 0.0f).x;

        data->bsdf_over_pdf *=
            saturate(multiscatter_tint) * (1.0f - math::max(rho1, rho2)) / (1.0f - sheen_prob);

        if (BSDF::calc_pdf_in_sample() && sheen_prob > 0.0f) {
            const float3 k2_local = make_float3(math::dot(data->k2, t_x), math::dot(data->k2, t_y), nk2);
            const float pdf = sheen_ltc_pdf(ab_inv_c, k2_local);
            // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
            data->pdf = data->pdf + sheen_prob * (make_pdf_sample(pdf) - data->pdf);
        }

    }
}

BSDF_API void microflake_sheen_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const BSDF &multiscatter,
    const int handle)
{
    bool has_sheen = is_allowed_reflect(data);
    const unsigned int multiscatter_texture_id =
        (multiscatter.is_black() ||
         !multiscatter.has_allowed_components(get_allowed_scatter_mode(data)) ||
         (multiscatter_tint <= 0.0f)) ? 0 :
        state->get_bsdf_data_texture_id(BDK_MICROFLAKE_SHEEN_MULTISCATTER);

    Geometry g;
    if ((!has_sheen && multiscatter_texture_id == 0) || !get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state))
    {
        absorb(data);
        return;
    }

    const float nk2 = math::dot(data->k2, g.n.shading_normal);
    if (nk2 <= 0.0f || math::dot(data->k2, g.n.geometry_normal) <= 0.0f) {
        has_sheen = false;
        if (!multiscatter_texture_id || !multiscatter.has_allowed_components(DF_FLAGS_ALLOW_TRANSMIT)) {
            absorb(data);
            return;
        }
    }

    const float nk1 = math::dot(data->k1, g.n.shading_normal);

    float3 t_x, t_y;
    float sheen_brdf;
    if (has_sheen) {
        sheen_ltc_build_basis(t_x, t_y, g, nk1, data->k1);

        const float3 k2_local = make_float3(math::dot(data->k2, t_x), math::dot(data->k2, t_y), nk2);
        const float3 ab_inv_c = get_sheen_ltc_data(state, nk1, roughness);

        float sheen_pdf = sheen_ltc_pdf(ab_inv_c, k2_local);
        data->pdf = make_pdf_sample(sheen_pdf);
        sheen_brdf = sheen_pdf * ab_inv_c.z;

        add_elemental_bsdf_evaluate_contribution(
            data, handle,
            make<color_sample>(0.0f),
            sheen_brdf * saturate(tint) * inherited_weight);
    } else
        data->pdf = make_pdf_sample(0.0f);

    if (multiscatter_texture_id) {
        const float2 clamp = make<float2>(0.0f, 1.0f);
        float3 coord = make<float3>(
            multiscatter::compute_lookup_coordinate_x(MICROFLAKE_SHEEN_BSDF, nk1),
            multiscatter::compute_lookup_coordinate_y(MICROFLAKE_SHEEN_BSDF, roughness, roughness),
            multiscatter::compute_lookup_coordinate_z(MICROFLAKE_SHEEN_BSDF, /*eta=*/-1.0f));

        const float rho1 = state->tex_lookup_float3_3d(
            multiscatter_texture_id, coord, 0, 0, 0, clamp, clamp, clamp, 0.0f).x;
        coord.x = multiscatter::compute_lookup_coordinate_x(MICROFLAKE_SHEEN_BSDF, nk2);
        const float rho2 = state->tex_lookup_float3_3d(
            multiscatter_texture_id, coord, 0, 0, 0, clamp, clamp, clamp, 0.0f).x;

        const pdf_sample pdf = data->pdf;
        const color_sample weight =
            inherited_weight * saturate(multiscatter_tint) * (1.0f - math::max(rho1, rho2));
        multiscatter.evaluate(data, state, inherited_normal, weight);
        // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
        data->pdf = data->pdf + rho1 * (pdf - data->pdf);
    }
}

BSDF_API void microflake_sheen_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float roughness,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const BSDF &multiscatter,
    const int handle)
{
    bool has_sheen = is_allowed_reflect(data);
    const unsigned int multiscatter_texture_id =
        (multiscatter.is_black() ||
         !multiscatter.has_allowed_components(get_allowed_scatter_mode(data)) ||
         (multiscatter_tint <= 0.0f)) ? 0 :
        state->get_bsdf_data_texture_id(BDK_MICROFLAKE_SHEEN_MULTISCATTER);

    Geometry g;
    if ((!has_sheen && multiscatter_texture_id == 0) || !get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state))
    {
        absorb(data);
        return;
    }

    const float nk2 = math::dot(data->k2, g.n.shading_normal);
    if (nk2 <= 0.0f || math::dot(data->k2, g.n.geometry_normal) <= 0.0f) {
        has_sheen = false;
        if (!multiscatter_texture_id || !multiscatter.has_allowed_components(DF_FLAGS_ALLOW_TRANSMIT)) {
            absorb(data);
            return;
        }
    }

    const float nk1 = math::dot(data->k1, g.n.shading_normal);

    float3 t_x, t_y;
    if (has_sheen) {
        sheen_ltc_build_basis(t_x, t_y, g, nk1, data->k1);

        const float3 k2_local = make_float3(math::dot(data->k2, t_x), math::dot(data->k2, t_y), nk2);
        const float3 ab_inv_c = get_sheen_ltc_data(state, nk1, roughness);

        data->pdf = make_pdf_sample(sheen_ltc_pdf(ab_inv_c, k2_local));
    } else
        data->pdf = make_pdf_sample(0.0f);

    if (multiscatter_texture_id) {
        const float2 clamp = make<float2>(0.0f, 1.0f);
        float3 coord = make<float3>(
            multiscatter::compute_lookup_coordinate_x(MICROFLAKE_SHEEN_BSDF, nk1),
            multiscatter::compute_lookup_coordinate_y(MICROFLAKE_SHEEN_BSDF, roughness, roughness),
            multiscatter::compute_lookup_coordinate_z(MICROFLAKE_SHEEN_BSDF, /*eta=*/-1.0f));

        const float rho1 = state->tex_lookup_float3_3d(
            multiscatter_texture_id, coord, 0, 0, 0, clamp, clamp, clamp, 0.0f).x;

        const pdf_sample pdf = data->pdf;
        multiscatter.pdf(data, state, inherited_normal);
        // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
        data->pdf = data->pdf + rho1 * (pdf - data->pdf);
    }
}

BSDF_API void microflake_sheen_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float roughness,
    const color_sample &tint,
    const color_sample &multiscatter_tint,
    const BSDF &multiscatter,
    const int handle)
{
    const float nk1 = math::saturate(math::dot(data->k1, inherited_normal));
    float rho1 = 1.0f;
    const bool has_multiscatter = !multiscatter.is_black() && !(multiscatter_tint <= 0.0f);

    if (has_multiscatter && has_allowed_components(data, multiscatter))
    {
        const float2 clamp = make<float2>(0.0f, 1.0f);
        float3 coord = make<float3>(
            multiscatter::compute_lookup_coordinate_x(MICROFLAKE_SHEEN_BSDF, nk1),
            multiscatter::compute_lookup_coordinate_y(MICROFLAKE_SHEEN_BSDF, roughness, roughness),
            multiscatter::compute_lookup_coordinate_z(MICROFLAKE_SHEEN_BSDF, /*eta=*/-1.0f));
         rho1 =
            state->tex_lookup_float3_3d(
                state->get_bsdf_data_texture_id(BDK_MICROFLAKE_SHEEN_MULTISCATTER),
                coord, 0, 0, 0, clamp, clamp, clamp, 0.0f).x;
    }

    elemental_bsdf_auxiliary(data, state, inherited_normal, inherited_weight, multiscatter_tint * (1.0f - rho1), tint * rho1,
        0.0f, 0.0f, // let sheen behave like diffuse
        handle);
}


/////////////////////////////////////////////////////////////////////
// bsdf tint(
//     color  tint,
//     bsdf   base
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void tint_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const BSDF &base)
{
    base.sample(data, state, inherited_normal);
    data->bsdf_over_pdf *= saturate(tint);
}

BSDF_API color_sample tint_bsdf_get_factor(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const BSDF &/*base*/)
{
    return saturate(tint);
}

BSDF_API void tint_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const BSDF &base)
{
    const color_sample factor = saturate(tint);
    base.evaluate(data, state, inherited_normal, factor * inherited_weight);
}

BSDF_API void tint_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const BSDF &base)
{
    base.pdf(data, state, inherited_normal);
}

BSDF_API void tint_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const BSDF &base)
{
    const color_sample factor = saturate(tint);
    base.auxiliary(data, state, inherited_normal, factor * inherited_weight);
}


/////////////////////////////////////////////////////////////////////
// bsdf tint(
//     color  reflection_tint,
//     color  transmission_tint,
//     bsdf   base
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void tint_rt_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &reflection_tint,
    const color_sample &transmission_tint,
    const BSDF &base)
{
    base.sample(data, state, inherited_normal);
    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    const color_sample tint = (data->event_type & BSDF_EVENT_TRANSMISSION) == 0
        ? reflection_tint
        : transmission_tint;

    data->bsdf_over_pdf *= saturate(tint);
}

BSDF_INLINE color_sample tint_rt_bsdf_get_factor_impl(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &reflection_tint,
    const color_sample &transmission_tint)
{
    // get a shading normal on the side of k1
    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float nk2 = math::dot(data->k2, geometry_normal);

    const color_sample& tint = (nk2 < 0.0f) ? transmission_tint : reflection_tint;
    const color_sample factor = saturate(tint);
    return factor;
}

BSDF_API color_sample tint_rt_bsdf_get_factor(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &reflection_tint,
    const color_sample &transmission_tint,
    const BSDF &/*base*/)
{
    return tint_rt_bsdf_get_factor_impl(
        data, state, inherited_normal, reflection_tint, transmission_tint);
}

BSDF_API void tint_rt_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &reflection_tint,
    const color_sample &transmission_tint,
    const BSDF &base)
{
    const color_sample factor = tint_rt_bsdf_get_factor_impl(
        data, state, inherited_normal, reflection_tint, transmission_tint);
    base.evaluate(data, state, inherited_normal, factor * inherited_weight);
}

BSDF_API void tint_rt_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &reflection_tint,
    const color_sample &transmission_tint,
    const BSDF &base)
{
    base.pdf(data, state, inherited_normal);
}

BSDF_API void tint_rt_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &reflection_tint,
    const color_sample &transmission_tint,
    const BSDF &base)
{
    const color_sample factor = saturate((reflection_tint + transmission_tint) * 0.5f);
    base.auxiliary(data, state, inherited_normal, factor * inherited_weight);
}


/////////////////////////////////////////////////////////////////////
// edf tint(
//     color  tint,
//     edf   base
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void tint_edf_sample(
    EDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const EDF &base)
{
    base.sample(data, state, inherited_normal);
    data->edf_over_pdf *= saturate(tint);
}

BSDF_API color_sample tint_edf_get_factor(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const EDF &/*base*/)
{
    return saturate(tint);
}

BSDF_API void tint_edf_evaluate(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const EDF &base)
{
    const color_sample factor = saturate(tint);
    base.evaluate(data, state, inherited_normal, factor * inherited_weight);
}

BSDF_API void tint_edf_pdf(
    EDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &tint,
    const EDF &base)
{
    base.pdf(data, state, inherited_normal);
}

BSDF_API void tint_edf_auxiliary(
    EDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &tint,
    const EDF &base)
{
    const color_sample factor = saturate(tint);
    base.auxiliary(data, state, inherited_normal, factor * inherited_weight);
}


/////////////////////////////////////////////////////////////////////
// bsdf directional_factor(
//     color                normal_tint  = color(1.0),
//     color                grazing_tint = color(1.0),
//     color                f82_factor   = color(1.0),
//     float                exponent     = 5.0,
//     bsdf                 base         = bsdf(),
//     backscatter_modifier backscatter  = backscatter_none
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void directional_factor_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const color_sample &f82_factor,
    const float exponent,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    base.sample(data, state, inherited_normal);
    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float3 k1 = apply_backscatter(data->k1, backscatter, (data->event_type & BSDF_EVENT_REFLECTION) != 0, shading_normal, math::dot(data->k1, shading_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, shading_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, shading_normal, nk2,
        (data->event_type & BSDF_EVENT_TRANSMISSION) != 0);
    const float kh = math::dot(k1, h);
    if (kh < 0.0f) {
        absorb(data);
        return;
    }

    data->bsdf_over_pdf *= generalized_custom_curve_factor(
        kh,
        math::max(exponent, 0.0f),
        saturate(normal_tint),
        saturate(grazing_tint),
        saturate(f82_factor));
}

BSDF_INLINE color_sample directional_factor_bsdf_get_factor_impl(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const color_sample &f82_factor,
    const float exponent,
    const backscatter_modifier backscatter)
{
    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const bool is_reflection = math::dot(data->k2, geometry_normal) >= 0.0f;
    const float3 k1 = apply_backscatter(data->k1, backscatter, is_reflection, shading_normal, math::dot(data->k1, shading_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, shading_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, shading_normal, nk2,
        !is_reflection);
    const float kh = math::dot(k1, h);
    if (kh < 0.0f) {
        return make<color_sample>(0.0f);
    }

    const color_sample factor = generalized_custom_curve_factor(
        kh,
        math::max(exponent, 0.0f),
        saturate(normal_tint),
        saturate(grazing_tint),
        saturate(f82_factor));
    return factor;
}

BSDF_API color_sample directional_factor_bsdf_get_factor(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const color_sample &f82_factor,
    const float exponent,
    const BSDF &/*base*/,
    const backscatter_modifier backscatter)
{
    return directional_factor_bsdf_get_factor_impl(
        data, state, inherited_normal, normal_tint, grazing_tint, f82_factor, exponent, backscatter);
}

BSDF_API void directional_factor_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const color_sample &f82_factor,
    const float exponent,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    const color_sample factor = directional_factor_bsdf_get_factor_impl(
        data, state, inherited_normal, normal_tint, grazing_tint, f82_factor, exponent, backscatter);

    if (factor == 0.0f) {
        absorb(data);
        return;
    }

    base.evaluate(data, state, inherited_normal, factor * inherited_weight);
}

BSDF_API void directional_factor_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float3 &normal_tint,
    const float3 &grazing_tint,
    const float3 &f82_factor,
    const float exponent,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    // no need to early out if base does not have allowed components, as
    // we don't add any additional code here anyways.

    base.pdf(data, state, inherited_normal);
}

BSDF_API void directional_factor_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const color_sample &f82_factor,
    const float exponent,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float nk1 = math::dot(data->k1, shading_normal);
    if (nk1 < 0.0f) {
        absorb(data);
        return;
    }

    const color_sample factor = generalized_custom_curve_factor(
        nk1,
        math::max(exponent, 0.0f),
        saturate(normal_tint),
        saturate(grazing_tint),
        saturate(f82_factor));

    base.auxiliary(data, state, inherited_normal, factor * inherited_weight);
}

/////////////////////////////////////////////////////////////////////
// bsdf thin_film(
//     float coating_thickness,
//     color coating_ior,
//     bsdf base = directional_factor(
//         color                normal_tint  = color(1.0),
//         color                grazing_tint = color(1.0),
//         color                f82_factor   = color(1.0),
//         float                exponent     = 5.0,
//         bsdf                 base         = bsdf(),
//         backscatter_modifier backscatter  = backscatter_none
//     )
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void thin_film_directional_factor_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const color_sample &f82_factor,
    const float exponent,
    const BSDF &base,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    base.sample(data, state, inherited_normal);
    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float3 k1 = apply_backscatter(data->k1, backscatter, (data->event_type & BSDF_EVENT_REFLECTION) != 0, shading_normal, math::dot(data->k1, shading_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, shading_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, shading_normal, nk2,
        (data->event_type & BSDF_EVENT_TRANSMISSION) != 0);
    const float kh = math::dot(k1, h);
    if (kh < 0.0f) {
        absorb(data);
        return;
    }

    data->bsdf_over_pdf *= thin_film_custom_curve_factor_conductor(
        data, state,
        kh,
        math::max(exponent, 0.0f),
        saturate(normal_tint),
        saturate(grazing_tint),
        saturate(f82_factor),
        coating_thickness,
        coating_ior);
}

BSDF_INLINE color_sample thin_film_directional_factor_bsdf_get_factor_impl(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const color_sample &f82_factor,
    const float exponent,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const bool is_reflection = math::dot(data->k2, geometry_normal) >= 0.0f;
    const float3 k1 = apply_backscatter(data->k1, backscatter, is_reflection, shading_normal, math::dot(data->k1, shading_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, shading_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, shading_normal, nk2,
        !is_reflection);
    const float kh = math::dot(k1, h);
    if (kh < 0.0f) {
        return make<color_sample>(0.0f);
    }

    const color_sample factor = thin_film_custom_curve_factor_conductor(
        data,
        state,
        kh,
        math::max(exponent, 0.0f),
        saturate(normal_tint),
        saturate(grazing_tint),
        saturate(f82_factor),
        coating_thickness,
        coating_ior);
    return factor;
}

BSDF_API color_sample thin_film_directional_factor_bsdf_get_factor(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const color_sample &f82_factor,
    const float exponent,
    const BSDF &/*base*/,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    return thin_film_directional_factor_bsdf_get_factor_impl(
        data,
        state,
        inherited_normal,
        normal_tint,
        grazing_tint,
        f82_factor,
        exponent,
        backscatter,
        coating_thickness,
        coating_ior);
}

BSDF_API void thin_film_directional_factor_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const color_sample &f82_factor,
    const float exponent,
    const BSDF &base,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    const color_sample factor = thin_film_directional_factor_bsdf_get_factor_impl(
        data, state, inherited_normal,
        normal_tint, grazing_tint, f82_factor, exponent, backscatter,
        coating_thickness, coating_ior);

    if (factor == 0.0f){
        absorb(data);
        return;
    }

    base.evaluate(data, state, inherited_normal, factor * inherited_weight);
}

BSDF_API void thin_film_directional_factor_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const color_sample &f82_factor,
    const float exponent,
    const BSDF &base,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    // no need to early out if base does not have allowed components, as
    // we don't add any additional code here anyways.

    base.pdf(data, state, inherited_normal);
}

BSDF_API void thin_film_directional_factor_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const color_sample &f82_factor,
    const float exponent,
    const BSDF &base,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float nk1 = math::dot(data->k1, shading_normal);
    if (nk1 < 0.0f) {
        absorb(data);
        return;
    }

    const color_sample factor = thin_film_custom_curve_factor_conductor(
        data, state,
        nk1, math::max(exponent, 0.0f), saturate(normal_tint), saturate(grazing_tint), saturate(f82_factor),
        coating_thickness, coating_ior);

    base.auxiliary(data, state, inherited_normal, factor * inherited_weight);
}


/////////////////////////////////////////////////////////////////////
// edf directional_factor(
//     color normal_tint,
//     color grazing_tint,
//     float exponent,
//     edf   base
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void directional_factor_edf_sample(
    EDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const float exponent,
    const EDF &base)
{
    base.sample(data, state, inherited_normal);
    const float cosine = math::dot(data->k1, inherited_normal);
    if (cosine >= 0.0f)
        data->edf_over_pdf *= custom_curve_factor(
            cosine, math::max(exponent, 0.0f), saturate(normal_tint), saturate(grazing_tint));
    else
        no_emission(data);
}


BSDF_INLINE color_sample directional_factor_edf_get_factor_impl(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const float exponent)
{
    const float cosine = math::dot(data->k1, inherited_normal);
    if (cosine < 0.0f) {
        return make<color_sample>(0.0f);
    }

    const color_sample factor = custom_curve_factor(
        cosine, math::max(exponent, 0.0f), saturate(normal_tint), saturate(grazing_tint));
    return factor;
}

BSDF_API color_sample directional_factor_edf_get_factor(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const float exponent,
    const EDF &/*base*/)
{
    return directional_factor_edf_get_factor_impl(
        data, state, inherited_normal, normal_tint, grazing_tint, exponent);
}

BSDF_API void directional_factor_edf_evaluate(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const float exponent,
    const EDF &base)
{
    const color_sample factor = directional_factor_edf_get_factor_impl(
        data, state, inherited_normal, normal_tint, grazing_tint, exponent);

    if (factor == 0.0f) {
        no_emission(data);
        return;
    }

    base.evaluate(data, state, inherited_normal, factor * inherited_weight);
}

BSDF_API void directional_factor_edf_pdf(
    EDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const float exponent,
    const EDF &base)
{
    base.pdf(data, state, inherited_normal);
}

BSDF_API void directional_factor_edf_auxiliary(
    EDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &normal_tint,
    const color_sample &grazing_tint,
    const float exponent,
    const EDF &base)
{
    const float cosine = math::dot(data->k1, inherited_normal);
    if (cosine >= 0.0f) {
        const color_sample factor = custom_curve_factor(
            cosine, math::max(exponent, 0.0f), saturate(normal_tint), saturate(grazing_tint));
        base.auxiliary(data, state, inherited_normal, factor * inherited_weight);
    }
    else
        no_emission(data);
}


/////////////////////////////////////////////////////////////////////
// bsdf fresnel_factor(
//     color                ior,
//     color                extinction_coefficent,
//     bsdf                 base = bsdf(),
//     backscatter_modifier backscatter = backscatter_none,
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void fresnel_factor_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &extinction_coefficient,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    base.sample(data, state, inherited_normal);
    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float3 k1 = apply_backscatter(data->k1, backscatter, (data->event_type & BSDF_EVENT_REFLECTION) != 0, shading_normal, math::dot(data->k1, shading_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, shading_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, shading_normal, nk2,
        (data->event_type & BSDF_EVENT_TRANSMISSION) != 0);
    const float kh = math::dot(k1, h);
    if (kh < 0.0f) {
        absorb(data);
        return;
    }

    const color_sample incoming_ior = process_incoming_ior(data, state);
    const color_sample inv_eta_i = make<color_sample>(1.0f) / incoming_ior;
    const color_sample eta = ior * inv_eta_i;
    const color_sample eta_k = extinction_coefficient * inv_eta_i;
    data->bsdf_over_pdf *= complex_ior_fresnel(eta, eta_k, kh);
}

// we need an extra function, as clang doesn't allow to inline and export the same function
BSDF_INLINE color_sample fresnel_factor_get_factor_impl(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &extinction_coefficient,
    const backscatter_modifier backscatter)
{
    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const bool is_reflection = math::dot(data->k2, geometry_normal) >= 0.0f;
    const float3 k1 = apply_backscatter(data->k1, backscatter, is_reflection, shading_normal, math::dot(data->k1, shading_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, shading_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, shading_normal, nk2,
        !is_reflection);
    const float kh = math::dot(k1, h);
    if (kh < 0.0f) {
        return make<color_sample>(0.0f);
    }

    const color_sample incoming_ior = process_incoming_ior(data, state);
    const color_sample inv_eta_i = make<color_sample>(1.0f) / incoming_ior;
    const color_sample eta = ior * inv_eta_i;
    const color_sample eta_k = extinction_coefficient * inv_eta_i;

    const color_sample factor = complex_ior_fresnel(eta, eta_k, kh);
    return factor;
}

BSDF_API color_sample fresnel_factor_get_factor(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &extinction_coefficient,
    const BSDF &/*base*/,
    const backscatter_modifier backscatter)
{
    return fresnel_factor_get_factor_impl(
        data, state, inherited_normal, ior, extinction_coefficient, backscatter);
}

BSDF_API void fresnel_factor_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &ior,
    const color_sample &extinction_coefficient,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    const color_sample factor = fresnel_factor_get_factor_impl(
        data, state, inherited_normal, ior, extinction_coefficient, backscatter);

    if (factor == 0.0f) {
        absorb(data);
        return;
    }

    base.evaluate(data, state, inherited_normal, factor * inherited_weight);
}

BSDF_API void fresnel_factor_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &extinction_coefficient,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    // no need to early out if base does not have allowed components, as
    // we don't add any additional code here anyways.

    base.pdf(data, state, inherited_normal);
}

BSDF_API void fresnel_factor_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &ior,
    const color_sample &extinction_coefficient,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float nk1 = math::dot(data->k1, shading_normal);
    if (nk1 < 0.0f) {
        absorb(data);
        return;
    }

    const color_sample incoming_ior = process_incoming_ior(data, state);
    const color_sample inv_eta_i = make<color_sample>(1.0f) / incoming_ior;
    const color_sample eta = ior * inv_eta_i;
    const color_sample eta_k = extinction_coefficient * inv_eta_i;

    const color_sample factor = complex_ior_fresnel(eta, eta_k, nk1);
    base.auxiliary(data, state, inherited_normal, factor * inherited_weight);
}

/////////////////////////////////////////////////////////////////////
// bsdf thin_film(
//     float coating_thickness,
//     color coating_ior,
//     bsdf base = fresnel_factor(
//         color                ior,
//         color                extinction_coefficent,
//         bsdf                 base = bsdf(),
//         backscatter_modifier backscatter = backscatter_none
//     )
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void thin_film_fresnel_factor_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &extinction_coefficient,
    const BSDF &base,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    base.sample(data, state, inherited_normal);
    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float3 k1 = apply_backscatter(data->k1, backscatter, (data->event_type & BSDF_EVENT_REFLECTION) != 0, shading_normal, math::dot(data->k1, shading_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, shading_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, shading_normal, nk2,
        (data->event_type & BSDF_EVENT_TRANSMISSION) != 0);
    const float kh = math::dot(k1, h);
    if (kh < 0.0f) {
        absorb(data);
        return;
    }

    const color_sample incoming_ior = process_incoming_ior(data, state);
#ifdef MDL_DF_SPECTRAL_ENABLE
#define LAMBDA_ARG state->get_wavelengths(),
#else
#define LAMBDA_ARG
#endif
    data->bsdf_over_pdf *= thin_film_factor(LAMBDA_ARG
        coating_thickness, coating_ior, ior, extinction_coefficient, incoming_ior, kh);
}

// we need an extra function, as clang doesn't allow to inline and export the same function
BSDF_INLINE color_sample thin_film_fresnel_factor_get_factor_impl(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &extinction_coefficient,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const bool is_reflection = math::dot(data->k2, geometry_normal) >= 0.0f;
    const float3 k1 = apply_backscatter(data->k1, backscatter, is_reflection, shading_normal, math::dot(data->k1, shading_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, shading_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, shading_normal, nk2,
        !is_reflection);
    const float kh = math::dot(k1, h);
    if (kh < 0.0f) {
        return make<color_sample>(0.0f);
    }

    const color_sample incoming_ior = process_incoming_ior(data, state);
    const color_sample factor = thin_film_factor(LAMBDA_ARG
        coating_thickness, coating_ior, ior, extinction_coefficient, incoming_ior, kh);
    return factor;
}

BSDF_API color_sample thin_film_fresnel_factor_get_factor(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &extinction_coefficient,
    const BSDF &/*base*/,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    return thin_film_fresnel_factor_get_factor_impl(
        data, state, inherited_normal,
        ior, extinction_coefficient, backscatter,
        coating_thickness, coating_ior);
}

BSDF_API void thin_film_fresnel_factor_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &ior,
    const color_sample &extinction_coefficient,
    const BSDF &base,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    const color_sample factor = thin_film_fresnel_factor_get_factor_impl(
        data, state, inherited_normal,
        ior, extinction_coefficient, backscatter,
        coating_thickness, coating_ior);

    if (factor == 0.0f) {
        absorb(data);
        return;
    }

    base.evaluate(data, state, inherited_normal, factor * inherited_weight);
}

BSDF_API void thin_film_fresnel_factor_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &extinction_coefficient,
    const BSDF &base,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    // no need to early out if base does not have allowed components, as
    // we don't add any additional code here anyways.

    base.pdf(data, state, inherited_normal);
}

BSDF_API void thin_film_fresnel_factor_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &ior,
    const color_sample &extinction_coefficient,
    const BSDF &base,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float nk1 = math::dot(data->k1, shading_normal);
    if (nk1 < 0.0f) {
        absorb(data);
        return;
    }

    const color_sample incoming_ior = process_incoming_ior(data, state);
    const color_sample factor = thin_film_factor(LAMBDA_ARG
        coating_thickness, coating_ior, ior, extinction_coefficient, incoming_ior, nk1);

    base.auxiliary(data, state, inherited_normal, factor * inherited_weight);
}

/////////////////////////////////////////////////////////////////////
// bsdf measured_curve_factor(
//     color[<N>]           curve_values,
//     bsdf                 base = bsdf(),
//     backscatter_modifier backscatter = backscatter_none
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void measured_curve_factor_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    base.sample(data, state, inherited_normal);
    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float3 k1 = apply_backscatter(data->k1, backscatter, (data->event_type & BSDF_EVENT_REFLECTION) != 0, shading_normal, math::dot(data->k1, shading_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, shading_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, shading_normal, nk2,
        (data->event_type & BSDF_EVENT_TRANSMISSION) != 0);
    const float kh = math::dot(k1, h);
    if (kh < 0.0f) {
        absorb(data);
        return;
    }

    data->bsdf_over_pdf *=
        saturate(measured_curve_factor(kh, curve_values, num_curve_values));
}

BSDF_INLINE color_sample measured_curve_factor_get_factor_impl(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const backscatter_modifier backscatter)
{
    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float3 k1 = apply_backscatter(data->k1, backscatter, math::dot(data->k2, geometry_normal) >= 0.0f, shading_normal, math::dot(data->k1, shading_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, shading_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, shading_normal, nk2,
        math::dot(data->k2, geometry_normal) < 0.0f);
    const float kh = math::dot(k1, h);
    if (kh < 0.0f) {
        return make<color_sample>(0.0f);
    }

    const color_sample factor = saturate(measured_curve_factor(kh, curve_values, num_curve_values));
    return factor;
}

BSDF_API color_sample measured_curve_factor_get_factor(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const BSDF &/*base*/,
    const backscatter_modifier backscatter)
{
    return measured_curve_factor_get_factor_impl(
        data, state, inherited_normal, curve_values, num_curve_values, backscatter);
}

BSDF_API void measured_curve_factor_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    const color_sample factor = measured_curve_factor_get_factor_impl(
        data, state, inherited_normal, curve_values, num_curve_values, backscatter);

    if (factor == 0.0f) {
        absorb(data);
        return;
    }

    base.evaluate(data, state, inherited_normal, factor * inherited_weight);
}

BSDF_API void measured_curve_factor_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    // no need to early out if base does not have allowed components, as
    // we don't add any additional code here anyways.

    base.pdf(data, state, inherited_normal);
}

BSDF_API void measured_curve_factor_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float nk1 = math::dot(data->k1, shading_normal);
    if (nk1 < 0.0f) {
        absorb(data);
        return;
    }

    const color_sample factor = saturate(measured_curve_factor(nk1, curve_values, num_curve_values));
    base.auxiliary(data, state, inherited_normal, factor * inherited_weight);
}


/////////////////////////////////////////////////////////////////////
// bsdf measured_factor(
//     texture_2d values,
//     bsdf       base = bsdf(),
//     backscatter_modifier backscatter = backscatter_none
// )
/////////////////////////////////////////////////////////////////////

BSDF_INLINE color_sample measured_factor(
    State *state,
    const float3 &shading_normal,
    const float3 &k2,
    const float3 &h,
    const unsigned value_texture_index)
{
    const float alpha = math::abs(math::dot(k2, h));
    const float beta = math::abs(math::dot(shading_normal, h));
    const float2 coord = make<float2>(
        math::acos(math::min(alpha, 1.0f)) * (float)(2.0 / M_PI),
        math::acos(math::min(beta, 1.0f)) * (float)(2.0 / M_PI));
    const float2 clamp = make<float2>(0.0f, 1.0f);

    float3 measured_value = math::max(
        state->tex_lookup_float3_2d(value_texture_index, coord, 0, 0, clamp, clamp, 0.0f),
        make_float3(0.0f, 0.0f, 0.0f));

    return make_spectral_sample_factor(state, measured_value);
}

BSDF_API void measured_factor_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const unsigned value_texture_index,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    base.sample(data, state, inherited_normal);
    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float3 k1 = apply_backscatter(data->k1, backscatter, (data->event_type & BSDF_EVENT_REFLECTION) != 0, shading_normal, math::dot(data->k1, shading_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, shading_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, shading_normal, nk2,
        (data->event_type & BSDF_EVENT_TRANSMISSION) != 0);

    color_sample factor = measured_factor(state, shading_normal, data->k2, h, value_texture_index);
    data->bsdf_over_pdf *= factor;
}

BSDF_INLINE color_sample measured_factor_get_factor_impl(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const unsigned value_texture_index,
    const backscatter_modifier backscatter)
{
    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const bool is_reflection = math::dot(data->k2, geometry_normal) >= 0.0f;
    const float3 k1 = apply_backscatter(data->k1, backscatter, is_reflection, shading_normal, math::dot(data->k1, shading_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, shading_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, shading_normal, nk2,
        !is_reflection);

    color_sample factor = measured_factor(state, shading_normal, data->k2, h, value_texture_index);
    return factor;
}

BSDF_API color_sample measured_factor_get_factor(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const unsigned value_texture_index,
    const BSDF &/*base*/,
    const backscatter_modifier backscatter)
{
    return measured_factor_get_factor_impl(
        data, state, inherited_normal, value_texture_index, backscatter);
}

BSDF_API void measured_factor_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const unsigned value_texture_index,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    color_sample factor = measured_factor_get_factor_impl(
        data, state, inherited_normal, value_texture_index, backscatter);
    base.evaluate(data, state, inherited_normal, factor * inherited_weight);
}

BSDF_API void measured_factor_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const unsigned value_texture_index,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    // no need to early out if base does not have allowed components, as
    // we don't add any additional code here anyways.

    base.pdf(data, state, inherited_normal);
}

BSDF_API void measured_factor_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal0,
    const color_sample &inherited_weight,
    const unsigned value_texture_index,
    const BSDF &base,
    const backscatter_modifier backscatter)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    float3 inherited_normal = state->geometry_normal();

    float3 shading_normal, geometry_normal;
    get_oriented_normals(
        shading_normal, geometry_normal, inherited_normal, state->geometry_normal(), data->k1);

    const float nk1 = math::dot(data->k1, shading_normal);
    if (nk1 < 0.0f)
    {
        absorb(data);
        return;
    }

    // assuming nk1 == nk2, -> h = n
    color_sample factor = measured_factor(
        state, shading_normal, data->k1, shading_normal, value_texture_index);
    base.auxiliary(data, state, inherited_normal, factor * inherited_weight);
}

/////////////////////////////////////////////////////////////////////
// bsdf coat_absorption_factor(
//    color    ior                    = color(1),
//    color    absorption_coefficient = color(0),
//    float    thickness              = 0,
//    bsdf     base                   = bsdf()
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void coat_absorption_factor_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &absorption_coefficient,
    const float thickness,
    const BSDF &base)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    base.sample(data, state, inherited_normal);
    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    data->bsdf_over_pdf *= coat_absorption(data, state, ior, absorption_coefficient, thickness, inherited_normal, data->k2);
}

BSDF_API void coat_absorption_factor_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &ior,
    const color_sample &absorption_coefficient,
    const float thickness,
    const BSDF &base)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    const color_sample w = coat_absorption(data, state, ior, absorption_coefficient, thickness, inherited_normal, data->k2);
    base.evaluate(data, state, inherited_normal, inherited_weight * w);
}

BSDF_API void coat_absorption_factor_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &absorption_coefficient,
    const float thickness,
    const BSDF &base)
{
    // no need to early out if base does not have allowed components, as
    // we don't add any additional code here anyways.

    base.pdf(data, state, inherited_normal);
}

BSDF_API void coat_absorption_factor_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &ior,
    const color_sample &absorption_coefficient,
    const float thickness,
    const BSDF &base)
{
    if (!has_allowed_components(data, base)) {
        absorb(data);
        return;
    }

    const color_sample w = coat_absorption(data, state, ior, absorption_coefficient, thickness, inherited_normal, data->k1);
    base.auxiliary(data, state, inherited_normal, inherited_weight * w);
}

/////////////////////////////////////////////////////////////////////
// bsdf weighted_layer(
//     float   weight,
//     bsdf    layer,
//     bsdf    base   = bsdf(),
//     float3  normal = state::normal()
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void weighted_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    weight = math::saturate(weight);

    float prob_layer = weight;
    float prob_selected_inv;
    bool sample_layer;
    if (!decide_sampling_and_update_random_number(
            data, data->xi.z < weight, layer, base,
            &prob_layer, &prob_selected_inv, &sample_layer)) {
        absorb(data);
        return;
    }

    BSDF::select_sample(sample_layer, data, state, layer, adapted_normal, base, inherited_normal);

    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    if (sample_layer)
        data->bsdf_over_pdf *= weight * prob_selected_inv;
    else
        data->bsdf_over_pdf *= (1.0f - weight) * prob_selected_inv;

    if (!BSDF::calc_pdf_in_sample())
        return;

    if ((sample_layer & (prob_layer < 1.0f)) | (!sample_layer & (prob_layer > 0.0f))) {
        BSDF_pdf_data pdf_data = to_pdf_data(data);

        // calculate the PDF of the BSDF which was not selected
        BSDF::select_pdf(
            sample_layer, &pdf_data, state, base, inherited_normal, layer, adapted_normal);

        // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
        if (sample_layer)
            data->pdf = pdf_data.pdf + prob_layer * (data->pdf - pdf_data.pdf);
        else
            data->pdf = data->pdf + prob_layer * (pdf_data.pdf - data->pdf);
    }
}

BSDF_API void weighted_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal)
{
    weight = math::saturate(weight);

    pdf_sample prob_layer = adapt_layer_prob_for_allowed_mode(data, layer, base, make<pdf_sample>(weight));
    if (use_probability(prob_layer) < 0.0f) {
        absorb(data);
        return;
    }

    pdf_sample pdf = make_pdf_sample(0.0f);
    if (use_probability(prob_layer) > 0.0f) {
        const float3 adapted_normal = state->adapt_normal(normal);
        layer.evaluate(data, state, adapted_normal, weight * inherited_weight);
        pdf = prob_layer * data->pdf;
    }
    if (use_probability(prob_layer) < 1.0f) {
        base.evaluate(data, state, inherited_normal, (1.0f - weight) * inherited_weight);
        pdf += (1.0f - prob_layer) * data->pdf;
    }
    data->pdf = pdf;
}

BSDF_API void weighted_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal)
{
    weight = math::saturate(weight);

    pdf_sample prob_layer = adapt_layer_prob_for_allowed_mode(data, layer, base, make<pdf_sample>(weight));
    if (use_probability(prob_layer) < 0.0f) {
        absorb(data);
        return;
    }

    pdf_sample pdf = make_pdf_sample(0.0f);
    if (use_probability(prob_layer) > 0.0f) {
        const float3 adapted_normal = state->adapt_normal(normal);
        layer.pdf(data, state, adapted_normal);
        pdf += prob_layer * data->pdf;
    }
    if (use_probability(prob_layer) < 1.0f) {
        base.pdf(data, state, inherited_normal);
        pdf += (1.0f - prob_layer) * data->pdf;
    }
    data->pdf = pdf;
}

BSDF_API void weighted_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    weight = math::saturate(weight);

    if (has_allowed_components(data, layer)) {
        layer.auxiliary(data, state, adapted_normal, weight * inherited_weight);
    }
    if (has_allowed_components(data, base)) {
        base.auxiliary(data, state, inherited_normal, (1.0f - weight) * inherited_weight);
    }
}


/////////////////////////////////////////////////////////////////////
// bsdf color_weighted_layer(
//     color   weight,
//     bsdf    layer,
//     bsdf    base   = bsdf(),
//     float3  normal = state::normal()
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void color_weighted_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    color_sample weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    weight = saturate(weight);

    pdf_sample prob_layer = create_probability(weight);
    float prob_selected_inv;
    bool sample_layer;
    if (!decide_sampling_and_update_random_number(
            data, data->xi.z < use_probability(prob_layer), layer, base,
            &prob_layer, &prob_selected_inv, &sample_layer)) {
        absorb(data);
        return;
    }

    BSDF::select_sample(sample_layer, data, state, layer, adapted_normal, base, inherited_normal);

    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    if (sample_layer)
        data->bsdf_over_pdf *= weight * prob_selected_inv;
    else
        data->bsdf_over_pdf *= (make<color_sample>(1.0f) - weight) * prob_selected_inv;

    if (!BSDF::calc_pdf_in_sample())
        return;

    if ((sample_layer && use_probability(prob_layer) < 1.0f) | (!sample_layer && use_probability(prob_layer) > 0.0f)) {
        BSDF_pdf_data pdf_data = to_pdf_data(data);

        // calculate the PDF of the BSDF which was not selected
        BSDF::select_pdf(
            sample_layer, &pdf_data, state, base, inherited_normal, layer, adapted_normal);

        // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
        if (sample_layer)
            data->pdf = pdf_data.pdf + prob_layer * (data->pdf - pdf_data.pdf);
        else
            data->pdf = data->pdf + prob_layer * (pdf_data.pdf - data->pdf);
    }
}

BSDF_API void color_weighted_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    color_sample weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal)
{
    weight = saturate(weight);

    pdf_sample prob_layer = create_probability(weight);
    prob_layer = adapt_layer_prob_for_allowed_mode(data, layer, base, prob_layer);
    if (use_probability(prob_layer) < 0.0f) {
        absorb(data);
        return;
    }

    pdf_sample pdf = make_pdf_sample(0.0f);
    if (use_probability(prob_layer) > 0.0f) {
        const float3 adapted_normal = state->adapt_normal(normal);
        layer.evaluate(data, state, adapted_normal, weight * inherited_weight);
        pdf = prob_layer * data->pdf;
    }
    if (use_probability(prob_layer) < 1.0f) {
        base.evaluate(data, state, inherited_normal, (1.0f - weight) * inherited_weight);
        pdf += (1.0f - prob_layer) * data->pdf;
    }
    data->pdf = pdf;
}

BSDF_API void color_weighted_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal)
{
    pdf_sample prob_layer = create_probability(saturate(weight));
    prob_layer = adapt_layer_prob_for_allowed_mode(data, layer, base, prob_layer);
    if (use_probability(prob_layer) < 0.0f) {
        absorb(data);
        return;
    }

    pdf_sample pdf = make_pdf_sample(0.0f);
    if (use_probability(prob_layer) > 0.0f) {
        const float3 adapted_normal = state->adapt_normal(normal);
        layer.pdf(data, state, adapted_normal);
        pdf = prob_layer * data->pdf;
    }
    if (use_probability(prob_layer) < 1.0f) {
        base.pdf(data, state, inherited_normal);
        pdf += (1.0f - prob_layer) * data->pdf;
    }
    data->pdf = pdf;
}

BSDF_API void color_weighted_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    color_sample weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    weight = saturate(weight);

    if (has_allowed_components(data, layer)) {
        layer.auxiliary(data, state, adapted_normal, weight * inherited_weight);
    }
    if (has_allowed_components(data, base)) {
        base.auxiliary(data, state, inherited_normal, (1.0f - weight) * inherited_weight);
    }
}

//
// Common helper code for directionally dependent layering where the weight of the upper layer is
// determined by a function of the angle between direction and half vector f(dot(k, h)).
//
// - For importance sampling we estimate the upper layer weight by f(dot(k1, normal))
//   (motivated by the assumption, that the upper layer is typically rather specular).
// - For the weight of the lower layer we use 1 - max(f(dot(k1, normal)), f(dot(k2, normal))).
//   This heuristic is motivated by the assumption of a rather specular upper layer, symmetry
//   constraints, and energy conservation.
//

template <typename Curve_eval>
BSDF_INLINE void curve_layer_sample(
    const Curve_eval &c,
    BSDF_sample_data *data,
    State *state,
    float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &layer_normal_unoriented,
    const float3 &base_normal,
    const backscatter_modifier backscatter)
{
    weight = math::saturate(weight);

    float3 layer_normal, geometry_normal;
    get_oriented_normals(
        layer_normal, geometry_normal, layer_normal_unoriented, state->geometry_normal(), data->k1);

    const float nk1 = math::saturate(math::dot(data->k1, layer_normal));
    const pdf_sample estimated_curve_factor = c.estimate(nk1);

    const bool no_base = base.is_black();

    pdf_sample prob_layer = no_base ? make<pdf_sample>(1.0f) : estimated_curve_factor * weight;
    float prob_selected_inv;
    bool sample_layer;
    if (!decide_sampling_and_update_random_number(
            data, no_base || (data->xi.z < use_probability(prob_layer)), layer, base,
            &prob_layer, &prob_selected_inv, &sample_layer)) {
        absorb(data);
        return;
    }

    BSDF::select_sample(
        sample_layer, data, state, layer, layer_normal_unoriented, base, base_normal);

    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    const bool transmission = (data->event_type & BSDF_EVENT_TRANSMISSION) != 0;
    const float2 ior = c.ior();
    const bool no_refraction = (ior.x < 0.0f) || !transmission || get_material_thin_walled(state);

    const float3 k1 = apply_backscatter(data->k1, backscatter, !transmission, layer_normal, math::dot(data->k1, layer_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, layer_normal));
    const float3 h =
        compute_half_vector(
            k1, data->k2, layer_normal, ior, nk2,
            transmission, no_refraction);

    const float kh = math::abs(math::dot(k1, h));

    if (sample_layer) {
        const color_sample curve_factor = c.eval(kh);
        data->bsdf_over_pdf *= curve_factor * (weight * prob_selected_inv);
    } else {
        const float nk2_refl = no_refraction ? nk2 : (2.0f * kh * math::dot(layer_normal, h) - nk1);
        const color_sample w_base =
            make<color_sample>(1.0f) - weight * max(c.eval(nk1), c.eval(nk2_refl));
        data->bsdf_over_pdf *= w_base * prob_selected_inv;
    }

    if (!BSDF::calc_pdf_in_sample())
        return;

    if ((sample_layer & (use_probability(prob_layer) < 1.0f)) | (!sample_layer & (use_probability(prob_layer) > 0.0f))) {
        BSDF_pdf_data pdf_data = to_pdf_data(data);

        // calculate the PDF of the BSDF which was not selected
        BSDF::select_pdf(
            sample_layer, &pdf_data, state, base, base_normal, layer, layer_normal_unoriented);

        // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
        if (sample_layer)
            data->pdf = pdf_data.pdf + prob_layer * (data->pdf - pdf_data.pdf);
        else
            data->pdf = data->pdf + prob_layer * (pdf_data.pdf - data->pdf);
    }
}

template <typename Curve_eval>
BSDF_INLINE void curve_layer_evaluate(
    const Curve_eval &c,
    BSDF_evaluate_data *data,
    State *state,
    float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &layer_normal_unoriented,
    const float3 &base_normal,
    const color_sample &inherited_weight,
    const backscatter_modifier backscatter)
{
    weight = math::saturate(weight);

    float3 layer_normal, geometry_normal;
    get_oriented_normals(
        layer_normal, geometry_normal, layer_normal_unoriented, state->geometry_normal(), data->k1);

    const float nk1 = math::saturate(math::dot(data->k1, layer_normal));

    pdf_sample prob_layer = weight * c.estimate(nk1);
    prob_layer = adapt_layer_prob_for_allowed_mode(data, layer, base, prob_layer);
    if (use_probability(prob_layer) < 0.0f) {
        absorb(data);
        return;
    }

    const bool transmission = math::dot(data->k2, geometry_normal) < 0.0f;
    const float2 ior = c.ior();
    const bool no_refraction = (ior.x < 0.0f) || !transmission || get_material_thin_walled(state);

    const float3 k1 = apply_backscatter(data->k1, backscatter, !transmission, layer_normal, math::dot(data->k1, layer_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, layer_normal));
    const float3 h =
        compute_half_vector(
            k1, data->k2, layer_normal, ior, nk2,
            transmission, no_refraction);

    const float kh = math::abs(math::dot(k1, h));

    pdf_sample pdf = make_pdf_sample(0.0f);
    Df_flags allowed_mode = get_allowed_scatter_mode(data);
    if (layer.has_allowed_components(allowed_mode)) {
        const color_sample curve_factor = c.eval(kh);
        layer.evaluate(
            data, state, layer_normal_unoriented, weight * curve_factor * inherited_weight);
        pdf = prob_layer * data->pdf;
    }
    if (base.has_allowed_components(allowed_mode)) {
        const color_sample cf1 = c.eval(nk1);
        const float nk2_refl = no_refraction ? nk2 : (2.0f * kh * math::dot(layer_normal, h) - nk1);
        const color_sample cf2 = c.eval(nk2_refl);

        base.evaluate(
            data, state, base_normal, (1.0f - weight * max(cf1, cf2)) * inherited_weight);
        pdf += (1.0f - prob_layer) * data->pdf;
    }
    data->pdf = pdf;
}

template <typename Curve_eval>
BSDF_INLINE void curve_layer_auxiliary(
    const Curve_eval &c,
    BSDF_auxiliary_data *data,
    State *state,
    float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &layer_normal_unoriented,
    const float3 &base_normal,
    const color_sample &inherited_weight)
{
    weight = math::saturate(weight);

    float3 layer_normal, geometry_normal;
    get_oriented_normals(
        layer_normal, geometry_normal, layer_normal_unoriented, state->geometry_normal(), data->k1);

    // assuming perfect reflection
    const float nk1 = math::saturate(math::dot(data->k1, layer_normal));
    const color_sample curve_factor = weight * c.eval(nk1);

    Df_flags allowed_mode = get_allowed_scatter_mode(data);
    if (layer.has_allowed_components(allowed_mode)) {
        layer.auxiliary(data, state, layer_normal_unoriented, curve_factor * inherited_weight);
    }
    if (base.has_allowed_components(allowed_mode)) {
        base.auxiliary(data, state, base_normal, (1.0f - curve_factor) * inherited_weight);
    }
}

template <typename Curve_eval>
BSDF_INLINE void curve_layer_pdf(
    const Curve_eval &c,
    BSDF_pdf_data *data,
    State *state,
    float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &layer_normal_unoriented,
    const float3 &base_normal)
{
    weight = math::saturate(weight);

    float3 layer_normal, geometry_normal;
    get_oriented_normals(
        layer_normal, geometry_normal, layer_normal_unoriented, state->geometry_normal(), data->k1);

    const float nk1 = math::saturate(math::dot(data->k1, layer_normal));
    pdf_sample prob_layer = weight * c.estimate(nk1);
    prob_layer = adapt_layer_prob_for_allowed_mode(data, layer, base, prob_layer);
    if (use_probability(prob_layer) < 0.0f) {
        absorb(data);
        return;
    }

    pdf_sample pdf = make_pdf_sample(0.0f);
    if (use_probability(prob_layer) > 0.0f) {
        layer.pdf(data, state, layer_normal_unoriented);
        pdf = prob_layer * data->pdf;
    }
    if (use_probability(prob_layer) < 1.0f) {
        base.pdf(data, state, base_normal);
        pdf += (1.0f - prob_layer) * data->pdf;
    }
    data->pdf = pdf;
}

/////////////////////////////////////////////////////////////////////
// bsdf fresnel_layer(
//     float   ior,
//     float   weight = 1.0,
//     bsdf    layer  = bsdf(),
//     bsdf    base   = bsdf(),
//     float3  normal = state::normal(),
//     backscatter_modifier backscatter = backscatter_none
// )
/////////////////////////////////////////////////////////////////////

class Fresnel_curve_eval {
public:
    BSDF_INLINE
    Fresnel_curve_eval(const float2 &ior) :
        m_eta(ior.y / ior.x), m_ior(ior) {
    }

    BSDF_INLINE pdf_sample estimate(const float cosine) const {
        return make<pdf_sample>(ior_fresnel(m_eta, cosine));
    }

    BSDF_INLINE color_sample eval(const float cosine) const {
        const float f = ior_fresnel(m_eta, cosine);
        return make<color_sample>(f);
    }

    BSDF_INLINE float2 ior() const {
        return m_ior;
    }

private:
    float m_eta;
    float2 m_ior;
};

BSDF_API void fresnel_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float ior,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const float2 mat_ior = process_ior_fresnel_layer(data, state, ior);
    const Fresnel_curve_eval c(mat_ior);
    curve_layer_sample(
        c, data, state, weight, layer, base, adapted_normal, inherited_normal, backscatter);
}

BSDF_API void fresnel_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float ior,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const float2 mat_ior = process_ior_fresnel_layer(data, state, ior);
    const Fresnel_curve_eval c(mat_ior);
    curve_layer_evaluate(
        c, data, state, weight, layer, base,
        adapted_normal, inherited_normal, inherited_weight, backscatter);
}

BSDF_API void fresnel_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float ior,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const float2 mat_ior = process_ior_fresnel_layer(data, state, ior);
    const Fresnel_curve_eval c(mat_ior);
    curve_layer_pdf(
        c, data, state, weight, layer, base, adapted_normal, inherited_normal);
}

BSDF_API void fresnel_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float ior,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const float2 mat_ior = process_ior_fresnel_layer(data, state, ior);
    const Fresnel_curve_eval c(mat_ior);
    curve_layer_auxiliary(
        c, data, state, weight, layer, base,
        adapted_normal, inherited_normal, inherited_weight);
}


/////////////////////////////////////////////////////////////////////
// bsdf thin_film(
//     float coating_thickness,
//     color coating_ior,
//     bsdf base = fresnel_layer(
//         float                ior,
//         float                weight      = 1.0,
//         bsdf                 layer       = bsdf(),
//         bsdf                 base        = bsdf(),
//         float3               normal      = state::normal(),
//         backscatter_modifier backscatter = backscatter_none
//     )
// )
/////////////////////////////////////////////////////////////////////

class Thin_film_fresnel_curve_eval {
public:
    BSDF_INLINE
    Thin_film_fresnel_curve_eval(State *state, const float coating_thickness, const color_sample coating_ior, const float2 &ior) :
#ifdef MDL_DF_SPECTRAL_ENABLE
        m_lambda(state->get_wavelengths()),
#endif
        m_coating_thickness(coating_thickness), m_coating_ior(coating_ior), m_ior(ior) {
    }

    BSDF_INLINE pdf_sample estimate(const float cosine) const {
        if (m_coating_thickness <= 0.0f || average(m_coating_ior) == 1.0f) {
            // ignore thin_film
            return make<pdf_sample>(ior_fresnel(m_ior.y / m_ior.x, cosine));
        }
        return create_probability(eval(cosine));
    }

    BSDF_INLINE color_sample eval(const float cosine) const {
        if (m_coating_thickness <= 0.0f || average(m_coating_ior) == 1.0f) {
            // ignore thin_film
            const float f = ior_fresnel(m_ior.y / m_ior.x, cosine);
            return make<color_sample>(f);
        }
        return thin_film_factor(
#ifdef MDL_DF_SPECTRAL_ENABLE
                m_lambda,
#endif
            m_coating_thickness,
            m_coating_ior,
            make<color_sample>(m_ior.y),
            make<color_sample>(0.0f),
            make<color_sample>(m_ior.x),
            cosine);
     }

    BSDF_INLINE float2 ior() const {
        return m_ior;
    }

private:
#ifdef MDL_DF_SPECTRAL_ENABLE
    color_sample m_lambda;
#endif
    float m_coating_thickness;
    color_sample m_coating_ior;
    float2 m_ior;
};

BSDF_API void thin_film_fresnel_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float ior,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const float2 mat_ior = process_ior_fresnel_layer(data, state, ior);
    const Thin_film_fresnel_curve_eval c(state, coating_thickness, coating_ior, mat_ior);
    curve_layer_sample(
        c, data, state, weight, layer, base, adapted_normal, inherited_normal, backscatter);
}

BSDF_API void thin_film_fresnel_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float ior,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const float2 mat_ior = process_ior_fresnel_layer(data, state, ior);
    const Thin_film_fresnel_curve_eval c(state, coating_thickness, coating_ior, mat_ior);
    curve_layer_evaluate(
        c, data, state, weight, layer, base,
        adapted_normal, inherited_normal, inherited_weight, backscatter);
}

BSDF_API void thin_film_fresnel_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float ior,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const float2 mat_ior = process_ior_fresnel_layer(data, state, ior);
    const Thin_film_fresnel_curve_eval c(state, coating_thickness, coating_ior, mat_ior);
    curve_layer_pdf(
        c, data, state, weight, layer, base, adapted_normal, inherited_normal);
}

BSDF_API void thin_film_fresnel_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float ior,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const float2 mat_ior = process_ior_fresnel_layer(data, state, ior);
    const Thin_film_fresnel_curve_eval c(state, coating_thickness, coating_ior, mat_ior);
    curve_layer_auxiliary(
        c, data, state, weight, layer, base,
        adapted_normal, inherited_normal, inherited_weight);
}

/////////////////////////////////////////////////////////////////////
// bsdf color_fresnel_layer(
//     color                ior,
//     color                weight      = 1.0,
//     bsdf                 layer       = bsdf(),
//     bsdf                 base        = bsdf(),
//     float3               normal      = state::normal(),
//     backscatter_modifier backscatter = backscatter_none
// )
/////////////////////////////////////////////////////////////////////

class Color_fresnel_curve_eval {
public:
    BSDF_INLINE
    Color_fresnel_curve_eval(const color_sample &eta, const color_sample &weight, const float2 &ior) :
        m_eta(eta), m_weight(saturate(weight)), m_ior(ior) {
    }

    BSDF_INLINE pdf_sample estimate(const float cosine) const {
        return create_probability(eval(cosine));
    }

    BSDF_INLINE color_sample eval(const float cosine) const {
        return m_weight * ior_fresnel(m_eta, cosine);
    }

    BSDF_INLINE float2 ior() const {
        return m_ior;
    }

private:
    color_sample m_eta;
    color_sample m_weight;
    float2 m_ior;
};

BSDF_API void color_fresnel_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Color_fresnel_ior mat_ior = process_ior_color_fresnel_layer(data, state, ior);
    const Color_fresnel_curve_eval c(mat_ior.eta, weight, mat_ior.ior);
    curve_layer_sample(
        c, data, state, 1.0f, layer, base, adapted_normal, inherited_normal, backscatter);
}

BSDF_API void color_fresnel_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &ior,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Color_fresnel_ior mat_ior = process_ior_color_fresnel_layer(data, state, ior);
    const Color_fresnel_curve_eval c(mat_ior.eta, weight, mat_ior.ior);
    curve_layer_evaluate(
        c, data, state, 1.0f, layer, base,
        adapted_normal, inherited_normal, inherited_weight, backscatter);
}

BSDF_API void color_fresnel_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Color_fresnel_ior mat_ior = process_ior_color_fresnel_layer(data, state, ior);
    const Color_fresnel_curve_eval c(mat_ior.eta, weight, mat_ior.ior);
    curve_layer_pdf(
        c, data, state, 1.0f, layer, base, adapted_normal, inherited_normal);
}

BSDF_API void color_fresnel_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &ior,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Color_fresnel_ior mat_ior = process_ior_color_fresnel_layer(data, state, ior);
    const Color_fresnel_curve_eval c(mat_ior.eta, weight, mat_ior.ior);
    curve_layer_auxiliary(
        c, data, state, 1.0f, layer, base,
        adapted_normal, inherited_normal, inherited_weight);
}

/////////////////////////////////////////////////////////////////////
// bsdf thin_film(
//     float coating_thickness,
//     color coating_ior,
//     base = color_fresnel_layer(
//         color                ior,
//         color                weight      = 1.0,
//         bsdf                 layer       = bsdf(),
//         bsdf                 base        = bsdf(),
//         float3               normal      = state::normal(),
//         backscatter_modifier backscatter = backscatter_none
//     )
// )
/////////////////////////////////////////////////////////////////////

class Thin_film_color_fresnel_curve_eval {
public:
    BSDF_INLINE
    Thin_film_color_fresnel_curve_eval(
        State *state,
        const color_sample &weight,
        const float coating_thickness,
        const color_sample &coating_ior,
        const color_sample &ior1,
        const color_sample &ior2,
        const float2 &ior) :
#ifdef MDL_DF_SPECTRAL_ENABLE
        m_lambda(state->get_wavelengths()),
#endif
        m_weight(saturate(weight)), m_coating_thickness(coating_thickness), m_coating_ior(coating_ior),
        m_base_ior(ior2), m_incoming_ior(ior1), m_ior(ior) {
    }

    BSDF_INLINE pdf_sample estimate(const float cosine) const {
        return create_probability(eval(cosine));
    }

    BSDF_INLINE color_sample eval(const float cosine) const {
        return m_weight * thin_film_factor(
#ifdef MDL_DF_SPECTRAL_ENABLE
                m_lambda,
#endif
                m_coating_thickness, m_coating_ior, m_base_ior, make<color_sample>(0.0f), m_incoming_ior, cosine);
    }

    BSDF_INLINE float2 ior() const {
        return m_ior;
    }

private:
#ifdef MDL_DF_SPECTRAL_ENABLE
    color_sample m_lambda;
#endif
    float m_coating_thickness;
    color_sample m_coating_ior;
    color_sample m_base_ior;
    color_sample m_incoming_ior;
    color_sample m_weight;
    float2 m_ior;
};

BSDF_API void thin_film_color_fresnel_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Thin_film_color_fresnel_ior mat_ior = process_ior_thin_film_color_fresnel_layer(data, state, ior);
    const Thin_film_color_fresnel_curve_eval c(state, weight, coating_thickness, coating_ior, mat_ior.ior1, mat_ior.ior2, mat_ior.ior);
    curve_layer_sample(
        c, data, state, 1.0f, layer, base, adapted_normal, inherited_normal, backscatter);
}

BSDF_API void thin_film_color_fresnel_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &ior,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Thin_film_color_fresnel_ior mat_ior = process_ior_thin_film_color_fresnel_layer(data, state, ior);
    const Thin_film_color_fresnel_curve_eval c(state, weight, coating_thickness, coating_ior, mat_ior.ior1, mat_ior.ior2, mat_ior.ior);
    curve_layer_evaluate(
        c, data, state, 1.0f, layer, base,
        adapted_normal, inherited_normal, inherited_weight, backscatter);
}

BSDF_API void thin_film_color_fresnel_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &ior,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Thin_film_color_fresnel_ior mat_ior = process_ior_thin_film_color_fresnel_layer(data, state, ior);
    const Thin_film_color_fresnel_curve_eval c(state, weight, coating_thickness, coating_ior, mat_ior.ior1, mat_ior.ior2, mat_ior.ior);
    curve_layer_pdf(
        c, data, state, 1.0f, layer, base, adapted_normal, inherited_normal);
}

BSDF_API void thin_film_color_fresnel_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &ior,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Thin_film_color_fresnel_ior mat_ior = process_ior_thin_film_color_fresnel_layer(data, state, ior);
    const Thin_film_color_fresnel_curve_eval c(state, weight, coating_thickness, coating_ior, mat_ior.ior1, mat_ior.ior2, mat_ior.ior);
    curve_layer_auxiliary(
        c, data, state, 1.0f, layer, base,
        adapted_normal, inherited_normal, inherited_weight);
}

/////////////////////////////////////////////////////////////////////
// bsdf custom_curve_layer(
//     float                normal_reflectivity,
//     float                grazing_reflectivity = 1.0,
//     float                exponent             = 5.0,
//     float                weight               = 1.0,
//     bsdf                 layer                = bsdf(),
//     bsdf                 base                 = bsdf(),
//     float3               normal               = state::normal(),
//     backscatter_modifier backscatter          = backscatter_none
// )
/////////////////////////////////////////////////////////////////////

class Custom_curve_eval {
public:
    BSDF_INLINE
    Custom_curve_eval(
        const float r0, const float r90, const float exponent) :
        m_r0(math::saturate(r0)), m_r90(math::saturate(r90)), m_exponent(math::max(exponent, 0.0f)) {
    }

    BSDF_INLINE pdf_sample estimate(const float cosine) const {
        return make<pdf_sample>(custom_curve_factor(cosine, m_exponent, m_r0, m_r90));
    }

    BSDF_INLINE color_sample eval(const float cosine) const {
        const float f = custom_curve_factor(cosine, m_exponent, m_r0, m_r90);
        return make<color_sample>(f);
    }

    BSDF_INLINE float2 ior() const {
        return make<float2>(-1.0f);
    }

private:
    float m_r0, m_r90, m_exponent;
};

BSDF_API void custom_curve_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float normal_reflectivity,
    const float grazing_reflectivity,
    const float exponent,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Custom_curve_eval c(normal_reflectivity, grazing_reflectivity, exponent);
    curve_layer_sample(c, data, state, weight, layer, base, adapted_normal, inherited_normal, backscatter);
}

BSDF_API void custom_curve_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float normal_reflectivity,
    const float grazing_reflectivity,
    const float exponent,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Custom_curve_eval c(normal_reflectivity, grazing_reflectivity, exponent);
    curve_layer_evaluate(
        c, data, state, weight, layer, base,
        adapted_normal, inherited_normal, inherited_weight, backscatter);
}

BSDF_API void custom_curve_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float normal_reflectivity,
    const float grazing_reflectivity,
    const float exponent,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Custom_curve_eval c(normal_reflectivity, grazing_reflectivity, exponent);
    curve_layer_pdf(
        c, data, state, weight, layer, base, adapted_normal, inherited_normal);
}


BSDF_API void custom_curve_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float normal_reflectivity,
    const float grazing_reflectivity,
    const float exponent,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Custom_curve_eval c(normal_reflectivity, grazing_reflectivity, exponent);
    curve_layer_auxiliary(
        c, data, state, weight, layer, base,
        adapted_normal, inherited_normal, inherited_weight);
}


/////////////////////////////////////////////////////////////////////
// bsdf thin_film(
//     float coating_thickness,
//     color coating_ior,
//     base = custom_curve_layer(
//         float                normal_reflectivity,
//         float                grazing_reflectivity = 1.0,
//         float                exponent             = 5.0,
//         float                weight               = 1.0,
//         bsdf                 layer                = bsdf(),
//         bsdf                 base                 = bsdf(),
//         float3               normal               = state::normal(),
//         backscatter_modifier backscatter          = backscatter_none
//     )
// )
/////////////////////////////////////////////////////////////////////

template<typename Data>
class Thin_film_custom_curve_eval {
public:
    BSDF_INLINE
    Thin_film_custom_curve_eval(
        Data *data,
        State *state,
        const color_sample &r0, const color_sample &r90, const float exponent,
        const float coating_thickness,
        const color_sample &coating_ior,
        const color_sample &weight = make<color_sample>(1.0f),
        const color_sample &f82_factor = make<color_sample>(1.0f)) :
#ifdef MDL_DF_SPECTRAL_ENABLE
        m_lambda(state->get_wavelengths()),
#endif
        m_r0(saturate(r0)),
        m_r90(saturate(r90)),
        m_coating_ior(max(coating_ior, make<color_sample>(0.0f))),
        m_exponent(math::max(exponent, 0.0f)),
        m_coating_thickness(coating_thickness),
        m_weight(weight),
        m_f82(saturate(f82_factor)) {
        if (m_coating_thickness > 0.0f) {
            const color_sample ior = schlick_to_dielectric_fresnel(m_r0);
            const Color_fresnel_ior mat_ior = process_ior_color_fresnel_layer(data, state, ior);
            m_eta = mat_ior.eta;
            m_incoming_ior = mat_ior.ior.x;
        }
    }

    BSDF_INLINE pdf_sample estimate(const float cosine) const {
        return create_probability(eval(cosine));
    }

    BSDF_INLINE color_sample eval(const float cosine) const {
        color_sample result = generalized_custom_curve_factor(cosine, m_exponent, m_r0, m_r90, m_f82);

        if (m_coating_thickness > 0.0f) {
            const color_sample uncoated_fresnel = ior_fresnel(m_eta, cosine);
            const color_sample coated_fresnel = thin_film_factor(
#ifdef MDL_DF_SPECTRAL_ENABLE
                m_lambda,
#endif
                m_coating_thickness, m_coating_ior, m_eta * m_incoming_ior, make<color_sample>(0.0f), make<color_sample>(m_incoming_ior), cosine);

            result = apply_coating_color_shift(result, coated_fresnel, uncoated_fresnel);
        }
        return result * m_weight;
    }

    BSDF_INLINE float2 ior() const {
        return make<float2>(-1.0f);
    }

private:
#ifdef MDL_DF_SPECTRAL_ENABLE
    color_sample m_lambda;
#endif
    color_sample m_r0, m_r90, m_eta, m_coating_ior, m_weight, m_f82;
    float m_exponent, m_coating_thickness, m_incoming_ior;
};

BSDF_API void thin_film_custom_curve_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float normal_reflectivity,
    const float grazing_reflectivity,
    const float exponent,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Thin_film_custom_curve_eval<BSDF_sample_data> c(data, state, make<color_sample>(normal_reflectivity), make<color_sample>(grazing_reflectivity), exponent, coating_thickness, coating_ior);
    curve_layer_sample(c, data, state, weight, layer, base, adapted_normal, inherited_normal, backscatter);
}

BSDF_API void thin_film_custom_curve_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float normal_reflectivity,
    const float grazing_reflectivity,
    const float exponent,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Thin_film_custom_curve_eval<BSDF_evaluate_data> c(data, state, make<color_sample>(normal_reflectivity), make<color_sample>(grazing_reflectivity), exponent, coating_thickness, coating_ior);
    curve_layer_evaluate(
        c, data, state, weight, layer, base,
        adapted_normal, inherited_normal, inherited_weight, backscatter);
}

BSDF_API void thin_film_custom_curve_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float normal_reflectivity,
    const float grazing_reflectivity,
    const float exponent,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Thin_film_custom_curve_eval<BSDF_pdf_data> c(data, state, make<color_sample>(normal_reflectivity), make<color_sample>(grazing_reflectivity), exponent, coating_thickness, coating_ior);
    curve_layer_pdf(
        c, data, state, weight, layer, base, adapted_normal, inherited_normal);
}


BSDF_API void thin_film_custom_curve_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float normal_reflectivity,
    const float grazing_reflectivity,
    const float exponent,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Thin_film_custom_curve_eval<BSDF_auxiliary_data> c(data, state, make<color_sample>(normal_reflectivity), make<color_sample>(grazing_reflectivity), exponent, coating_thickness, coating_ior);
    curve_layer_auxiliary(
        c, data, state, weight, layer, base,
        adapted_normal, inherited_normal, inherited_weight);
}


/////////////////////////////////////////////////////////////////////
// bsdf color_custom_curve_layer(
//     color                normal_reflectivity,
//     color                grazing_reflectivity = color(1.0),
//     color                f82_factor           = color(1.0),
//     float                exponent             = 5.0,
//     color                weight               = color(1.0),
//     bsdf                 layer                = bsdf(),
//     bsdf                 base                 = bsdf(),
//     float3               normal               = state::normal(),
//     backscatter_modifier backscatter          = backscatter_none
// )
/////////////////////////////////////////////////////////////////////

class Color_custom_curve_eval {
public:
    BSDF_INLINE
    Color_custom_curve_eval(
        const color_sample &r0, const color_sample &r90, const color_sample &weight, const float exponent,
        const color_sample f82) :
        m_r0(saturate(r0)),
        m_r90(saturate(r90)),
        m_f82(saturate(f82)),
        m_weight(saturate(weight)),
        m_exponent(math::max(exponent, 0.0f)) {
    }

    BSDF_INLINE pdf_sample estimate(const float cosine) const {
        return create_probability(eval(cosine));
    }

    BSDF_INLINE color_sample  eval(const float cosine) const {
        return m_weight * generalized_custom_curve_factor(cosine, m_exponent, m_r0, m_r90, m_f82);
    }

    BSDF_INLINE float2 ior() const {
        return make<float2>(-1.0f);
    }

private:
    color_sample m_r0, m_r90, m_f82, m_weight;
    float m_exponent;
};

BSDF_API void color_custom_curve_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_reflectivity,
    const color_sample &grazing_reflectivity,
    const color_sample &f82_factor,
    const float exponent,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Color_custom_curve_eval c(
        normal_reflectivity, grazing_reflectivity, weight, exponent, f82_factor);
    curve_layer_sample(c, data, state, 1.0f, layer, base, adapted_normal, inherited_normal, backscatter);
}

BSDF_API void color_custom_curve_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &normal_reflectivity,
    const color_sample &grazing_reflectivity,
    const color_sample &f82_factor,
    const float exponent,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Color_custom_curve_eval c(
        normal_reflectivity, grazing_reflectivity, weight, exponent, f82_factor);
    curve_layer_evaluate(
        c, data, state, 1.0f, layer, base,
        adapted_normal, inherited_normal, inherited_weight, backscatter);
}

BSDF_API void color_custom_curve_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_reflectivity,
    const color_sample &grazing_reflectivity,
    const color_sample &f82_factor,
    const float exponent,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Color_custom_curve_eval c(
        normal_reflectivity, grazing_reflectivity, weight, exponent, f82_factor);
    curve_layer_pdf(
        c, data, state, 1.0f, layer, base, adapted_normal, inherited_normal);
}

BSDF_API void color_custom_curve_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &normal_reflectivity,
    const color_sample &grazing_reflectivity,
    const color_sample &f82_factor,
    const float exponent,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Color_custom_curve_eval c(
        normal_reflectivity, grazing_reflectivity, weight, exponent, f82_factor);
    curve_layer_auxiliary(
        c, data, state, 1.0f, layer, base,
        adapted_normal, inherited_normal, inherited_weight);
}


/////////////////////////////////////////////////////////////////////
// bsdf thin_film(
//     float coating_thickness,
//     color coating_ior,
//     base = color_custom_curve_layer(
//         color                normal_reflectivity,
//         color                grazing_reflectivity = color(1.0),
//         float                exponent             = 5.0,
//         color                weight               = color(1.0),
//         bsdf                 layer                = bsdf(),
//         bsdf                 base                 = bsdf(),
//         float3               normal               = state::normal(),
//         backscatter_modifier backscatter          = backscatter_none
//     )
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void thin_film_color_custom_curve_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_reflectivity,
    const color_sample &grazing_reflectivity,
    const color_sample &f82_factor,
    const float exponent,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Thin_film_custom_curve_eval<BSDF_sample_data> c(
        data, state, normal_reflectivity, grazing_reflectivity, exponent, coating_thickness,
        coating_ior, saturate(weight), f82_factor);
    curve_layer_sample(c, data, state, 1.0f, layer, base, adapted_normal, inherited_normal, backscatter);
}

BSDF_API void thin_film_color_custom_curve_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &normal_reflectivity,
    const color_sample &grazing_reflectivity,
    const color_sample &f82_factor,
    const float exponent,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Thin_film_custom_curve_eval<BSDF_evaluate_data> c(
        data, state, normal_reflectivity, grazing_reflectivity, exponent, coating_thickness,
        coating_ior, saturate(weight), f82_factor);
    curve_layer_evaluate(
        c, data, state, 1.0f, layer, base,
        adapted_normal, inherited_normal, inherited_weight, backscatter);
}

BSDF_API void thin_film_color_custom_curve_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &normal_reflectivity,
    const color_sample &grazing_reflectivity,
    const color_sample &f82_factor,
    const float exponent,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Thin_film_custom_curve_eval<BSDF_pdf_data> c(
        data, state, normal_reflectivity, grazing_reflectivity, exponent, coating_thickness,
        coating_ior, saturate(weight), f82_factor);
    curve_layer_pdf(
        c, data, state, 1.0f, layer, base, adapted_normal, inherited_normal);
}

BSDF_API void thin_film_color_custom_curve_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample &normal_reflectivity,
    const color_sample &grazing_reflectivity,
    const color_sample &f82_factor,
    const float exponent,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter,
    const float coating_thickness,
    const color_sample &coating_ior)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Thin_film_custom_curve_eval<BSDF_auxiliary_data> c(
        data, state, normal_reflectivity, grazing_reflectivity, exponent, coating_thickness,
        coating_ior, saturate(weight), f82_factor);
    curve_layer_auxiliary(
        c, data, state, 1.0f, layer, base,
        adapted_normal, inherited_normal, inherited_weight);
}

// TODO SPECTRAL: For measured curved curve_values can be spectral or only RGB (float3)???

/////////////////////////////////////////////////////////////////////
// bsdf measured_curve_layer(
//     color[<N>]           curve_values,
//     float                weight               = 1.0,
//     bsdf                 layer                = bsdf(),
//     bsdf                 base                 = bsdf(),
//     float3               normal               = state::normal(),
//     backscatter_modifier backscatter          = backscatter_none,
// )
/////////////////////////////////////////////////////////////////////

// The HLSL backend does not support storing pointers, so we cannot use the
// templated curve_layer functions, but need to duplicate their code.
#if 0

class Measured_curve_eval {
public:
    Measured_curve_eval(
        const color_sample *const values, const unsigned int num_values) :
        m_values(values), m_num_values(num_values) {
    }

    pdf_sample estimate(const float cosine) const {
        return create_probability(eval(cosine));
    }

    color_sample eval(const float cosine) const {
        if (m_num_values == 0)
            return make<color_sample>(0.0f);
        else
            return saturate(measured_curve_factor(cosine, m_values, m_num_values));
    }

    float2 ior() const {
        return make<float2>(-1.0f);
    }
private:
    const color_sample *m_values;
    unsigned int m_num_values;
};

BSDF_API void measured_curve_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Measured_curve_eval c(curve_values, num_curve_values);
    curve_layer_sample(c, data, state, weight, layer, base, adapted_normal, inherited_normal, backscatter);
}

BSDF_API void measured_curve_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Measured_curve_eval c(curve_values, num_curve_values);
    curve_layer_evaluate(
        c, data, state, weight, layer, base,
        adapted_normal, inherited_normal, inherited_weight, backscatter);
}

BSDF_API void measured_curve_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Measured_curve_eval c(curve_values, num_curve_values);
    curve_layer_pdf(
        c, data, state, weight, layer, base, adapted_normal, inherited_normal);
}

BSDF_API void measured_curve_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Measured_curve_eval c(curve_values, num_curve_values);
    curve_layer_auxiliary(
        c, data, state, weight, layer, base,
        shading_normal, adapted_normal, geometry_normal, inherited_weight);
}

#else

BSDF_API void measured_curve_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &base_normal,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    float3 layer_normal, geometry_normal;
    get_oriented_normals(
        layer_normal, geometry_normal, adapted_normal, state->geometry_normal(), data->k1);

    weight = math::saturate(weight);

    const float nk1 = math::saturate(math::dot(data->k1, layer_normal));
    const pdf_sample estimated_curve_factor = measured_curve_factor_estimate(nk1, curve_values, num_curve_values);

    const bool no_base = base.is_black();

    pdf_sample prob_layer = no_base ? make<pdf_sample>(1.0f) : estimated_curve_factor * weight;
    float prob_selected_inv;
    bool sample_layer;
    if (!decide_sampling_and_update_random_number(
            data, no_base || (data->xi.z < use_probability(prob_layer)), layer, base,
            &prob_layer, &prob_selected_inv, &sample_layer)) {
        absorb(data);
        return;
    }

    BSDF::select_sample(sample_layer, data, state, layer, adapted_normal, base, base_normal);

    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    const bool is_reflection = (data->event_type & BSDF_EVENT_REFLECTION) != 0;
    const float3 k1 = apply_backscatter(data->k1, backscatter, is_reflection, layer_normal, math::dot(data->k1, layer_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, layer_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, layer_normal, nk2,
        !is_reflection);

    if (sample_layer) {
        const float kh = math::abs(math::dot(k1, h));
        const color_sample curve_factor = measured_curve_factor_eval(kh, curve_values, num_curve_values);
        data->bsdf_over_pdf *= curve_factor * (weight * prob_selected_inv);
    } else {
        const color_sample w_base =
            make<color_sample>(1.0f) - weight * max(
                measured_curve_factor_eval(nk1, curve_values, num_curve_values),
                measured_curve_factor_eval(nk2, curve_values, num_curve_values));
        data->bsdf_over_pdf *= w_base * prob_selected_inv;
    }

    if (!BSDF::calc_pdf_in_sample())
        return;

    if ((sample_layer & (use_probability(prob_layer) < 1.0f)) | (!sample_layer & (use_probability(prob_layer) > 0.0f))) {
        BSDF_pdf_data pdf_data = to_pdf_data(data);

        // calculate the PDF of the BSDF which was not selected
        BSDF::select_pdf(sample_layer, &pdf_data, state, base, base_normal, layer, adapted_normal);

        // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
        if (sample_layer)
            data->pdf = pdf_data.pdf + prob_layer * (data->pdf - pdf_data.pdf);
        else
            data->pdf = data->pdf + prob_layer * (pdf_data.pdf - data->pdf);
    }
}

BSDF_API void measured_curve_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &base_normal,
    const color_sample &inherited_weight,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    float3 layer_normal, geometry_normal;
    get_oriented_normals(
        layer_normal, geometry_normal, adapted_normal, state->geometry_normal(), data->k1);

    weight = math::saturate(weight);

    const float nk1 = math::saturate(math::dot(data->k1, layer_normal));

    pdf_sample prob_layer = weight * measured_curve_factor_estimate(
        nk1, curve_values, num_curve_values);
    prob_layer = adapt_layer_prob_for_allowed_mode(data, layer, base, prob_layer);
    if (use_probability(prob_layer) < 0.0f) {
        absorb(data);
        return;
    }

    const float nk2 = math::abs(math::dot(data->k2, layer_normal));

    pdf_sample pdf = make_pdf_sample(0.0f);
    Df_flags allowed_mode = get_allowed_scatter_mode(data);
    if (layer.has_allowed_components(allowed_mode)) {
        const bool backside_eval = math::dot(data->k2, geometry_normal) < 0.0f;
        const float3 k1 = apply_backscatter(data->k1, backscatter, !backside_eval, layer_normal, math::dot(data->k1, layer_normal), true);
        const float3 h = compute_half_vector(
            k1, data->k2, layer_normal, nk2, backside_eval);
        const float kh = math::abs(math::dot(k1, h));
        const color_sample curve_factor = measured_curve_factor_eval(kh, curve_values, num_curve_values);

        layer.evaluate(data, state, adapted_normal, (weight * curve_factor) * inherited_weight);
        pdf = prob_layer * data->pdf;
    }
    if (base.has_allowed_components(allowed_mode)) {
        const color_sample cf1 = measured_curve_factor_eval(nk1, curve_values, num_curve_values);
        const color_sample cf2 = measured_curve_factor_eval(nk2, curve_values, num_curve_values);
        base.evaluate(
            data, state, base_normal, (1.0f - weight * max(cf1, cf2)) * inherited_weight);
        pdf += (1.0f - prob_layer) * data->pdf;
    }
    data->pdf = pdf;
}

BSDF_API void measured_curve_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &base_normal,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    float3 layer_normal, geometry_normal;
    get_oriented_normals(
        layer_normal, geometry_normal, adapted_normal, state->geometry_normal(), data->k1);

    weight = math::saturate(weight);

    const float nk1 = math::saturate(math::dot(data->k1, layer_normal));
    pdf_sample prob_layer = weight * measured_curve_factor_estimate(nk1, curve_values, num_curve_values);
    prob_layer = adapt_layer_prob_for_allowed_mode(data, layer, base, prob_layer);
    if (use_probability(prob_layer) < 0.0f) {
        absorb(data);
        return;
    }

    pdf_sample pdf = make_pdf_sample(0.0f);
    if (use_probability(prob_layer) > 0.0f) {
        layer.pdf(data, state, adapted_normal);
        pdf = prob_layer * data->pdf;
    }
    if (use_probability(prob_layer) < 1.0f) {
        base.pdf(data, state, base_normal);
        pdf += (1.0f - prob_layer) * data->pdf;
    }
    data->pdf = pdf;
}

BSDF_API void measured_curve_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &base_normal,
    const color_sample &inherited_weight,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    float weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    float3 layer_normal, geometry_normal;
    get_oriented_normals(
        layer_normal, geometry_normal, adapted_normal, state->geometry_normal(), data->k1);

    weight = math::saturate(weight);

    // assuming perfect reflection
    const float nk1 = math::saturate(math::dot(data->k1, layer_normal));
    const color_sample curve_factor = weight * measured_curve_factor_eval(nk1, curve_values, num_curve_values);

    Df_flags allowed_mode = get_allowed_scatter_mode(data);
    if (layer.has_allowed_components(allowed_mode)) {
        layer.auxiliary(data, state, adapted_normal, curve_factor * inherited_weight);
    }
    if (base.has_allowed_components(allowed_mode)) {
        base.auxiliary(data, state, base_normal, (1.0f - curve_factor) * inherited_weight);
    }
}

#endif


/////////////////////////////////////////////////////////////////////
// bsdf color_measured_curve_layer(
//     color[<N>]           curve_values,
//     color                weight               = color(1.0),
//     bsdf                 layer                = bsdf(),
//     bsdf                 base                 = bsdf(),
//     float3               normal               = state::normal(),
//     backscatter_modifier backscatter          = backscatter_none
// )
/////////////////////////////////////////////////////////////////////

// The HLSL backend does not support storing pointers, so we cannot use the
// templated curve_layer functions, but need to duplicate their code.
#if 0

class Color_measured_curve_eval {
public:
    Color_measured_curve_eval(
        const color_sample *const values, const unsigned int num_values, const color_sample&weight) :
        m_values(values), m_num_values(num_values), m_weight(saturate(weight)) {
    }

    pdf_sample estimate(const float cosine) const {
        return create_probability(eval(cosine));
    }

    color_sample eval(const float cosine) const {
        if (m_num_values == 0)
            return make<color_sample>(0.0f);
        else
            return m_weight * saturate(measured_curve_factor(cosine, m_values, m_num_values));
    }

    float2 ior() const {
        return make<float2>(-1.0f);
    }
private:
    const color_sample *m_values;
    unsigned int m_num_values;
    color_sample m_weight;

};

BSDF_API void color_measured_curve_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Color_measured_curve_eval c(curve_values, num_curve_values, weight);
    curve_layer_sample(c, data, state, 1.0f, layer, base, adapted_normal, inherited_normal, backscatter);
}

BSDF_API void color_measured_curve_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float3 *curve_values,
    const unsigned int num_curve_values,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Color_measured_curve_eval c(curve_values, num_curve_values, weight);
    curve_layer_evaluate(
        c, data, state, 1.0f, layer, base,
        adapted_normal, inherited_normal, inherited_weight, backscatter);
}

BSDF_API void color_measured_curve_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Color_measured_curve_eval c(curve_values, num_curve_values, weight);
    curve_layer_pdf(
        c, data, state, 1.0f, layer, base, adapted_normal, inherited_normal);
}

BSDF_API void color_measured_curve_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const color_sample &weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    const Color_measured_curve_eval c(curve_values, num_curve_values, weight);
    curve_layer_auxiliary(
        c, data, state, 1.0f, layer, base,
        adapted_normal, inherited_normal, inherited_weight);
}


#else

BSDF_API void color_measured_curve_layer_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &base_normal,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const color_sample &color_weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    float3 layer_normal, geometry_normal;
    get_oriented_normals(
        layer_normal, geometry_normal, adapted_normal, state->geometry_normal(), data->k1);

    // weight is always used in combination with a value containing color_weight
    const float weight = 1.0f;

    const float nk1 = math::saturate(math::dot(data->k1, layer_normal));
    const pdf_sample estimated_curve_factor = color_measured_curve_factor_estimate(
        nk1, curve_values, num_curve_values, color_weight);

    const bool no_base = base.is_black();

    pdf_sample prob_layer = no_base ? make<pdf_sample>(1.0f) : estimated_curve_factor * weight;
    float prob_selected_inv;
    bool sample_layer;
    if (!decide_sampling_and_update_random_number(
            data, no_base || (data->xi.z < use_probability(prob_layer)), layer, base,
            &prob_layer, &prob_selected_inv, &sample_layer)) {
        absorb(data);
        return;
    }

    BSDF::select_sample(sample_layer, data, state, layer, adapted_normal, base, base_normal);

    if (data->event_type == BSDF_EVENT_ABSORB)
        return;

    const bool is_reflection = (data->event_type & BSDF_EVENT_REFLECTION) != 0;
    const float3 k1 = apply_backscatter(data->k1, backscatter, is_reflection, layer_normal, math::dot(data->k1, layer_normal), true);

    const float nk2 = math::abs(math::dot(data->k2, layer_normal));
    const float3 h = compute_half_vector(
        k1, data->k2, layer_normal, nk2,
        !is_reflection);

    if (sample_layer) {
        const float kh = math::abs(math::dot(k1, h));
        const color_sample curve_factor = color_measured_curve_factor_eval(
            kh, curve_values, num_curve_values, color_weight);
        data->bsdf_over_pdf *= curve_factor * weight * prob_selected_inv;
    } else {
        const color_sample w_base =
            make<color_sample>(1.0f) - weight * max(
                color_measured_curve_factor_eval(
                    nk1, curve_values, num_curve_values, color_weight),
                color_measured_curve_factor_eval(
                    nk2, curve_values, num_curve_values, color_weight));
        data->bsdf_over_pdf *= w_base * prob_selected_inv;
    }

    if (!BSDF::calc_pdf_in_sample())
        return;

    if ((sample_layer & (use_probability(prob_layer) < 1.0f)) | (!sample_layer & (use_probability(prob_layer) > 0.0f))) {
        BSDF_pdf_data pdf_data = to_pdf_data(data);

        // calculate the PDF of the BSDF which was not selected
        BSDF::select_pdf(sample_layer, &pdf_data, state, base, base_normal, layer, adapted_normal);

        // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
        if (sample_layer)
            data->pdf = pdf_data.pdf + prob_layer * (data->pdf - pdf_data.pdf);
        else
            data->pdf = data->pdf + prob_layer * (pdf_data.pdf - data->pdf);
    }
}

BSDF_API void color_measured_curve_layer_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &base_normal,
    const color_sample &inherited_weight,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const color_sample &color_weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    float3 layer_normal, geometry_normal;
    get_oriented_normals(
        layer_normal, geometry_normal, adapted_normal, state->geometry_normal(), data->k1);

    // weight is always used in combination with a value containing color_weight
    const float weight = 1.0f;

    const float nk1 = math::saturate(math::dot(data->k1, layer_normal));

    pdf_sample prob_layer = weight * color_measured_curve_factor_estimate(
        nk1, curve_values, num_curve_values, color_weight);
    prob_layer = adapt_layer_prob_for_allowed_mode(data, layer, base, prob_layer);
    if (use_probability(prob_layer) < 0.0f) {
        absorb(data);
        return;
    }

    const float nk2 = math::abs(math::dot(data->k2, layer_normal));

    pdf_sample pdf = make_pdf_sample(0.0f);
    Df_flags allowed_mode = get_allowed_scatter_mode(data);
    if (layer.has_allowed_components(allowed_mode)) {
        const bool backside_eval = math::dot(data->k2, geometry_normal) < 0.0f;
        const float3 k1 = apply_backscatter(data->k1, backscatter, !backside_eval, layer_normal, math::dot(data->k1, layer_normal), true);
        const float3 h = compute_half_vector(
            k1, data->k2, layer_normal, nk2, backside_eval);
        const float kh = math::abs(math::dot(k1, h));
        const color_sample curve_factor = color_measured_curve_factor_eval(
                kh, curve_values, num_curve_values, color_weight);

        layer.evaluate(data, state, adapted_normal, (weight * curve_factor) * inherited_weight);
        pdf = prob_layer * data->pdf;
    }
    if (base.has_allowed_components(allowed_mode)) {
        const color_sample cf1 = color_measured_curve_factor_eval(
            nk1, curve_values, num_curve_values, color_weight);
        const color_sample cf2 = color_measured_curve_factor_eval(
            nk2, curve_values, num_curve_values, color_weight);
        base.evaluate(
            data, state, base_normal, (1.0f - weight * max(cf1, cf2)) * inherited_weight);
        pdf += (1.0f - prob_layer) * data->pdf;
    }
    data->pdf = pdf;
}

BSDF_API void color_measured_curve_layer_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &base_normal,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const color_sample &color_weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    float3 layer_normal, geometry_normal;
    get_oriented_normals(
        layer_normal, geometry_normal, adapted_normal, state->geometry_normal(), data->k1);

    // weight is always used in combination with a value containing color_weight
    const float weight = 1.0f;

    const float nk1 = math::saturate(math::dot(data->k1, layer_normal));
    pdf_sample prob_layer = weight * color_measured_curve_factor_estimate(
        nk1, curve_values, num_curve_values, color_weight);
    prob_layer = adapt_layer_prob_for_allowed_mode(data, layer, base, prob_layer);
    if (use_probability(prob_layer) < 0.0f) {
        absorb(data);
        return;
    }

    pdf_sample pdf = make_pdf_sample(0.0f);
    if (use_probability(prob_layer) > 0.0f) {
        layer.pdf(data, state, adapted_normal);
        pdf = prob_layer * data->pdf;
    }
    if (use_probability(prob_layer) < 1.0f) {
        base.pdf(data, state, base_normal);
        pdf += (1.0f - prob_layer) * data->pdf;
    }
    data->pdf = pdf;
}

BSDF_API void color_measured_curve_layer_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &base_normal,
    const color_sample &inherited_weight,
    const color_sample *curve_values,
    const unsigned int num_curve_values,
    const color_sample &color_weight,
    const BSDF &layer,
    const BSDF &base,
    const float3 &normal,
    const backscatter_modifier backscatter)
{
    const float3 adapted_normal = state->adapt_normal(normal);

    float3 layer_normal, geometry_normal;
    get_oriented_normals(
        layer_normal, geometry_normal, adapted_normal, state->geometry_normal(), data->k1);

    // weight is always used in combination with a value containing color_weight
    const float weight = 1.0f;

    const float nk1 = math::saturate(math::dot(data->k1, layer_normal));
    const color_sample curve_factor = weight * color_measured_curve_factor_eval(
        nk1, curve_values, num_curve_values, color_weight);

    Df_flags allowed_mode = get_allowed_scatter_mode(data);
    if (layer.has_allowed_components(allowed_mode)) {
        layer.auxiliary(data, state, adapted_normal, curve_factor * inherited_weight);
    }
    if (base.has_allowed_components(allowed_mode)) {
        base.auxiliary(data, state, base_normal, (1.0f - curve_factor) * inherited_weight);
    }
}

#endif


/////////////////////////////////////////////////////////////////////
// df normalized/unbounded_mix(
//     df_component[<N>] components
// )
/////////////////////////////////////////////////////////////////////

template<typename TDF_sample_data, typename TDF_component, bool normalized_mix>
BSDF_INLINE void mix_df_sample(
    TDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    float w_sum = 0.0f, w_sum_all = 0.0f;
    for (unsigned int i = 0; i < num_components; ++i) {
        const float cur_weight = math::max(components[i].weight, 0.0f);
        w_sum_all += cur_weight;
        if (has_allowed_components(data, components[i].component)) {
            w_sum += cur_weight;
        }
    }

    if (w_sum <= 0.0f) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    const float inv_w_sum = 1.0f / w_sum;

    unsigned int sampled_idx;
    float prev_cdf = 0.0f;
    float p;
    for (sampled_idx = 0; ; ++sampled_idx) {
        if (!has_allowed_components(data, components[sampled_idx].component)) {
            continue;
        }

        p = math::max(components[sampled_idx].weight, 0.0f) * inv_w_sum;
        const float cdf = prev_cdf + p;
        if (data->xi.z < cdf || sampled_idx == num_components - 1) {
            data->xi.z = saturate_below_one((data->xi.z - prev_cdf) / p);
            break;
        }
        prev_cdf = cdf;
    }

    components[sampled_idx].component.sample(data, state, inherited_normal);
    if (data->event_type == 0) // BSDF_EVENT_ABSORB or EDF_NO_EMISSION or ...
        return;

    const float w_over_p = (!normalized_mix || w_sum_all < 1.0f) ? w_sum : (w_sum / w_sum_all);
    set_df_over_pdf(data, get_df_over_pdf(data) * w_over_p);

    if (!BSDF::calc_pdf_in_sample())
        return;

    data->pdf *= p;
    auto pdf_data = to_pdf_data(data);
    for (unsigned int i = 0; i < num_components; ++i) {
        if (i == sampled_idx)
            continue;

        if (!has_allowed_components(data, components[sampled_idx].component)) {
            continue;
        }

        const float q = math::max(components[i].weight, 0.0f) * inv_w_sum;
        if (q > 0.0f) {
            components[i].component.pdf(&pdf_data, state, inherited_normal);
            data->pdf += q * pdf_data.pdf;
        }
    }
}

template<typename TDF_evaluate_data, typename TDF_component, bool normalized_mix>
BSDF_INLINE void mix_df_evaluate(
    TDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    float w_sum = 0.0f, w_sum_all = 0.0f;
    for (unsigned int i = 0; i < num_components; ++i) {
        float cur_weight = math::max(components[i].weight, 0.0f);
        w_sum_all += cur_weight;
        if (has_allowed_components(data, components[i].component)) {
            w_sum += cur_weight;
        }
    }

    if (w_sum <= 0.0f) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    // the inherited_weight parameter of BSDF.evaluate() must not be modified depending
    // on the allowed components, so we use w_sum_all, which is calculated over all components,
    // for the normalization factor
    const float normalize = (normalized_mix && w_sum_all > 1.0f) ? 1.0f / w_sum_all: 1.0f;

    const float inv_w_sum = 1.0f / w_sum;

    pdf_sample pdf = make<pdf_sample>(0.0f);
    for (unsigned int i = 0; i < num_components; ++i) {
        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        const float w = math::max(components[i].weight, 0.0f);
        components[i].component.evaluate(
            data, state, inherited_normal, (w * normalize) * inherited_weight);
        pdf += data->pdf * (w * inv_w_sum);
    }

    set_cos(data, num_components == 0 ? 0.0f : get_cos(data));
    data->pdf = pdf;
}

template<typename TDF_pdf_data, typename TDF_component, bool normalized_mix>
BSDF_INLINE void mix_df_pdf(
    TDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    float w_sum = 0.0f;
    for (unsigned int i = 0; i < num_components; ++i) {
        if (has_allowed_components(data, components[i].component)) {
            w_sum += math::max(components[i].weight, 0.0f);
        }
    }

    if (w_sum <= 0.0f) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    const float inv_w_sum = 1.0f / w_sum;
    pdf_sample pdf = make<pdf_sample>(0.0f);
    for (unsigned int i = 0; i < num_components; ++i) {
        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        components[i].component.pdf(data, state, inherited_normal);
        pdf += data->pdf * math::max(components[i].weight, 0.0f) * inv_w_sum;
    }
    data->pdf = pdf;
}

template<typename TDF_auxiliary_data, typename TDF_component, bool normalized_mix>
BSDF_INLINE void mix_df_auxiliary(
    TDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    float w_sum = 0.0f, w_sum_all = 0.0f;
    for (unsigned int i = 0; i < num_components; ++i) {
        float cur_weight = math::max(components[i].weight, 0.0f);
        w_sum_all += cur_weight;
        if (has_allowed_components(data, components[i].component)) {
            w_sum += cur_weight;
        }
    }

    if (w_sum <= 0.0f) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    // the inherited_weight parameter of BSDF.auxiliary() must not be modified depending
    // on the allowed components, so we use w_sum_all, which is calculated over all components,
    // for the normalization factor
    const float normalize = (normalized_mix && w_sum > 1.0f) ? 1.0f / w_sum_all : 1.0f;

    for (unsigned int i = 0; i < num_components; ++i) {
        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        const float w = math::max(components[i].weight, 0.0f);
        components[i].component.auxiliary(
            data, state, inherited_normal, (w * normalize) * inherited_weight);
    }
}


/////////////////////////////////////////////////////////////////////
// df clamped_mix(
//     df_component[<N>] components
// )
/////////////////////////////////////////////////////////////////////

template<typename TDF_sample_data, typename TDF_component>
BSDF_INLINE void clamped_mix_df_sample(
    TDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    // The set of components to choose from may not depend on allowed components.
    // Example: [(transmit, 0.7), (reflect, 0.3), (reflect, 0.5)]
    //   The last BSDF may not appear in reflect only.
    // The relative weights between the components may also not change based on allowed components.
    // Example: [(transmit, 0.2), (reflect, 0.5), (transmit, 0.6)]
    //   reflect and transmit -> final_weight = 0.3, w_sum = 1
    //   only transmit        -> final_weight = 0.3, w_sum = 0.5

    float w_sum = 0.0f, w_sum_all = 0.0f;
    unsigned int num_active;
    int last_allowed = -1;
    float final_weight = 0.0f;
    for (num_active = 0; num_active < num_components; ++num_active) {
        bool is_allowed = has_allowed_components(data, components[num_active].component);

        final_weight = math::saturate(components[num_active].weight);
        const float f_all = w_sum_all + final_weight;
        if (f_all > 1.0f) {
            final_weight = 1.0f - w_sum_all;
            w_sum_all = 1.0f;
            if (is_allowed) {
                last_allowed = (int)num_active;
                w_sum += final_weight;
                if (w_sum > 1.0f) {
                    w_sum = 1.0f;
                }
            }
            ++num_active;
            break;
        }
        w_sum_all = f_all;
        if (is_allowed) {
            last_allowed = (int)num_active;
            w_sum += final_weight;
        }
    }

    if (w_sum <= 0.0f) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    const float inv_w_sum = 1.0f / w_sum;

    unsigned int sampled_idx;
    float prev_cdf = 0.0f;
    float p;
    for (sampled_idx = 0; ; ++sampled_idx) {
        if (!has_allowed_components(data, components[sampled_idx].component)) {
            continue;
        }

        p = ((int)sampled_idx == last_allowed ? final_weight :
             math::saturate(components[sampled_idx].weight)) * inv_w_sum;
        const float cdf = prev_cdf + p;
        if (data->xi.z < cdf || (int)sampled_idx == last_allowed) {
            data->xi.z = saturate_below_one((data->xi.z - prev_cdf) / p);
            break;
        }
        prev_cdf = cdf;
    }

    components[sampled_idx].component.sample(data, state, inherited_normal);
    if (data->event_type == 0) // BSDF_EVENT_ABSORB or EDF_NO_EMISSION or ...
        return;

    set_df_over_pdf(data, get_df_over_pdf(data) * w_sum);

    if (!BSDF::calc_pdf_in_sample())
        return;

    data->pdf *= p;
    auto pdf_data = to_pdf_data(data);
    for (unsigned int i = 0; i < num_active; ++i) {
        if (i == sampled_idx)
            continue;

        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        const float q = ((int)i == last_allowed ? final_weight :
                         math::saturate(components[i].weight)) * inv_w_sum;
        if (q > 0.0f) {
            components[i].component.pdf(&pdf_data, state, inherited_normal);
            data->pdf += q * pdf_data.pdf;
        }
    }
}

template<typename TDF_evaluate_data, typename TDF_component>
BSDF_INLINE void clamped_mix_df_evaluate(
    TDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    // The set of components to choose from may not depend on allowed components.
    // The relative weights between the components may also not change based on allowed components.
    // See clamped_mix_df_sample() for examples.

    float w_sum = 0.0f, w_sum_all = 0.0f;
    unsigned int num_active;
    float final_weight = 0.0f;
    for (num_active = 0; num_active < num_components; ++num_active) {
        bool is_allowed = has_allowed_components(data, components[num_active].component);

        final_weight = math::saturate(components[num_active].weight);
        const float f_all = w_sum_all + final_weight;
        if (f_all > 1.0f) {
            final_weight = 1.0f - w_sum_all;
            w_sum_all = 1.0f;
            if (is_allowed) {
                w_sum += final_weight;
                if (w_sum > 1.0f) {
                    w_sum = 1.0f;
                }
            }
            ++num_active;
            break;
        }
        w_sum_all = f_all;
        if (is_allowed) {
            w_sum += final_weight;
        }
    }

    if (w_sum <= 0.0f) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    const float inv_w_sum = 1.0f / w_sum;

    pdf_sample pdf = make<pdf_sample>(0.0f);
    for (unsigned int i = 0; i < num_active; ++i) {
        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        float weight = i == num_active - 1 ? final_weight : math::saturate(components[i].weight);
        components[i].component.evaluate(data, state, inherited_normal, weight * inherited_weight);
        pdf += data->pdf * weight * inv_w_sum;
    }

    set_cos(data, num_components == 0 ? 0.0f : get_cos(data));
    data->pdf = pdf;
}

template<typename TDF_pdf_data, typename TDF_component>
BSDF_INLINE void clamped_mix_df_pdf(
    TDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    // The set of components to choose from may not depend on allowed components.
    // The relative weights between the components may also not change based on allowed components.
    // See clamped_mix_df_sample() for examples.

    float w_sum = 0.0f, w_sum_all = 0.0f;
    unsigned int num_active;
    float final_weight = 0.0f;
    for (num_active = 0; num_active < num_components; ++num_active) {
        bool is_allowed = has_allowed_components(data, components[num_active].component);

        final_weight = math::saturate(components[num_active].weight);
        const float f_all = w_sum_all + final_weight;
        if (f_all > 1.0f) {
            final_weight = 1.0f - w_sum_all;
            w_sum_all = 1.0f;
            if (is_allowed) {
                w_sum += final_weight;
                if (w_sum > 1.0f) {
                    w_sum = 1.0f;
                }
            }
            ++num_active;
            break;
        }
        w_sum_all = f_all;
        if (is_allowed) {
            w_sum += final_weight;
        }
    }

    if (w_sum <= 0.0f) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    const float inv_w_sum = 1.0f / w_sum;
    pdf_sample pdf = make<pdf_sample>(0.0f);
    for (unsigned int i = 0; i < num_active; ++i) {
        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        components[i].component.pdf(data, state, inherited_normal);
        float weight = i == num_active - 1 ? final_weight : math::saturate(components[i].weight);
        pdf += data->pdf * weight * inv_w_sum;
    }
    data->pdf = pdf;
}


template<typename TDF_auxiliary_data, typename TDF_component>
BSDF_INLINE void clamped_mix_df_auxiliary(
    TDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    // The set of components to choose from may not depend on allowed components.
    // The relative weights between the components may also not change based on allowed components.
    // See clamped_mix_df_sample() for examples.

    float w_sum = 0.0f, w_sum_all = 0.0f;
    unsigned int num_active;
    float final_weight = 0.0f;
    for (num_active = 0; num_active < num_components; ++num_active) {
        bool is_allowed = has_allowed_components(data, components[num_active].component);

        final_weight = math::saturate(components[num_active].weight);
        const float f_all = w_sum_all + final_weight;
        if (f_all > 1.0f) {
            final_weight = 1.0f - w_sum_all;
            w_sum_all = 1.0f;
            if (is_allowed) {
                w_sum += final_weight;
                if (w_sum > 1.0f) {
                    w_sum = 1.0f;
                }
            }
            ++num_active;
            break;
        }
        w_sum_all = f_all;
        if (is_allowed) {
            w_sum += final_weight;
        }
    }

    if (w_sum <= 0.0f) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    for (unsigned int i = 0; i < num_active; ++i) {
        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        float weight = i == num_active - 1 ? final_weight : math::saturate(components[i].weight);
        components[i].component.auxiliary(data, state, inherited_normal, weight * inherited_weight);
    }
}


/////////////////////////////////////////////////////////////////////
// df color_normalized/unbounded_mix(
//     color_df_component[<N>] components
// )
/////////////////////////////////////////////////////////////////////

template<typename TDF_sample_data, typename TDF_component, bool normalized_mix>
BSDF_INLINE void color_mix_df_sample(
    TDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    pdf_sample w_sum = make<pdf_sample>(0.0f);
    color_sample w_sum_all = make<color_sample>(0.0f);
    for (unsigned int i = 0; i < num_components; ++i) {
        const color_sample cur_weight = max(components[i].weight, make<color_sample>(0.0f));
        w_sum_all += cur_weight;
        if (has_allowed_components(data, components[i].component)) {
            w_sum += create_probability(cur_weight);
        }
    }

    if (use_probability(w_sum) <= 0.0f) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    const pdf_sample inv_w_sum = divide_if_greater_than_zero(make<pdf_sample>(1.0f), w_sum);

    unsigned int sampled_idx;
    float prev_cdf = 0.0f;
    pdf_sample p;
    color_sample cw;
    for (sampled_idx = 0; ; ++sampled_idx) {
        if (!has_allowed_components(data, components[sampled_idx].component)) {
            continue;
        }

        cw = max(components[sampled_idx].weight, make<color_sample>(0.0f));
        p = create_probability(cw) * inv_w_sum;
        const float cdf = prev_cdf + use_probability(p);
        if (data->xi.z < cdf || sampled_idx == num_components - 1) {
            data->xi.z = saturate_below_one((data->xi.z - prev_cdf) / (cdf - prev_cdf));
            break;
        }
        prev_cdf = cdf;
    }

    components[sampled_idx].component.sample(data, state, inherited_normal);
    if (data->event_type == 0) // BSDF_EVENT_ABSORB or EDF_NO_EMISSION or ...
        return;

     const color_sample nrm = normalized_mix ?
         (max(w_sum_all, make<color_sample>(1.0f)) * use_probability(p)) :
         make<color_sample>(use_probability(p));
    set_df_over_pdf(data, get_df_over_pdf<TDF_sample_data>(data) *
                    max(cw, make<color_sample>(0.0f)) / nrm);

    if (!BSDF::calc_pdf_in_sample())
        return;

    data->pdf *= p;
    auto pdf_data = to_pdf_data(data);
    for (unsigned int i = 0; i < num_components; ++i) {
        if (i == sampled_idx)
            continue;

        if (!has_allowed_components(data, components[sampled_idx].component)) {
            continue;
        }

        const pdf_sample q = create_probability(max(components[i].weight, make<color_sample>(0.0f))) * inv_w_sum;
        if (use_probability(q) > 0.0f) {
            components[i].component.pdf(&pdf_data, state, inherited_normal);
            data->pdf += q * pdf_data.pdf;
        }
    }
}

template<typename TDF_evaluate_data, typename TDF_component, bool normalized_mix>
BSDF_INLINE void color_mix_df_evaluate(
    TDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    pdf_sample w_sum = make<pdf_sample>(0.0f);
    color_sample w_sum_all = make<color_sample>(0.0f);
    for (unsigned int i = 0; i < num_components; ++i) {

        color_sample cur_weight = max(components[i].weight, make<color_sample>(0.0f));
        w_sum_all += cur_weight;
        if (has_allowed_components(data, components[i].component)) {
            w_sum += create_probability(cur_weight);
        }
    }

    if (!has_greater_than_zero(w_sum)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    // the inherited_weight parameter of BSDF.evaluate() must not be modified depending
    // on the allowed components, so we use w_sum_all, which is calculated over all components,
    // for the normalization factor

#ifdef MDL_DF_SPECTRAL_ENABLE

    color_sample normalize;

    if (normalized_mix)
    {
        for (int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
            normalize.values[i] = w_sum_all.values[i] > 1.0f ? 1.0f / w_sum_all.values[i] : 1.0f;
    }
    else
    {
        normalize = make<color_sample>(1.0f);
    }

#else

    const color_sample normalize = normalized_mix ? make_float3(
        w_sum_all.x > 1.0f ? 1.0f / w_sum_all.x : 1.0f,
        w_sum_all.y > 1.0f ? 1.0f / w_sum_all.y : 1.0f,
        w_sum_all.z > 1.0f ? 1.0f / w_sum_all.z : 1.0f) : make_float3(1.0f, 1.0f, 1.0f);

#endif

    pdf_sample pdf = make<pdf_sample>(0.0f);
    for (unsigned int i = 0; i < num_components; ++i) {
        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        const color_sample w = max(components[i].weight, make<color_sample>(0.0f));
        components[i].component.evaluate(
            data, state, inherited_normal, w * normalize * inherited_weight);
        pdf += data->pdf * create_probability(w);
    }
    data->pdf = divide_if_greater_than_zero(pdf, w_sum);

    set_cos(data, num_components == 0 ? 0.0f : get_cos(data));
}

template<typename TDF_pdf_data, typename TDF_component, bool normalized_mix>
BSDF_INLINE void color_mix_df_pdf(
    TDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    pdf_sample w_sum = make<pdf_sample>(0.0f);
    for (unsigned int i = 0; i < num_components; ++i) {
        if (has_allowed_components(data, components[i].component)) {
            w_sum += create_probability(max(components[i].weight, make<color_sample>(0.0f)));
        }
    }

    if (!has_greater_than_zero(w_sum)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    pdf_sample pdf = make<pdf_sample>(0.0f);
    for (unsigned int i = 0; i < num_components; ++i) {
        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        components[i].component.pdf(data, state, inherited_normal);
        pdf += data->pdf *
            create_probability(max(components[i].weight, make<color_sample>(0.0f)));
    }

    data->pdf = divide_if_greater_than_zero(pdf, w_sum);
}

template<typename TDF_auxiliary_data, typename TDF_component, bool normalized_mix>
BSDF_INLINE void color_mix_df_auxiliary(
    TDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    pdf_sample w_sum = make<pdf_sample>(0.0f);
    color_sample w_sum_all = make<color_sample>(0.0f);
    for (unsigned int i = 0; i < num_components; ++i) {
        const color_sample cw = components[i].weight;
        color_sample cur_weight = max(cw, make<color_sample>(0.0f));
        w_sum_all += cur_weight;
        if (has_allowed_components(data, components[i].component)) {
            w_sum += create_probability(cur_weight);
        }
    }

    if (!has_greater_than_zero(w_sum)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    // the inherited_weight parameter of BSDF.auxiliary() must not be modified depending
    // on the allowed components, so we use w_sum_all, which is calculated over all components,
    // for the normalization factor

#ifdef MDL_DF_SPECTRAL_ENABLE

    color_sample normalize;

    if (normalized_mix)
    {
        for (int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
            normalize.values[i] = w_sum_all.values[i] > 1.0f ? 1.0f / w_sum_all.values[i] : 1.0f;
    }
    else
    {
        normalize = make<color_sample>(1.0f);
    }

#else

    const float3 normalize = normalized_mix ? make_float3(
        w_sum_all.x > 1.0f ? 1.0f / w_sum_all.x : 1.0f,
        w_sum_all.y > 1.0f ? 1.0f / w_sum_all.y : 1.0f,
        w_sum_all.z > 1.0f ? 1.0f / w_sum_all.z : 1.0f) : make_float3(1.0f, 1.0f, 1.0f);

#endif

    for (unsigned int i = 0; i < num_components; ++i) {
        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }
        const color_sample cw = components[i].weight;
        const color_sample w = max(cw, make<color_sample>(0.0f));
        components[i].component.auxiliary(
            data, state, inherited_normal, w * normalize * inherited_weight);
    }
}


/////////////////////////////////////////////////////////////////////
// df color_clamped_mix(
//     color_df_component[<N>] components
// )
/////////////////////////////////////////////////////////////////////

template<typename TDF_sample_data, typename TDF_component>
BSDF_INLINE void color_clamped_mix_df_sample(
    TDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    // The set of components to choose from may not depend on allowed components.
    // Example: [(transmit, color(0.7)), (reflect, color(0.3)), (reflect, color(0.5))]
    //   The last BSDF may not appear in reflect only.
    // The relative weights between the components may also not change based on allowed components.
    // Example: [(transmit, color(0.2)), (reflect, color(0.5)), (transmit, color(0.6))]
    //   reflect and transmit -> last weight = color(0.3), mix_sum = color(1)
    //   only transmit        -> last weight = color(0.3), mix_sum = color(0.5)

    color_sample mix_sum_all = make<color_sample>(0.0f);
    pdf_sample lw_sum = make<pdf_sample>(0.0f);
    unsigned int num_active = 0;
    int last_allowed = -1;
    unsigned int clamp_mask = 0;
    for (unsigned int i = 0; i < num_components && clamp_mask != 7; ++i) {
        ++num_active;

        color_sample w = saturate(components[i].weight);

#ifdef MDL_DF_SPECTRAL_ENABLE

        for (int j = 0; j < MDL_DF_SPECTRAL_SAMPLES; ++j)
        {
            if (clamp_mask & (1 << j))
                w.values[j] = 0.0f;

            mix_sum_all.values[j] += w.values[j];

            if ((clamp_mask & (1 << j)) == 0 && mix_sum_all.values[j] > 1.0f)
            {
                w.values[j] += 1.0f - mix_sum_all.values[j];
                mix_sum_all.values[j] = 1.0f;
                clamp_mask |= (1 << j);
            }

        }
#else
        if (clamp_mask & 1)
            w.x = 0.0f;
        if (clamp_mask & 2)
            w.y = 0.0f;
        if (clamp_mask & 4)
            w.z = 0.0f;

        mix_sum_all += w;

        if ((clamp_mask & 1) == 0 && mix_sum_all.x > 1.0f) {
            w.x += 1.0f - mix_sum_all.x;
            mix_sum_all.x = 1.0f;
            clamp_mask |= 1;
        }
        if ((clamp_mask & 2) == 0 && mix_sum_all.y > 1.0f) {
            w.y += 1.0f - mix_sum_all.y;
            mix_sum_all.y = 1.0f;
            clamp_mask |= 2;
        }
        if ((clamp_mask & 4) == 0 && mix_sum_all.z > 1.0f) {
            w.z += 1.0f - mix_sum_all.z;
            mix_sum_all.z = 1.0f;
            clamp_mask |= 4;
        }

#endif

        if (has_allowed_components(data, components[i].component)) {
            last_allowed = i;
            lw_sum += create_probability(w);
        }
    }

    if (!has_greater_than_zero(lw_sum)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    const pdf_sample inv_lw_sum = divide_if_greater_than_zero(make<pdf_sample>(1.0f), lw_sum);

    unsigned int sampled_idx;
    float prev_cdf = 0.0f;
    pdf_sample p;
    color_sample w;
    mix_sum_all = make<color_sample>(0.0f);
    clamp_mask = 0;
    for (sampled_idx = 0; ; ++sampled_idx) {

        w = saturate(components[sampled_idx].weight);

#ifdef MDL_DF_SPECTRAL_ENABLE

        for (int j = 0; j < MDL_DF_SPECTRAL_SAMPLES; ++j)
        {
            if (clamp_mask & (1 << j))
                w.values[j] = 0.0f;

            mix_sum_all.values[j] += w.values[j];

            if ((clamp_mask & (1 << j)) == 0 && mix_sum_all.values[j] > 1.0f)
            {
                w.values[j] += 1.0f - mix_sum_all.values[j];
                mix_sum_all.values[j] = 1.0f;
                clamp_mask |= (1 << j);
            }

        }

#else
        if (clamp_mask & 1)
            w.x = 0.0f;
        if (clamp_mask & 2)
            w.y = 0.0f;
        if (clamp_mask & 4)
            w.z = 0.0f;

        mix_sum_all += w;

        if ((clamp_mask & 1) == 0 && mix_sum_all.x > 1.0f) {
            w.x += 1.0f - mix_sum_all.x;
            mix_sum_all.x = 1.0f;
            clamp_mask |= 1;
        }
        if ((clamp_mask & 2) == 0 && mix_sum_all.y > 1.0f) {
            w.y += 1.0f - mix_sum_all.y;
            mix_sum_all.y = 1.0f;
            clamp_mask |= 2;
        }
        if ((clamp_mask & 4) == 0 && mix_sum_all.z > 1.0f) {
            w.z += 1.0f - mix_sum_all.z;
            mix_sum_all.z = 1.0f;
            clamp_mask |= 4;
        }

#endif

        if (!has_allowed_components(data, components[sampled_idx].component)) {
            continue;
        }

        p = create_probability(w) * inv_lw_sum;

        const float cdf = prev_cdf + use_probability(p);
        if (data->xi.z < cdf || (int)sampled_idx == last_allowed) {
            data->xi.z = saturate_below_one((data->xi.z - prev_cdf) / use_probability(p));
            break;
        }
        prev_cdf = cdf;
    }

    components[sampled_idx].component.sample(data, state, inherited_normal);
    if (data->event_type == 0) // BSDF_EVENT_ABSORB or DF_NO_EMISSION or ...
        return;

    set_df_over_pdf(data, get_df_over_pdf(data) * w / use_probability(p));

    if (!BSDF::calc_pdf_in_sample())
        return;

    data->pdf *= p;
    mix_sum_all = make<color_sample>(0.0f);
    clamp_mask = 0;
    auto pdf_data = to_pdf_data(data);
    for (unsigned int i = 0; i < num_active && clamp_mask != 7; ++i) {
        w = saturate(components[i].weight);

#ifdef MDL_DF_SPECTRAL_ENABLE

        for (int j = 0; j < MDL_DF_SPECTRAL_SAMPLES; ++j)
        {
            if (clamp_mask & (1 << j))
                w.values[j] = 0.0f;

            mix_sum_all.values[j] += w.values[j];

            if ((clamp_mask & (1 << j)) == 0 && mix_sum_all.values[j] > 1.0f)
            {
                w.values[j] += 1.0f - mix_sum_all.values[j];
                mix_sum_all.values[j] = 1.0f;
                clamp_mask |= (1 << j);
            }

        }

#else

        if (clamp_mask & 1)
            w.x = 0.0f;
        if (clamp_mask & 2)
            w.y = 0.0f;
        if (clamp_mask & 4)
            w.z = 0.0f;

        mix_sum_all += w;

        if ((clamp_mask & 1) == 0 && mix_sum_all.x > 1.0f) {
            w.x += 1.0f - mix_sum_all.x;
            mix_sum_all.x = 1.0f;
            clamp_mask |= 1;
        }
        if ((clamp_mask & 2) == 0 && mix_sum_all.y > 1.0f) {
            w.y += 1.0f - mix_sum_all.y;
            mix_sum_all.y = 1.0f;
            clamp_mask |= 2;
        }
        if ((clamp_mask & 4) == 0 && mix_sum_all.z > 1.0f) {
            w.z += 1.0f - mix_sum_all.z;
            mix_sum_all.z = 1.0f;
            clamp_mask |= 4;
        }

#endif

        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        const pdf_sample q = create_probability(w) * inv_lw_sum;
        if (use_probability(q) > 0.0f) {
            components[i].component.pdf(&pdf_data, state, inherited_normal);
            data->pdf += q * pdf_data.pdf;
        }
    }
}

template<typename TDF_evaluate_data, typename TDF_component>
BSDF_INLINE void color_clamped_mix_df_evaluate(
    TDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    // The set of components to choose from may not depend on allowed components.
    // The relative weights between the components may also not change based on allowed components.
    // See clamped_mix_df_sample() for examples.

    pdf_sample pdf = make<pdf_sample>(0.0f);
    color_sample mix_sum_all = make<color_sample>(0.0f);
    pdf_sample lw_sum = make<pdf_sample>(0.0f);
    unsigned int clamp_mask = 0;
    for (unsigned int i = 0; i < num_components && clamp_mask != 7; ++i) {
        color_sample w = saturate(components[i].weight);

#ifdef MDL_DF_SPECTRAL_ENABLE

        for (int j = 0; j < MDL_DF_SPECTRAL_SAMPLES; ++j)
        {
            if (clamp_mask & (1 << j))
                w.values[j] = 0.0f;

            mix_sum_all.values[j] += w.values[j];

            if ((clamp_mask & (1 << j)) == 0 && mix_sum_all.values[j] > 1.0f)
            {
                w.values[j] += 1.0f - mix_sum_all.values[j];
                mix_sum_all.values[j] = 1.0f;
                clamp_mask |= (1 << j);
            }
        }

#else

        if (clamp_mask & 1)
            w.x = 0.0f;
        if (clamp_mask & 2)
            w.y = 0.0f;
        if (clamp_mask & 4)
            w.z = 0.0f;

        mix_sum_all += w;

        if ((clamp_mask & 1) == 0 && mix_sum_all.x > 1.0f) {
            w.x += 1.0f - mix_sum_all.x;
            mix_sum_all.x = 1.0f;
            clamp_mask |= 1;
        }
        if ((clamp_mask & 2) == 0 && mix_sum_all.y > 1.0f) {
            w.y += 1.0f - mix_sum_all.y;
            mix_sum_all.y = 1.0f;
            clamp_mask |= 2;
        }
        if ((clamp_mask & 4) == 0 && mix_sum_all.z > 1.0f) {
            w.z += 1.0f - mix_sum_all.z;
            mix_sum_all.z = 1.0f;
            clamp_mask |= 4;
        }

#endif

        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        components[i].component.evaluate(data, state, inherited_normal, w * inherited_weight);

        const pdf_sample lw = create_probability(w);
        lw_sum += lw;
        pdf += data->pdf * lw;
    }

    set_cos(data, num_components == 0 ? 0.0f : get_cos(data));

    data->pdf = divide_if_greater_than_zero(pdf, lw_sum);
}

template<typename TDF_pdf_data, typename TDF_component>
BSDF_INLINE void color_clamped_mix_df_pdf(
    TDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    // The set of components to choose from may not depend on allowed components.
    // The relative weights between the components may also not change based on allowed components.
    // See clamped_mix_df_sample() for examples.

    pdf_sample pdf = make<pdf_sample>(0.0f);

    color_sample mix_sum_all = make<color_sample>(0.0f);
    pdf_sample lw_sum = make<pdf_sample>(0.0f);
    unsigned int clamp_mask = 0;
    for (unsigned int i = 0; i < num_components && clamp_mask != 7; ++i) {
        color_sample w = saturate(components[i].weight);

#ifdef MDL_DF_SPECTRAL_ENABLE

        for (int j = 0; j < MDL_DF_SPECTRAL_SAMPLES; ++j)
        {
            if (clamp_mask & (1 << j))
                w.values[j] = 0.0f;

            mix_sum_all.values[j] += w.values[j];

            if ((clamp_mask & (1 << j)) == 0 && mix_sum_all.values[j] > 1.0f)
            {
                w.values[j] += 1.0f - mix_sum_all.values[j];
                mix_sum_all.values[j] = 1.0f;
                clamp_mask |= (1 << j);
            }
        }

#else

        if (clamp_mask & 1)
            w.x = 0.0f;
        if (clamp_mask & 2)
            w.y = 0.0f;
        if (clamp_mask & 4)
            w.z = 0.0f;

        mix_sum_all += w;

        if ((clamp_mask & 1) == 0 && mix_sum_all.x > 1.0f) {
            w.x += 1.0f - mix_sum_all.x;
            mix_sum_all.x = 1.0f;
            clamp_mask |= 1;
        }
        if ((clamp_mask & 2) == 0 && mix_sum_all.y > 1.0f) {
            w.y += 1.0f - mix_sum_all.y;
            mix_sum_all.y = 1.0f;
            clamp_mask |= 2;
        }
        if ((clamp_mask & 4) == 0 && mix_sum_all.z > 1.0f) {
            w.z += 1.0f - mix_sum_all.z;
            mix_sum_all.z = 1.0f;
            clamp_mask |= 4;
        }

#endif

        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        components[i].component.pdf(data, state, inherited_normal);
        const pdf_sample lw = create_probability(w);
        lw_sum += lw;
        pdf += data->pdf * lw;
    }

    data->pdf = divide_if_greater_than_zero(pdf, lw_sum);
}


template<typename TDF_auxiliary_data, typename TDF_component>
BSDF_INLINE void color_clamped_mix_df_auxiliary(
    TDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const TDF_component *components,
    const unsigned int num_components)
{
    Geometry g;
    if (!get_geometry(g, inherited_normal, state->texture_tangent_u(0), data->k1, state)) {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    if (num_components == 0)
    {
        no_contribution(data, g.n.shading_normal);
        return;
    }

    // The set of components to choose from may not depend on allowed components.
    // The relative weights between the components may also not change based on allowed components.
    // See clamped_mix_df_sample() for examples.

    color_sample mix_sum_all = make<color_sample>(0.0f);
    unsigned int clamp_mask = 0;
    for (unsigned int i = 0; i < num_components && clamp_mask != 7; ++i)
    {
        color_sample w = saturate(components[i].weight);

#ifdef MDL_DF_SPECTRAL_ENABLE

        for (int j = 0; j < MDL_DF_SPECTRAL_SAMPLES; ++j)
        {
            if (clamp_mask & (1 << j))
                w.values[j] = 0.0f;

            mix_sum_all.values[j] += w.values[j];

            if ((clamp_mask & (1 << j)) == 0 && mix_sum_all.values[j] > 1.0f)
            {
                w.values[j] += 1.0f - mix_sum_all.values[j];
                mix_sum_all.values[j] = 1.0f;
                clamp_mask |= (1 << j);
            }
        }

#else

        if (clamp_mask & 1)
            w.x = 0.0f;
        if (clamp_mask & 2)
            w.y = 0.0f;
        if (clamp_mask & 4)
            w.z = 0.0f;

        mix_sum_all += w;

        if ((clamp_mask & 1) == 0 && mix_sum_all.x > 1.0f)
        {
            w.x += 1.0f - mix_sum_all.x;
            mix_sum_all.x = 1.0f;
            clamp_mask |= 1;
        }
        if ((clamp_mask & 2) == 0 && mix_sum_all.y > 1.0f)
        {
            w.y += 1.0f - mix_sum_all.y;
            mix_sum_all.y = 1.0f;
            clamp_mask |= 2;
        }
        if ((clamp_mask & 4) == 0 && mix_sum_all.z > 1.0f)
        {
            w.z += 1.0f - mix_sum_all.z;
            mix_sum_all.z = 1.0f;
            clamp_mask |= 4;
        }

#endif

        if (!has_allowed_components(data, components[i].component)) {
            continue;
        }

        components[i].component.auxiliary(data, state, inherited_normal, w * inherited_weight);
    }
}


//-------------------------------------------------------------------
// mixing BSDFs
//-------------------------------------------------------------------

BSDF_API void normalized_mix_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const BSDF_component *components,
    const unsigned int num_components)
{
    mix_df_sample<BSDF_sample_data, BSDF_component, true>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void normalized_mix_bsdf_evaluate (
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const BSDF_component *components,
    const unsigned int num_components)
{
    mix_df_evaluate<BSDF_evaluate_data, BSDF_component, true>(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void normalized_mix_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const BSDF_component *components,
    const unsigned int num_components)
{
    mix_df_pdf<BSDF_pdf_data, BSDF_component, true>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void normalized_mix_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const BSDF_component *components,
    const unsigned int num_components)
{
    mix_df_auxiliary<BSDF_auxiliary_data, BSDF_component, true>(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void color_normalized_mix_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_BSDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_sample<BSDF_sample_data, color_BSDF_component, true>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void color_normalized_mix_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_BSDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_evaluate<BSDF_evaluate_data, color_BSDF_component, true>(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void color_normalized_mix_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_BSDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_pdf<BSDF_pdf_data, color_BSDF_component, true>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void color_normalized_mix_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_BSDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_auxiliary<BSDF_auxiliary_data, color_BSDF_component, true>(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void clamped_mix_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const BSDF_component *components,
    const unsigned int num_components)
{
    clamped_mix_df_sample(data, state, inherited_normal, components, num_components);
}

BSDF_API void clamped_mix_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const BSDF_component *components,
    const unsigned int num_components)
{
    clamped_mix_df_evaluate(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void clamped_mix_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const BSDF_component *components,
    const unsigned int num_components)
{
    clamped_mix_df_pdf(data, state, inherited_normal, components, num_components);
}

BSDF_API void clamped_mix_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const BSDF_component *components,
    const unsigned int num_components)
{
    clamped_mix_df_auxiliary(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void color_clamped_mix_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_BSDF_component *components,
    const unsigned int num_components)
{
    color_clamped_mix_df_sample(data, state, inherited_normal, components, num_components);
}

BSDF_API void color_clamped_mix_bsdf_evaluate(
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_BSDF_component *components,
    const unsigned int num_components)
{
    color_clamped_mix_df_evaluate(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void color_clamped_mix_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_BSDF_component *components,
    const unsigned int num_components)
{
    color_clamped_mix_df_pdf(data, state, inherited_normal, components, num_components);
}

BSDF_API void color_clamped_mix_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_BSDF_component *components,
    const unsigned int num_components)
{
    color_clamped_mix_df_auxiliary(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void unbounded_mix_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const BSDF_component *components,
    const unsigned int num_components)
{
    mix_df_sample<BSDF_sample_data, BSDF_component, false>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void unbounded_mix_bsdf_evaluate (
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const BSDF_component *components,
    const unsigned int num_components)
{
    mix_df_evaluate<BSDF_evaluate_data, BSDF_component, false>(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void unbounded_mix_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const BSDF_component *components,
    const unsigned int num_components)
{
    mix_df_pdf<BSDF_pdf_data, BSDF_component, false>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void unbounded_mix_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const BSDF_component *components,
    const unsigned int num_components)
{
    mix_df_auxiliary<BSDF_auxiliary_data, BSDF_component, false>(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void color_unbounded_mix_bsdf_sample(
    BSDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_BSDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_sample<BSDF_sample_data, color_BSDF_component, false>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void color_unbounded_mix_bsdf_evaluate (
    BSDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_BSDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_evaluate<BSDF_evaluate_data, color_BSDF_component, false>(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void color_unbounded_mix_bsdf_pdf(
    BSDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_BSDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_pdf<BSDF_pdf_data, color_BSDF_component, false>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void color_unbounded_mix_bsdf_auxiliary(
    BSDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_BSDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_auxiliary<BSDF_auxiliary_data, color_BSDF_component, false>(
        data, state, inherited_normal, inherited_weight, components, num_components);
}


/////////////////////////////////////////////////////////////////////
// edf()
/////////////////////////////////////////////////////////////////////

BSDF_API void black_edf_sample(
    EDF_sample_data *data,
    State *state,
    const float3 &inherited_normal)
{
    no_emission(data);
}

BSDF_API void black_edf_evaluate(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight)
{
    no_emission(data);
}

BSDF_API void black_edf_pdf(
    EDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal)
{
    no_emission(data);
}

BSDF_API void black_edf_auxiliary(
    EDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight)
{
    no_emission(data);
}


/////////////////////////////////////////////////////////////////////
// EDF Utilities
/////////////////////////////////////////////////////////////////////
namespace
{
    // compute cosine between outgoing direction and main direction (normal)
    // returns true if the cosine is between 0.0 and 1.0
    BSDF_INLINE bool edf_compute_cos(
        const float3&   outgoing_dir,
        const State*    state,
        const float3&   inherited_normal,
        float&          out_cos)
    {
        float3 shading_normal, geometry_normal;
        get_oriented_normals(
            shading_normal, geometry_normal,
            inherited_normal, state->geometry_normal(),
            outgoing_dir);

        out_cos = math::dot(outgoing_dir, shading_normal);
        bool valid = out_cos > 0.0f &&  out_cos <= 1.0f;
        out_cos = math::max(out_cos, 0.0f);
        return valid;
    }

    // compute cosine between outgoing direction and main direction (y-axis of the global frame)
    // returns true if the cosine is between 0.0 and 1.0
    BSDF_INLINE bool edf_compute_cos(
        const float3&   outgoing_dir,
        const float3x3& global_frame,
        float&          out_cos)
    {
        out_cos = math::dot(outgoing_dir, global_frame.col1);
        bool valid = out_cos > 0.0f &&  out_cos <= 1.0f;
        out_cos = math::max(out_cos, 0.0f);
        return valid;
    }

    // compute the outgoing direction in the world space from theta, phi in tangent space.
    BSDF_INLINE bool edf_compute_outgoing_direction(
        EDF_sample_data    *data,
        const State*        state,
        const float3&       inherited_normal,
        const float         sin_theta, const float cos_theta,
        const float         sin_phi, const float cos_phi,
        float3&             out_world_dir)
    {
        // to indicate which normals are used. get_oriented_normals not possible without given k1
        float3 shading_normal = inherited_normal;

        // get world coordinate basis
        float3 x_axis, z_axis;
        if (!get_bumped_basis(x_axis, z_axis, state->texture_tangent_u(0), shading_normal))
            return false;

        // transform to world
        out_world_dir = math::normalize(
            x_axis * sin_theta * cos_phi +
            shading_normal * cos_theta +
            z_axis * sin_theta * sin_phi);
        return true;
    }

    // compute the outgoing direction in the world space from theta, phi in global frame space.
    BSDF_INLINE bool edf_compute_outgoing_direction(
        const float3x3&     global_frame,
        const float         sin_theta, const float cos_theta,
        const float         sin_phi, const float cos_phi,
        float3&             out_world_dir)
    {
        // transform to world
        out_world_dir = math::normalize(
            global_frame.col0 * sin_theta * cos_phi +
            global_frame.col1 * cos_theta +
            global_frame.col2 * sin_theta * sin_phi);
        return true;
    }
}


/////////////////////////////////////////////////////////////////////
// edf diffuse_edf(
//     uniform string handle = ""
// )
/////////////////////////////////////////////////////////////////////

BSDF_API void diffuse_edf_sample(
    EDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const int handle)
{
    // to indicate which normals are used. get_oriented_normals not possible without given k1
    float3 shading_normal = inherited_normal;
    float3 geometry_normal = state->geometry_normal();

    // sample direction and transform to world coordinates
    const float3 cosh = cosine_hemisphere_sample(make_float2(data->xi.x, data->xi.y));
    float3 x_axis, z_axis;
    if (!get_bumped_basis(x_axis, z_axis, state->texture_tangent_u(0), shading_normal)) {
        no_emission(data);
        return;
    }
    data->k1 = math::normalize(x_axis * cosh.x + shading_normal * cosh.y + z_axis * cosh.z);

    if (cosh.y <= 0.0f || math::dot(data->k1, geometry_normal) <= 0.0f) {
        no_emission(data);
        return;
    }

    if (BSDF::calc_pdf_in_sample())
        data->pdf = make<pdf_sample>(cosh.y * float(M_ONE_OVER_PI));
    data->edf_over_pdf = make<color_sample>(1.0f);
    data->event_type = EDF_EVENT_EMISSION;
    data->handle = handle;
}

BSDF_API void diffuse_edf_evaluate(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const int handle)
{
    float cos;
    edf_compute_cos(data->k1, state, inherited_normal, cos);

    data->cos = cos;
    data->pdf = make<pdf_sample>(cos * float(M_ONE_OVER_PI));
    add_elemental_edf_evaluate_contribution(data, handle, make<color_sample>(float(M_ONE_OVER_PI)) * inherited_weight);
}

BSDF_API void diffuse_edf_pdf(
    EDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const int handle)
{
    float cos;
    edf_compute_cos(data->k1, state, inherited_normal, cos);
    data->pdf = make<pdf_sample>(cos * float(M_ONE_OVER_PI));
}

BSDF_API void diffuse_edf_auxiliary(
    EDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const int handle)
{
    no_emission(data);
}


/////////////////////////////////////////////////////////////////////
// edf spot_edf(
//     uniform float     exponent,
//     uniform float     spread              = math::PI,
//     uniform bool      global_distribution = true,
//     uniform float3x3  global_frame        = float3x3(1.0),
//     uniform string    handle              = ""
// )
/////////////////////////////////////////////////////////////////////

namespace
{
    inline float spot_edf_prepare_exponent(float exponent)
    {
        return math::max(0.0f, exponent); // limit exponent to meaningful range
    }

    inline float spot_edf_prepare_spread(float spread)
    {
        // limit spread to meaningful range
        spread = math::clamp(spread, 0.0f, float(2.0 * M_PI));

        // spread - Angle of the cone to which the cosine distribution is restricted.
        //          The hemispherical domain for the distribution is rescaled to this cone.
        //          default is math::PI
        return math::cos(spread * 0.5f); // to compare against the cosine at the normal
    }

    BSDF_INLINE pdf_sample spot_edf_pdf(float s, float k, float cos_theta)
    {
        return make<pdf_sample>(
            (k + 1.0f) * math::pow(cos_theta - s, k)
            / (math::pow(1.0f - s, k + 1.0f) * (float) (2.0 * M_PI)));
    }
}


BSDF_API void spot_edf_sample(
    EDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const float exponent,
    const float spread,
    const bool global_distribution,
    const float3x3 &global_frame,
    const int handle)
{
    // limit and convert input parameters
    float s = spot_edf_prepare_spread(spread);
    float k = spot_edf_prepare_exponent(exponent);

    // sample direction
    const float phi = (float) (2.0 * M_PI) * data->xi.x;
    const float cos_theta = s + (1.0f - s) * math::pow(1.0f - data->xi.y, 1.0f / (k + 1.0f));
    const float sin_theta = math::sin(math::acos(cos_theta));
    if ((cos_theta - s) < 0.0f) {
        no_emission(data);
        return;
    }

    if (global_distribution) {
        no_emission(data);
        return;
    } else {
        // transform to world  coordinates
        if (!edf_compute_outgoing_direction(data, state, inherited_normal,
            sin_theta, cos_theta, math::sin(phi), math::cos(phi), data->k1))
        {
            no_emission(data);
            return;
        }

        // check for lower hemisphere sample
        if (math::dot(data->k1, state->geometry_normal()) <= 0.0f) {
            no_emission(data);
            return;
        }

        // edf * cos_theta / pdf
        data->edf_over_pdf = make<color_sample>((k * k + 3.0f * k + 2.0f) * cos_theta
                                          / (k * k + k * (2.0f + s) + s + 1.0f));
    }

    if (BSDF::calc_pdf_in_sample())
        data->pdf = spot_edf_pdf(s, k, cos_theta);
    data->event_type = EDF_EVENT_EMISSION;
    data->handle = handle;
}

BSDF_API void spot_edf_evaluate(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float exponent,
    const float spread,
    const bool global_distribution,
    const float3x3 &global_frame,
    const int handle)
{
    // limit and convert input parameters
    float s = spot_edf_prepare_spread(spread);
    float k = spot_edf_prepare_exponent(exponent);

    // get angle to the main emission direction
    float cos_theta;
    if (global_distribution) {
        no_emission(data);
        return;
    } else {
        edf_compute_cos(data->k1, state, inherited_normal, cos_theta);
    }

    // lobe cut off because of the spread
    if ((cos_theta - s) < 0.0f) {
        no_emission(data);
        return;
    }

    // un-normalized edf
    float edf = math::pow((cos_theta - s) / (1.0f - s), k);

    // normalization term
    float normalization;
    if (global_distribution) {
        normalization = 1.0f;
    } else {
        //edf *= cos_theta; // projection
        normalization = (k*k + 3.0f*k + 2.0f) / (2.0f * (float) M_PI * (k + 1 - k * s - s * s));
    }

    data->cos = cos_theta;
    data->pdf = spot_edf_pdf(s, k, cos_theta);

    // normalized edf (not cosine corrected)
    add_elemental_edf_evaluate_contribution(
        data, handle, make<color_sample>(edf * normalization) * inherited_weight);
}

BSDF_API void spot_edf_pdf(
    EDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const float exponent,
    const float spread,
    const bool global_distribution,
    const float3x3 &global_frame,
    const int handle)
{
    // limit and convert input parameters
    float s = spot_edf_prepare_spread(spread);
    float k = spot_edf_prepare_exponent(exponent);

    // get angle to the main emission direction
    float cos_theta;
    if (global_distribution) {
        no_emission(data);
        return;
    } else {
        edf_compute_cos(data->k1, state, inherited_normal, cos_theta);
    }

    data->pdf = spot_edf_pdf(s, k, cos_theta);
}

BSDF_API void spot_edf_auxiliary(
    EDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const float exponent,
    const float spread,
    const bool global_distribution,
    const float3x3 &global_frame,
    const int handle)
{
    no_emission(data);
}


/////////////////////////////////////////////////////////////////////
// edf measured_edf(
//     uniform light_profile  profile,
//     uniform float          multiplier = 1.0,
//     uniform bool           global_distribution = true,
//     uniform float3x3       global_frame        = float3x3(1.0),
//     float3                 tangent_u           = state::texture_tangent_u(0),
//     uniform string         handle = ""
// )
/////////////////////////////////////////////////////////////////////

BSDF_INLINE void lightprofile_sample(
    EDF_sample_data *data,
    State *state,
    const Geometry &g,
    const unsigned light_profile_id,
    const float multiplier,
    const bool global_distribution,
    const float3x3 &global_frame)
{
    // sample and check for valid a result
    float3 polar_pdf = state->light_profile_sample(light_profile_id, xyz(data->xi));
    if (polar_pdf.x < 0.0f) {
        no_emission(data);
        return;
    }

    // transform to world
    float2 sin_theta_phi, cos_theta_phi;
    math::sincos(make<float2>(polar_pdf.x, polar_pdf.y), &sin_theta_phi, &cos_theta_phi);

    // local to world space
    float scale;
    if (global_distribution)  {
        no_emission(data);
        return;
    } else {
        data->k1 = math::normalize(
            g.x_axis            * sin_theta_phi.x * cos_theta_phi.y +
            g.n.shading_normal  * cos_theta_phi.x +
            g.z_axis            * sin_theta_phi.x * sin_theta_phi.y);

        // check for lower hemisphere sample
        scale = math::dot(data->k1, state->geometry_normal());
        if (scale <= 0.0f) {
            no_emission(data);
            return;
        }
    }

    // evaluate the light profile for the sampled direction
    float edf = math::max(0.0f, multiplier)
              * state->light_profile_evaluate(light_profile_id,
                                              make<float2>(polar_pdf.x, polar_pdf.y));

    if (BSDF::calc_pdf_in_sample())
        data->pdf = make<pdf_sample>(polar_pdf.z);
    data->edf_over_pdf = make<color_sample>(edf * scale / polar_pdf.z);
    data->event_type = EDF_EVENT_EMISSION;
}



BSDF_API void measured_edf_sample(
    EDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    //
    const unsigned light_profile_id,
    const float multiplier,
    const bool global_distribution,
    const float3x3 &global_frame,
    const float3 &tangent_u,
    const int handle)
{

    Geometry g;
    g.n.shading_normal = inherited_normal;
    g.n.geometry_normal = math::dot(state->geometry_normal(), inherited_normal) > 0 ?
        state->geometry_normal() : -state->geometry_normal();

    get_bumped_basis(g.x_axis, g.z_axis, tangent_u, inherited_normal);

    lightprofile_sample(data, state, g, light_profile_id, multiplier,
                        global_distribution, global_frame);
}

// TODO SPECTRAL: RGB or spectral??? it should be scalar, double ckeck
template<typename TEDF_data>
BSDF_INLINE color_sample lightprofile_eval_and_pdf(
    TEDF_data *data,
    State *state,
    const Geometry &g,
    const unsigned light_profile_id,
    const float multiplier,
    const bool global_distribution,
    const float3x3 &global_frame)
{
    float2 outgoing_polar;
    float cos;
    if (global_distribution) {
        no_emission(data);
        return make<color_sample>(0.0f);
    } else {
        // internal to local (assuming an orthonormal base)
        const float3 outgoing = math::normalize(make_float3(
            math::dot(data->k1, g.x_axis),
            math::dot(data->k1, g.n.shading_normal),
            math::dot(data->k1, g.z_axis)));

        // local to polar coords
        outgoing_polar.x = math::acos(outgoing.y);
        outgoing_polar.y = math::atan2(outgoing.z, outgoing.x);

        cos = math::dot(data->k1, g.n.shading_normal);
    }

    float intensity = math::max(0.0f, multiplier)
                    * state->light_profile_evaluate(light_profile_id, outgoing_polar);

    set_cos(data, cos);
    data->pdf = make<pdf_sample>(state->light_profile_pdf(light_profile_id, outgoing_polar));
    return make<color_sample>(intensity);
}

BSDF_API void measured_edf_evaluate(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    //
    const unsigned light_profile_id,
    const float multiplier,
    const bool global_distribution,
    const float3x3 &global_frame,
    const float3 &tangent_u,
    const int handle)
{
    Geometry g;
    g.n.shading_normal = inherited_normal;
    g.n.geometry_normal = state->geometry_normal() *
        (math::dot(state->geometry_normal(), inherited_normal) > 0.0f ? 1.0f : -1.0f);

    if (!global_distribution && math::dot(data->k1, g.n.geometry_normal) <= 0.0f) {
        no_emission(data);
        return;
    }

    get_bumped_basis(g.x_axis, g.z_axis, tangent_u, g.n.shading_normal);

    const color_sample edf = lightprofile_eval_and_pdf<EDF_evaluate_data>(
        data, state, g, light_profile_id, multiplier, global_distribution, global_frame);

    add_elemental_edf_evaluate_contribution(data, handle, edf * inherited_weight);
}

BSDF_API void measured_edf_pdf(
    EDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    //
    const unsigned light_profile_id,
    const float multiplier,
    const bool global_distribution,
    const float3x3 &global_frame,
    const float3 &tangent_u,
    const int handle)
{
    Geometry g;
    g.n.shading_normal = inherited_normal;
    g.n.geometry_normal = state->geometry_normal() *
        (math::dot(state->geometry_normal(), inherited_normal) > 0.0f ? 1.0f : -1.0f);

    if (!global_distribution && math::dot(data->k1, g.n.geometry_normal) <= 0.0f) {
        no_emission(data);
        return;
    }

    get_bumped_basis(g.x_axis, g.z_axis, tangent_u, g.n.shading_normal);

    lightprofile_eval_and_pdf<EDF_pdf_data>(
        data, state, g, light_profile_id, multiplier, global_distribution, global_frame);
}

BSDF_API void measured_edf_auxiliary(
    EDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    //
    const unsigned light_profile_id,
    const float multiplier,
    const bool global_distribution,
    const float3x3 &global_frame,
    const float3 &tangent_u,
    const int handle)
{
    no_emission(data);
}


/////////////////////////////////////////////////////////////////////
// mixing EDFs
/////////////////////////////////////////////////////////////////////

BSDF_API void normalized_mix_edf_sample(
    EDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const EDF_component *components,
    const unsigned int num_components)
{
    mix_df_sample<EDF_sample_data, EDF_component, true>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void normalized_mix_edf_evaluate(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const EDF_component *components,
    const unsigned int num_components)
{
    mix_df_evaluate<EDF_evaluate_data, EDF_component, true>(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void normalized_mix_edf_pdf(
    EDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const EDF_component *components,
    const unsigned int num_components)
{
    mix_df_pdf<EDF_pdf_data, EDF_component, true>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void normalized_mix_edf_auxiliary(
    EDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const EDF_component *components,
    const unsigned int num_components)
{
    no_emission(data);
    //mix_df_auxiliary<EDF_sample_data, EDF_component, true>((
    //  data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void color_normalized_mix_edf_sample(
    EDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_EDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_sample<EDF_sample_data, color_EDF_component, true>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void color_normalized_mix_edf_evaluate(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_EDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_evaluate<EDF_evaluate_data, color_EDF_component, true>(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void color_normalized_mix_edf_pdf(
    EDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_EDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_pdf<EDF_pdf_data, color_EDF_component, true>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void color_normalized_mix_edf_auxiliary(
    EDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_EDF_component *components,
    const unsigned int num_components)
{
    no_emission(data);
    //color_mix_df_auxiliary<EDF_auxiliary_data, color_EDF_component, true>(
    //  data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void clamped_mix_edf_sample(
    EDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const EDF_component *components,
    const unsigned int num_components)
{
    clamped_mix_df_sample(data, state, inherited_normal, components, num_components);
}

BSDF_API void clamped_mix_edf_evaluate(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const EDF_component *components,
    const unsigned int num_components)
{
    clamped_mix_df_evaluate(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void clamped_mix_edf_pdf(
    EDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const EDF_component *components,
    const unsigned int num_components)
{
    clamped_mix_df_pdf(data, state, inherited_normal, components, num_components);
}

BSDF_API void clamped_mix_edf_auxiliary(
    EDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const EDF_component *components,
    const unsigned int num_components)
{
    no_emission(data);
    //clamped_mix_df_auxiliary(
    //  data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void color_clamped_mix_edf_sample(
    EDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_EDF_component *components,
    const unsigned int num_components)
{
    color_clamped_mix_df_sample(data, state, inherited_normal, components, num_components);
}

BSDF_API void color_clamped_mix_edf_evaluate(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_EDF_component *components,
    const unsigned int num_components)
{
    color_clamped_mix_df_evaluate(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void color_clamped_mix_edf_pdf(
    EDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_EDF_component *components,
    const unsigned int num_components)
{
    color_clamped_mix_df_pdf(data, state, inherited_normal, components, num_components);
}

BSDF_API void color_clamped_mix_edf_auxiliary(
    EDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_EDF_component *components,
    const unsigned int num_components)
{
    no_emission(data);
    //color_clamped_mix_df_auxiliary(
    //  data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void unbounded_mix_edf_sample(
    EDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const EDF_component *components,
    const unsigned int num_components)
{
    mix_df_sample<EDF_sample_data, EDF_component, false>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void unbounded_mix_edf_evaluate(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const EDF_component *components,
    const unsigned int num_components)
{
    mix_df_evaluate<EDF_evaluate_data, EDF_component, false>(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void unbounded_mix_edf_pdf(
    EDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const EDF_component *components,
    const unsigned int num_components)
{
    mix_df_pdf<EDF_pdf_data, EDF_component, false>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void unbounded_mix_edf_auxiliary(
    EDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const EDF_component *components,
    const unsigned int num_components)
{
    no_emission(data);
    //mix_df_auxiliary<EDF_sample_data, EDF_component, false>((
    //  data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void color_unbounded_mix_edf_sample(
    EDF_sample_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_EDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_sample<EDF_sample_data, color_EDF_component, false>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void color_unbounded_mix_edf_evaluate(
    EDF_evaluate_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_EDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_evaluate<EDF_evaluate_data, color_EDF_component, false>(
        data, state, inherited_normal, inherited_weight, components, num_components);
}

BSDF_API void color_unbounded_mix_edf_pdf(
    EDF_pdf_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_EDF_component *components,
    const unsigned int num_components)
{
    color_mix_df_pdf<EDF_pdf_data, color_EDF_component, false>(
        data, state, inherited_normal, components, num_components);
}

BSDF_API void color_unbounded_mix_edf_auxiliary(
    EDF_auxiliary_data *data,
    State *state,
    const float3 &inherited_normal,
    const color_sample &inherited_weight,
    const color_EDF_component *components,
    const unsigned int num_components)
{
    no_emission(data);
    //color_mix_df_auxiliary<EDF_auxiliary_data, color_EDF_component, false>(
    //  data, state, inherited_normal, inherited_weight, components, num_components);
}


