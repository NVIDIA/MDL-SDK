/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// examples/mdl_core/df_vulkan/mdl_runtime.glsl

// Expected defines:
//   MDL_SET_MATERIAL_TEXTURES_2D         : The set index for the array of material 2D textures
//   MDL_SET_MATERIAL_TEXTURES_3D         : The set index for the array of material 3D textures
//   MDL_SET_MATERIAL_ARGUMENT_BLOCK      : The set index for the material argument block buffer
//   MDL_SET_MATERIAL_RO_DATA_SEGMENT     : The set index for the material read-only data segment buffer
//   MDL_SET_MBSDF_DATA                   : The set index for the measured BSDF resources
//   MDL_SET_LIGHTPROFILE_DATA            : The set index for the light profile resources
//   MDL_BINDING_MATERIAL_TEXTURES_2D     : The binding index for the array of material 2D textures
//   MDL_BINDING_MATERIAL_TEXTURES_3D     : The binding index for the array of material 3D textures
//   MDL_BINDING_MATERIAL_ARGUMENT_BLOCK  : The binding index for the material argument block buffer
//   MDL_BINDING_MATERIAL_RO_DATA_SEGMENT : The binding index for the material read-only data segment buffer
//   MDL_BINDING_MBSDF_PART_DATA          : The binding index for the per-(mbsdf,part) metadata SSBO
//   MDL_BINDING_MBSDF_EVAL_DATA          : The binding index for the array of measured-BSDF 3D eval volumes
//   MDL_BINDING_MBSDF_SAMPLE_DATA        : The binding index for the array of measured-BSDF CDF SSBOs
//   MDL_BINDING_MBSDF_ALBEDO_DATA        : The binding index for the array of measured-BSDF albedo SSBOs
//   MDL_BINDING_LIGHTPROFILE_DATA        : The binding index for the light-profile metadata SSBO
//   MDL_BINDING_LIGHTPROFILE_EVAL_DATA   : The binding index for the array of light-profile 2D eval textures
//   MDL_BINDING_LIGHTPROFILE_SAMPLE_DATA : The binding index for the array of light-profile CDF SSBOs
//   NUM_TEX_RESULTS                      : The size of the texture results cache (only defined if size > 0)
//   USE_RO_DATA_SEGMENT                  : Defined if the read-only data segment is enabled
//   MDL_NUM_MBSDFS                       : Number of measured-BSDF resources, excluding slot 0 (invalid).
//                                          Defaults to 0 if not provided by the host.
//   MDL_NUM_LIGHTPROFILES                : Number of light-profile resources, excluding slot 0 (invalid).
//                                          Defaults to 0 if not provided by the host.
//   MDL_SPECTRAL_RENDERING               : Defined to enable spectral rendering mode
//   MDL_DF_SPECTRAL_SAMPLES              : Number of spectral samples per path (must be propagated by
//                                          the host so that it matches the C++ value from
//                                          <mi/mdl/mdl_spectral_support.h>)

#ifndef MDL_RUNTIME_GLSL
#define MDL_RUNTIME_GLSL

// Shared API types used by both the path tracer and the MDL generated GLSL.
// See the comment at the top of mdl_target_code_types.glsl for details on
// why the API types are kept in a separate file.
#include "mdl_target_code_types.glsl"

#extension GL_EXT_nonuniform_qualifier : require

#ifndef MDL_NUM_MBSDFS
#define MDL_NUM_MBSDFS 0
#endif

#ifndef MDL_NUM_LIGHTPROFILES
#define MDL_NUM_LIGHTPROFILES 0
#endif

// Mathematical constants used by the runtime helpers below.
#define MDL_PI          3.14159265358979323846
#define MDL_ONE_OVER_PI 0.318309886183790671538

// The arrays of material textures used in the texturing functions
layout(set = MDL_SET_MATERIAL_TEXTURES_2D, binding = MDL_BINDING_MATERIAL_TEXTURES_2D)
uniform sampler2D uMaterialTextures2D[];

layout(set = MDL_SET_MATERIAL_TEXTURES_3D, binding = MDL_BINDING_MATERIAL_TEXTURES_3D)
uniform sampler3D uMaterialTextures3D[];

// The material argument block used for dynamic parameters in class compilation mode
layout(std430, set = MDL_SET_MATERIAL_ARGUMENT_BLOCK, binding = MDL_BINDING_MATERIAL_ARGUMENT_BLOCK)
readonly restrict buffer ArgumentBlockBuffer
{
    uint uMaterialArgumentBlock[];
};

#ifdef USE_RO_DATA_SEGMENT
// The read-only data segment
layout(std430, set = MDL_SET_MATERIAL_RO_DATA_SEGMENT, binding = MDL_BINDING_MATERIAL_RO_DATA_SEGMENT)
readonly restrict buffer RODataSegmentBuffer
{
    uint uMaterialRODataSegment[];
};
#endif // USE_RO_DATA_SEGMENT


// ------------------------------------------------------------------------------------------------
// Argument block access for dynamic parameters in class compilation mode
// ------------------------------------------------------------------------------------------------

float mdl_read_argblock_as_float(int offs)
{
    return uintBitsToFloat(uMaterialArgumentBlock[offs >> 2]);
}

double mdl_read_argblock_as_double(int offs)
{
    return packDouble2x32(
        uvec2(uMaterialArgumentBlock[offs >> 2], uMaterialArgumentBlock[(offs >> 2) + 1]));
}

int mdl_read_argblock_as_int(int offs)
{
    return int(uMaterialArgumentBlock[offs >> 2]);
}

uint mdl_read_argblock_as_uint(int offs)
{
    return uMaterialArgumentBlock[offs >> 2];
}

bool mdl_read_argblock_as_bool(int offs)
{
    uint val = uMaterialArgumentBlock[offs >> 2];
    return (val & (0xff << (8 * (offs & 3)))) != 0;
}


// ------------------------------------------------------------------------------------------------
// Read-only data access via read functions
// ------------------------------------------------------------------------------------------------

#ifdef USE_RO_DATA_SEGMENT

float mdl_read_rodata_as_float(int offs)
{
    return uintBitsToFloat(uMaterialRODataSegment[offs >> 2]);
}

double mdl_read_rodata_as_double(int offs)
{
    return packDouble2x32(
        uvec2(uMaterialRODataSegment[offs >> 2], uMaterialRODataSegment[(offs >> 2) + 1]));
}

int mdl_read_rodata_as_int(int offs)
{
    return int(uMaterialRODataSegment[offs >> 2]);
}

uint mdl_read_rodata_as_uint(int offs)
{
    return uMaterialRODataSegment[offs >> 2];
}

bool mdl_read_rodata_as_bool(int offs)
{
    uint val = uMaterialRODataSegment[offs >> 2];
    return (val & (0xff << (8 * (offs & 3)))) != 0;
}

#endif // USE_RO_DATA_SEGMENT


//-----------------------------------------------------------------------------
// Texture helper functions
//-----------------------------------------------------------------------------

// corresponds to ::tex::texture_isvalid(uniform texture_2d tex)
// corresponds to ::tex::texture_isvalid(uniform texture_3d tex)
// corresponds to ::tex::texture_isvalid(uniform texture_cube tex) // not supported by this example
// corresponds to ::tex::texture_isvalid(uniform texture_ptex tex) // not supported by this example
bool tex_texture_isvalid(int tex)
{
    // assuming that there is no indexing out of bounds of the texture arrays
    return tex != 0; // invalid texture
}

// helper function to realize wrap and crop.
// Out of bounds case for TEX_WRAP_CLIP must already be handled.
float apply_wrap_and_crop(float coord, int wrap, vec2 crop, int res)
{
    if (wrap != TEX_WRAP_REPEAT || crop.x != 0.0 || crop.y != 1.0)
    {
        if (wrap == TEX_WRAP_REPEAT)
        {
            coord -= floor(coord);
        }
        else
        {
            if (wrap == TEX_WRAP_MIRRORED_REPEAT)
            {
                float floored_val = floor(coord);
                if ((int(floored_val) & 1) != 0)
                    coord = 1 - (coord - floored_val);
                else
                    coord -= floored_val;
            }
            float inv_hdim = 0.5 / float(res);
            coord = clamp(coord, inv_hdim, 1.0 - inv_hdim);
        }
        coord = coord * (crop.y - crop.x) + crop.x;
    }
    return coord;
}

// Modify texture coordinates to get better texture filtering,
// see http://www.iquilezles.org/www/articles/texture/texture.htm
vec2 apply_smootherstep_filter(vec2 uv, ivec2 size)
{
    vec2 res = uv * vec2(size) + 0.5;
    vec2 i = floor(res);
    vec2 f = res - i;
    f = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    return ((i + f) - 0.5) / vec2(size);
}


//-----------------------------------------------------------------------------
// Texture function implementations, 2D
//-----------------------------------------------------------------------------

// corresponds to ::tex::width(uniform texture_2d tex, int2 uv_tile, float frame)
int tex_width_2d(int tex, ivec2 uv_tile, float frame)
{
    if (tex == 0) return 0; // invalid texture
    return textureSize(uMaterialTextures2D[nonuniformEXT(tex - 1)], 0).x;
}

// corresponds to ::tex::height(uniform texture_2d tex, int2 uv_tile, float frame)
int tex_height_2d(int tex, ivec2 uv_tile, float frame)
{
    if (tex == 0) return 0; // invalid texture
    return textureSize(uMaterialTextures2D[nonuniformEXT(tex - 1)], 0).y;
}

// corresponds to ::tex::lookup_float4(uniform texture_2d tex, float2 coord, ...)
vec4 tex_lookup_float4_2d(int tex, vec2 coord, int wrap_u, int wrap_v, vec2 crop_u, vec2 crop_v, float frame)
{
    if (tex == 0) return vec4(0.0); // invalid texture

    if (wrap_u == TEX_WRAP_CLIP && (coord.x < 0.0 || coord.x >= 1.0))
        return vec4(0.0);
    if (wrap_v == TEX_WRAP_CLIP && (coord.y < 0.0 || coord.y >= 1.0))
        return vec4(0.0);

    ivec2 tex_size = textureSize(uMaterialTextures2D[nonuniformEXT(tex - 1)], 0);
    coord.x = apply_wrap_and_crop(coord.x, wrap_u, crop_u, tex_size.x);
    coord.y = apply_wrap_and_crop(coord.y, wrap_v, crop_v, tex_size.y);
    coord = apply_smootherstep_filter(coord, tex_size);

    return textureLod(uMaterialTextures2D[nonuniformEXT(tex - 1)], coord, 0.0);
}

vec3 tex_lookup_float3_2d(int tex, vec2 coord, int wrap_u, int wrap_v, vec2 crop_u, vec2 crop_v, float frame)
{
    return tex_lookup_float4_2d(tex, coord, wrap_u, wrap_v, crop_u, crop_v, frame).xyz;
}

vec3 tex_lookup_color_2d(int tex, vec2 coord, int wrap_u, int wrap_v, vec2 crop_u, vec2 crop_v, float frame)
{
    return tex_lookup_float4_2d(tex, coord, wrap_u, wrap_v, crop_u, crop_v, frame).xyz;
}

vec2 tex_lookup_float2_2d(int tex, vec2 coord, int wrap_u, int wrap_v, vec2 crop_u, vec2 crop_v, float frame)
{
    return tex_lookup_float4_2d(tex, coord, wrap_u, wrap_v, crop_u, crop_v, frame).xy;
}

float tex_lookup_float_2d(int tex, vec2 coord, int wrap_u, int wrap_v, vec2 crop_u, vec2 crop_v, float frame)
{
    return tex_lookup_float4_2d(tex, coord, wrap_u, wrap_v, crop_u, crop_v, frame).x;
}

#ifdef ENABLE_DERIVATIVES
vec4 tex_lookup_deriv_float4_2d(
    int tex, Derived_float2 coord, int wrap_u, int wrap_v, vec2 crop_u, vec2 crop_v, float frame)
{
    if (tex == 0) return vec4(0.0);

    if (wrap_u == TEX_WRAP_CLIP && (coord.val.x < 0.0 || coord.val.x >= 1.0))
        return vec4(0.0);
    if (wrap_v == TEX_WRAP_CLIP && (coord.val.y < 0.0 || coord.val.y >= 1.0))
        return vec4(0.0);

    ivec2 tex_size = textureSize(uMaterialTextures2D[nonuniformEXT(tex - 1)], 0);
    coord.val.x = apply_wrap_and_crop(coord.val.x, wrap_u, crop_u, tex_size.x);
    coord.val.y = apply_wrap_and_crop(coord.val.y, wrap_v, crop_v, tex_size.y);
    coord.val = apply_smootherstep_filter(coord.val, tex_size);

    // Use the original gradients for the texture footprint after wrapping and cropping.
    return textureGrad(uMaterialTextures2D[nonuniformEXT(tex - 1)], coord.val, coord.dx, coord.dy);
}

vec3 tex_lookup_deriv_float3_2d(
    int tex, Derived_float2 coord, int wrap_u, int wrap_v, vec2 crop_u, vec2 crop_v, float frame)
{
    return tex_lookup_deriv_float4_2d(tex, coord, wrap_u, wrap_v, crop_u, crop_v, frame).xyz;
}

vec3 tex_lookup_deriv_color_2d(
    int tex, Derived_float2 coord, int wrap_u, int wrap_v, vec2 crop_u, vec2 crop_v, float frame)
{
    return tex_lookup_deriv_float4_2d(tex, coord, wrap_u, wrap_v, crop_u, crop_v, frame).xyz;
}

vec2 tex_lookup_deriv_float2_2d(
    int tex, Derived_float2 coord, int wrap_u, int wrap_v, vec2 crop_u, vec2 crop_v, float frame)
{
    return tex_lookup_deriv_float4_2d(tex, coord, wrap_u, wrap_v, crop_u, crop_v, frame).xy;
}

float tex_lookup_deriv_float_2d(
    int tex, Derived_float2 coord, int wrap_u, int wrap_v, vec2 crop_u, vec2 crop_v, float frame)
{
    return tex_lookup_deriv_float4_2d(tex, coord, wrap_u, wrap_v, crop_u, crop_v, frame).x;
}
#endif

// corresponds to ::tex::texel_float4(uniform texture_2d tex, int2 coord, int2 uv_tile, float frame)
vec4 tex_texel_float4_2d(int tex, ivec2 coord, ivec2 uv_tile, float frame)
{
    if (tex == 0) return vec4(0.0); // invalid texture

    ivec2 res = textureSize(uMaterialTextures2D[nonuniformEXT(tex - 1)], 0);
    if (coord.x < 0 || coord.y < 0 || coord.x >= res.x || coord.y >= res.y)
        return vec4(0.0); // out of bounds

    return texelFetch(uMaterialTextures2D[nonuniformEXT(tex - 1)], coord, 0);
}

vec3 tex_texel_float3_2d(int tex, ivec2 coord, ivec2 uv_tile, float frame)
{
    return tex_texel_float4_2d(tex, coord, uv_tile, frame).xyz;
}

vec3 tex_texel_color_2d(int tex, ivec2 coord, ivec2 uv_tile, float frame)
{
    return tex_texel_float4_2d(tex, coord, uv_tile, frame).xyz;
}

vec2 tex_texel_float2_2d(int tex, ivec2 coord, ivec2 uv_tile, float frame)
{
    return tex_texel_float4_2d(tex, coord, uv_tile, frame).xy;
}

float tex_texel_float_2d(int tex, ivec2 coord, ivec2 uv_tile, float frame)
{
    return tex_texel_float4_2d(tex, coord, uv_tile, frame).x;
}


//-----------------------------------------------------------------------------
// Texture function implementations, 3D
//-----------------------------------------------------------------------------

// corresponds to ::tex::width(uniform texture_3d tex, float frame)
int tex_width_3d(int tex, float frame)
{
    if (tex == 0) return 0; // invalid texture
    return textureSize(uMaterialTextures3D[nonuniformEXT(tex - 1)], 0).x;
}

// corresponds to ::tex::height(uniform texture_3d tex, float frame)
int tex_height_3d(int tex, float frame)
{
    if (tex == 0) return 0; // invalid texture
    return textureSize(uMaterialTextures3D[nonuniformEXT(tex - 1)], 0).y;
}

// corresponds to ::tex::depth(uniform texture_3d tex, float frame)
int tex_depth_3d(int tex, float frame)
{
    if (tex == 0) return 0; // invalid texture
    return textureSize(uMaterialTextures3D[nonuniformEXT(tex - 1)], 0).z;
}

// corresponds to ::tex::lookup_float4(uniform texture_3d tex, float3 coord, ...)
vec4 tex_lookup_float4_3d(int tex, vec3 coord, int wrap_u, int wrap_v, int wrap_w, vec2 crop_u, vec2 crop_v, vec2 crop_w, float frame)
{
    if (tex == 0) return vec4(0.0); // invalid texture

    if (wrap_u == TEX_WRAP_CLIP && (coord.x < 0.0 || coord.x >= 1.0))
        return vec4(0.0);
    if (wrap_v == TEX_WRAP_CLIP && (coord.y < 0.0 || coord.y >= 1.0))
        return vec4(0.0);
    if (wrap_w == TEX_WRAP_CLIP && (coord.z < 0.0 || coord.z >= 1.0))
        return vec4(0.0);

    ivec3 tex_size = textureSize(uMaterialTextures3D[nonuniformEXT(tex - 1)], 0);
    coord.x = apply_wrap_and_crop(coord.x, wrap_u, crop_u, tex_size.x);
    coord.y = apply_wrap_and_crop(coord.y, wrap_v, crop_v, tex_size.y);
    coord.z = apply_wrap_and_crop(coord.z, wrap_w, crop_w, tex_size.z);

    return texture(uMaterialTextures3D[nonuniformEXT(tex - 1)], coord);
}

vec3 tex_lookup_float3_3d(int tex, vec3 coord, int wrap_u, int wrap_v, int wrap_w, vec2 crop_u, vec2 crop_v, vec2 crop_w, float frame)
{
    return tex_lookup_float4_3d(tex, coord, wrap_u, wrap_v, wrap_w, crop_u, crop_v, crop_w, frame).xyz;
}

vec3 tex_lookup_color_3d(int tex, vec3 coord, int wrap_u, int wrap_v, int wrap_w, vec2 crop_u, vec2 crop_v, vec2 crop_w, float frame)
{
    return tex_lookup_float4_3d(tex, coord, wrap_u, wrap_v, wrap_w, crop_u, crop_v, crop_w, frame).xyz;
}

vec2 tex_lookup_float2_3d(int tex, vec3 coord, int wrap_u, int wrap_v, int wrap_w, vec2 crop_u, vec2 crop_v, vec2 crop_w, float frame)
{
    return tex_lookup_float4_3d(tex, coord, wrap_u, wrap_v, wrap_w, crop_u, crop_v, crop_w, frame).xy;
}

float tex_lookup_float_3d(int tex, vec3 coord, int wrap_u, int wrap_v, int wrap_w, vec2 crop_u, vec2 crop_v, vec2 crop_w, float frame)
{
    return tex_lookup_float4_3d(tex, coord, wrap_u, wrap_v, wrap_w, crop_u, crop_v, crop_w, frame).x;
}

// corresponds to ::tex::texel_float4(uniform texture_3d tex, int3 coord, float frame)
vec4 tex_texel_float4_3d(int tex, ivec3 coord, float frame)
{
    if (tex == 0) return vec4(0.0); // invalid texture

    ivec3 res = textureSize(uMaterialTextures3D[nonuniformEXT(tex - 1)], 0);
    if (coord.x < 0 || coord.y < 0 || coord.z < 0 || coord.x >= res.x || coord.y >= res.y || coord.z >= res.z)
        return vec4(0.0); // out of bounds

    return texelFetch(uMaterialTextures3D[nonuniformEXT(tex - 1)], coord, 0);
}

vec3 tex_texel_float3_3d(int tex, ivec3 coord, float frame)
{
    return tex_texel_float4_3d(tex, coord, frame).xyz;
}

vec3 tex_texel_color_3d(int tex, ivec3 coord, float frame)
{
    return tex_texel_float4_3d(tex, coord, frame).xyz;
}

vec2 tex_texel_float2_3d(int tex, ivec3 coord, float frame)
{
    return tex_texel_float4_3d(tex, coord, frame).xy;
}

float tex_texel_float_3d(int tex, ivec3 coord, float frame)
{
    return tex_texel_float4_3d(tex, coord, frame).x;
}


// ------------------------------------------------------------------------------------------------
// Texture function implementations, Cube (not supported by this example)
// ------------------------------------------------------------------------------------------------

// corresponds to ::tex::width(uniform texture_cube tex)
int tex_width_cube(int tex)
{
    return 0;
}

// corresponds to ::tex::height(uniform texture_cube tex)
int tex_height_cube(int tex)
{
    return 0;
}

// corresponds to ::tex::lookup_float4(uniform texture_cube tex, float3 coord)
vec4 tex_lookup_float4_cube(int tex, vec3 coord)
{
    return vec4(0.0);
}

vec3 tex_lookup_float3_cube(int tex, vec3 coord)
{
    return tex_lookup_float4_cube(tex, coord).xyz;
}

vec3 tex_lookup_color_cube(int tex, vec3 coord)
{
    return tex_lookup_float4_cube(tex, coord).xyz;
}

vec2 tex_lookup_float2_cube(int tex, vec3 coord)
{
    return tex_lookup_float4_cube(tex, coord).xy;
}

float tex_lookup_float_cube(int tex, vec3 coord)
{
    return tex_lookup_float4_cube(tex, coord).x;
}

// corresponds to ::tex::texel_float4(uniform texture_cube tex, int3 coord)
vec4 tex_texel_float4_cube(int tex, ivec3 coord)
{
    return vec4(0.0);
}

vec3 tex_texel_float3_cube(int tex, ivec3 coord)
{
    return tex_texel_float4_cube(tex, coord).xyz;
}

vec3 tex_texel_color_cube(int tex, ivec3 coord)
{
    return tex_texel_float4_cube(tex, coord).xyz;
}

vec2 tex_texel_float2_cube(int tex, ivec3 coord)
{
    return tex_texel_float4_cube(tex, coord).xy;
}

float tex_texel_float_cube(int tex, ivec3 coord)
{
    return tex_texel_float4_cube(tex, coord).x;
}


//-----------------------------------------------------------------------------
// Texture function implementations, PTEX (not supported by this example)
//-----------------------------------------------------------------------------

vec4 tex_lookup_float4_ptex(int tex, int channel)
{
    return vec4(0.0);
}

vec3 tex_lookup_float3_ptex(int tex, int channel)
{
    return tex_lookup_float4_ptex(tex, channel).xyz;
}

vec3 tex_lookup_color_ptex(int tex, int channel)
{
    return tex_lookup_float3_ptex(tex, channel);
}

vec2 tex_lookup_float2_ptex(int tex, int channel)
{
    return tex_lookup_float4_ptex(tex, channel).xy;
}

float tex_lookup_float_ptex(int tex, int channel)
{
    return tex_lookup_float4_ptex(tex, channel).x;
}


// ------------------------------------------------------------------------------------------------
// Light Profiles resource layouts
// ------------------------------------------------------------------------------------------------
// Declared independently of MDL_NUM_MBSDFS so IES-only materials still compile. Empty arrays
// are fine via the partially-bound descriptor flag when MDL_NUM_LIGHTPROFILES == 0.

struct LightprofileData
{
    uvec2 angular_resolution;      // (theta count, phi count)
    vec2  inv_angular_resolution;  // (1/theta, 1/phi)
    vec2  theta_phi_start;         // start of the grid
    vec2  theta_phi_delta;         // angular step size
    vec2  theta_phi_inv_delta;     // inverse step size
    float candela_multiplier;      // factor to rescale the normalized data
    float total_power;
};

layout(std430, set = MDL_SET_LIGHTPROFILE_DATA, binding = MDL_BINDING_LIGHTPROFILE_DATA)
readonly restrict buffer LightprofileDataBuffer
{
    LightprofileData uLightprofileData[];
};

layout(set = MDL_SET_LIGHTPROFILE_DATA, binding = MDL_BINDING_LIGHTPROFILE_EVAL_DATA)
uniform sampler2D uLightprofileEvalData[];

layout(std430, set = MDL_SET_LIGHTPROFILE_DATA, binding = MDL_BINDING_LIGHTPROFILE_SAMPLE_DATA)
readonly restrict buffer LightprofileSampleDataBuffer
{
    float data[];
} uLightprofileSampleData[];


// ------------------------------------------------------------------------------------------------
// Measured BSDFs function implementations
// ------------------------------------------------------------------------------------------------
//
// Each measured-BSDF resource (an MDL bsdf_measurement) has two parts (reflection and
// transmission). Each part either has source data (has_data = 1) or is missing entirely
// (has_data = 0); a missing part returns the invalid-measurement values to MDL.
//
// For each part that has data we keep:
//   * A 3D RGBA32F evaluation volume (sampler3D, normalized coords: phi_delta, theta_out,
//     theta_in). 1-channel measurements are uploaded with the value replicated into RGB.
//   * A single combined CDF SSBO of size cdf_theta_size + cdf_theta_size * res_y; the first
//     holds the CDFs of theta_out for each theta_in; the second block holds, for each
//     (theta_in, theta_out) combination, the CDF of phi_delta.
//   * A 1D albedo buffer with one float per theta_in step (the per-direction albedo).
//
// The metadata (resolution, channels, has_data flag, max albedo) is stored in a single std430
// SSBO holding one MbsdfPartData entry per (measurement, part), in measurement-major order:
// slot = 2 * (bm_idx - 1) + part.
//
// All resources are guarded by MDL_NUM_MBSDFS > 0; otherwise the runtime falls back to
// returning the invalid-measurement values (zero / false) without touching the descriptors,
// which keeps the example usable for materials that do not reference measured BSDFs.
// ------------------------------------------------------------------------------------------------

#if MDL_NUM_MBSDFS > 0

struct MbsdfPartData
{
    uvec2 angular_resolution;     // (theta count, phi count); zero if !has_data
    vec2  inv_angular_resolution; // (1/theta, 1/phi); zero if !has_data
    uint  num_channels;           // 1 or 3 (0 if !has_data)
    uint  has_data;               // 0 or 1
    float max_albedo;
    float _pad;
};

layout(std430, set = MDL_SET_MBSDF_DATA, binding = MDL_BINDING_MBSDF_PART_DATA)
readonly restrict buffer MbsdfPartDataBuffer
{
    MbsdfPartData uMbsdfPartData[];
};

layout(set = MDL_SET_MBSDF_DATA, binding = MDL_BINDING_MBSDF_EVAL_DATA)
uniform sampler3D uMbsdfEvalData[];

layout(std430, set = MDL_SET_MBSDF_DATA, binding = MDL_BINDING_MBSDF_SAMPLE_DATA)
readonly restrict buffer MbsdfSampleDataBuffer
{
    float data[];
} uMbsdfSampleData[];

layout(std430, set = MDL_SET_MBSDF_DATA, binding = MDL_BINDING_MBSDF_ALBEDO_DATA)
readonly restrict buffer MbsdfAlbedoDataBuffer
{
    float data[];
} uMbsdfAlbedoData[];

// Compute the slot index for a given measurement / part pair. Slot 0 is the "invalid"
// measurement (i.e. bm_idx == 0) which is never bound; valid measurements start at bm_idx == 1.
int mbsdf_part_slot(int bm_idx, int part)
{
    return 2 * (bm_idx - 1) + part;
}

// Compute the 3D lookup coordinate (phi_delta, theta_out, theta_in) in normalized space.
// Mirrors bsdf_compute_uvw() in texture_support_cuda.h.
vec3 mbsdf_compute_uvw(vec2 theta_phi_in, vec2 theta_phi_out)
{
    // assuming each phi is between -pi and pi
    float u = theta_phi_out.y - theta_phi_in.y;
    if (u < 0.0) u += 2.0 * MDL_PI;
    if (u > MDL_PI) u = 2.0 * MDL_PI - u;
    u *= MDL_ONE_OVER_PI;

    float v = theta_phi_out.x * (2.0 * MDL_ONE_OVER_PI);
    float w = theta_phi_in.x  * (2.0 * MDL_ONE_OVER_PI);
    return vec3(u, v, w);
}

// Binary search for the smallest index m with cdf[m] >= xi within a buffer slice.
// Mirrors sample_cdf() in texture_support_cuda.h, but operates on an SSBO slice
// defined by [base_offset, base_offset + cdf_size).
uint mbsdf_sample_cdf(int slot, uint base_offset, uint cdf_size, float xi)
{
    uint li = 0u;
    uint ri = cdf_size - 1u;
    uint m = (li + ri) / 2u;
    while (ri > li)
    {
        if (xi < uMbsdfSampleData[nonuniformEXT(slot)].data[base_offset + m])
            ri = m;
        else
            li = m + 1u;
        m = (li + ri) / 2u;
    }
    return m;
}

#endif // MDL_NUM_MBSDFS > 0

bool df_bsdf_measurement_isvalid(int bm_idx)
{
#if MDL_NUM_MBSDFS > 0
    return bm_idx > 0 && (bm_idx - 1) < MDL_NUM_MBSDFS;
#else
    return false;
#endif
}

ivec3 df_bsdf_measurement_resolution(int bm_idx, int part)
{
#if MDL_NUM_MBSDFS > 0
    if (bm_idx <= 0 || (bm_idx - 1) >= MDL_NUM_MBSDFS || part < 0 || part > 1)
        return ivec3(0);

    int slot = mbsdf_part_slot(bm_idx, part);
    MbsdfPartData pd = uMbsdfPartData[slot];
    if (pd.has_data == 0u)
        return ivec3(0);

    return ivec3(pd.angular_resolution.x, pd.angular_resolution.y, pd.num_channels);
#else
    return ivec3(0);
#endif
}

vec3 df_bsdf_measurement_evaluate(int bm_idx, vec2 theta_phi_in, vec2 theta_phi_out, int part)
{
#if MDL_NUM_MBSDFS > 0
    if (bm_idx <= 0 || (bm_idx - 1) >= MDL_NUM_MBSDFS || part < 0 || part > 1)
        return vec3(0.0);

    int slot = mbsdf_part_slot(bm_idx, part);
    if (uMbsdfPartData[slot].has_data == 0u)
        return vec3(0.0);

    vec3 uvw = mbsdf_compute_uvw(theta_phi_in, theta_phi_out);
    // 1-channel measurements are uploaded with their value replicated into RGBA so the
    // same sampler is used for both cases (see prepare_mbsdf_part on the host).
    return texture(uMbsdfEvalData[nonuniformEXT(slot)], uvw).rgb;
#else
    return vec3(0.0);
#endif
}

vec3 df_bsdf_measurement_sample(int bm_idx, vec2 theta_phi_out, vec3 xi, int part)
{
#if MDL_NUM_MBSDFS > 0
    vec3 result = vec3(-1.0, -1.0, 0.0); // negative theta means absorption

    if (bm_idx <= 0 || (bm_idx - 1) >= MDL_NUM_MBSDFS || part < 0 || part > 1)
        return result;

    int slot = mbsdf_part_slot(bm_idx, part);
    MbsdfPartData pd = uMbsdfPartData[slot];
    if (pd.has_data == 0u)
        return result;

    uvec2 res = pd.angular_resolution;
    if (res.x < 1u || res.y < 1u)
        return result;

    uint idx_theta_out = uint(theta_phi_out.x * (2.0 * MDL_ONE_OVER_PI) * float(res.x));
    idx_theta_out = min(idx_theta_out, res.x - 1u);

    // sample theta_in
    float xi0 = xi.x;
    uint cdf_theta_base = idx_theta_out * res.x; // first block holds res.x*res.x values
    uint idx_theta_in = mbsdf_sample_cdf(slot, cdf_theta_base, res.x, xi0);

    float prob_theta = uMbsdfSampleData[nonuniformEXT(slot)].data[cdf_theta_base + idx_theta_in];
    if (idx_theta_in > 0u)
    {
        float tmp = uMbsdfSampleData[nonuniformEXT(slot)].data[cdf_theta_base + idx_theta_in - 1u];
        prob_theta -= tmp;
        xi0 -= tmp;
    }
    xi0 /= prob_theta;

    // sample phi
    float xi1 = xi.y;
    uint cdf_phi_base = (res.x * res.x) +
                       (idx_theta_out * res.x + idx_theta_in) * res.y;

    bool flip = (xi1 > 0.5);
    if (flip)
        xi1 = 1.0 - xi1;
    xi1 *= 2.0;

    uint idx_phi = mbsdf_sample_cdf(slot, cdf_phi_base, res.y, xi1);
    float prob_phi = uMbsdfSampleData[nonuniformEXT(slot)].data[cdf_phi_base + idx_phi];
    if (idx_phi > 0u)
    {
        float tmp = uMbsdfSampleData[nonuniformEXT(slot)].data[cdf_phi_base + idx_phi - 1u];
        prob_phi -= tmp;
        xi1 -= tmp;
    }
    xi1 /= prob_phi;

    // compute direction
    vec2 inv_res = pd.inv_angular_resolution;
    float s_theta = 0.5 * MDL_PI * inv_res.x;
    float s_phi   = MDL_PI      * inv_res.y;

    float cos_theta_0 = cos(float(idx_theta_in)      * s_theta);
    float cos_theta_1 = cos(float(idx_theta_in + 1u) * s_theta);

    // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
    float cos_theta = cos_theta_0 + xi1 * (cos_theta_1 - cos_theta_0);
    result.x = acos(cos_theta);
    result.y = (float(idx_phi) + xi0) * s_phi;

    if (flip)
        result.y = 2.0 * MDL_PI - result.y;

    // align phi
    result.y += (theta_phi_out.y > 0.0) ? theta_phi_out.y : (2.0 * MDL_PI + theta_phi_out.y);
    if (result.y > 2.0 * MDL_PI) result.y -= 2.0 * MDL_PI;
    if (result.y > MDL_PI)       result.y = -2.0 * MDL_PI + result.y; // to [-pi, pi]

    result.z = prob_theta * prob_phi * 0.5
             / (s_phi * (cos_theta_0 - cos_theta_1));

    return result;
#else
    return vec3(0.0);
#endif
}

float df_bsdf_measurement_pdf(int bm_idx, vec2 theta_phi_in, vec2 theta_phi_out, int part)
{
#if MDL_NUM_MBSDFS > 0
    if (bm_idx <= 0 || (bm_idx - 1) >= MDL_NUM_MBSDFS || part < 0 || part > 1)
        return 0.0;

    int slot = mbsdf_part_slot(bm_idx, part);
    MbsdfPartData pd = uMbsdfPartData[slot];
    if (pd.has_data == 0u)
        return 0.0;

    uvec2 res = pd.angular_resolution;

    vec3 uvw = mbsdf_compute_uvw(theta_phi_in, theta_phi_out); // phi_delta, theta_out, theta_in
    uint idx_theta_in  = uint(uvw.z * float(res.x));
    uint idx_theta_out = uint(uvw.y * float(res.x));
    uint idx_phi       = uint(uvw.x * float(res.y));
    idx_theta_in  = min(idx_theta_in,  res.x - 1u);
    idx_theta_out = min(idx_theta_out, res.x - 1u);
    idx_phi       = min(idx_phi,       res.y - 1u);

    uint cdf_theta_base = idx_theta_out * res.x;
    float prob_theta = uMbsdfSampleData[nonuniformEXT(slot)].data[cdf_theta_base + idx_theta_in];
    if (idx_theta_in > 0u)
        prob_theta -= uMbsdfSampleData[nonuniformEXT(slot)].data[cdf_theta_base + idx_theta_in - 1u];

    uint cdf_phi_base = (res.x * res.x) +
                       (idx_theta_out * res.x + idx_theta_in) * res.y;
    float prob_phi = uMbsdfSampleData[nonuniformEXT(slot)].data[cdf_phi_base + idx_phi];
    if (idx_phi > 0u)
        prob_phi -= uMbsdfSampleData[nonuniformEXT(slot)].data[cdf_phi_base + idx_phi - 1u];

    vec2 inv_res = pd.inv_angular_resolution;
    float s_theta = 0.5 * MDL_PI * inv_res.x;
    float s_phi   = MDL_PI      * inv_res.y;

    float cos_theta_0 = cos(float(idx_theta_in)      * s_theta);
    float cos_theta_1 = cos(float(idx_theta_in + 1u) * s_theta);

    return prob_theta * prob_phi * 0.5 / (s_phi * (cos_theta_0 - cos_theta_1));
#else
    return 0.0;
#endif
}

#if MDL_NUM_MBSDFS > 0
// Helper for df_bsdf_measurement_albedos(): fills the per-direction and the global max
// albedo for a single part. Mirrors df_bsdf_measurement_albedo() in texture_support_cuda.h.
void mbsdf_albedo_for_part(int slot, vec2 theta_phi, out float albedo_dir, out float albedo_max)
{
    albedo_dir = 0.0;
    albedo_max = 0.0;

    MbsdfPartData pd = uMbsdfPartData[slot];
    if (pd.has_data == 0u)
        return;

    uvec2 res = pd.angular_resolution;
    if (res.x < 1u)
        return;

    uint idx_theta = uint(theta_phi.x * (2.0 * MDL_ONE_OVER_PI) * float(res.x));
    idx_theta = min(idx_theta, res.x - 1u);
    albedo_dir = uMbsdfAlbedoData[nonuniformEXT(slot)].data[idx_theta];
    albedo_max = pd.max_albedo;
}
#endif

vec4 df_bsdf_measurement_albedos(int bm_idx, vec2 theta_phi)
{
#if MDL_NUM_MBSDFS > 0
    if (bm_idx <= 0 || (bm_idx - 1) >= MDL_NUM_MBSDFS)
        return vec4(0.0);

    vec4 result = vec4(0.0);
    mbsdf_albedo_for_part(mbsdf_part_slot(bm_idx, 0), theta_phi, result.x, result.y);
    mbsdf_albedo_for_part(mbsdf_part_slot(bm_idx, 1), theta_phi, result.z, result.w);
    return result;
#else
    return vec4(0.0);
#endif
}


// ------------------------------------------------------------------------------------------------
// Light Profiles function implementations
// ------------------------------------------------------------------------------------------------
//
// Each light profile binds:
//   * one metadata entry in uLightprofileData[lp_idx - 1]
//   * one 2D R32F eval texture in uLightprofileEvalData[lp_idx - 1]
//   * one CDF SSBO in uLightprofileSampleData[lp_idx - 1]
// Slot 0 is the reserved "invalid" light profile.

uint lightprofile_sample_cdf(int slot, uint base_offset, uint cdf_size, float xi)
{
    uint li = 0u;
    uint ri = cdf_size - 1u;
    uint m = (li + ri) / 2u;
    while (ri > li)
    {
        if (xi < uLightprofileSampleData[nonuniformEXT(slot)].data[base_offset + m])
            ri = m;
        else
            li = m + 1u;
        m = (li + ri) / 2u;
    }
    return m;
}

bool df_light_profile_isvalid(int lp_idx)
{
    // assuming that there is no indexing out of bounds of the lightprofile arrays
    return lp_idx != 0; // 0 is the invalid light profile
}

float df_light_profile_power(int lp_idx)
{
    if (lp_idx == 0) return 0.0; // invalid light profile

    return uLightprofileData[lp_idx - 1].total_power;
}

float df_light_profile_maximum(int lp_idx)
{
    if (lp_idx == 0) return 0.0; // invalid light profile

    return uLightprofileData[lp_idx - 1].candela_multiplier;
}

float df_light_profile_evaluate(int lp_idx, vec2 theta_phi)
{
    if (lp_idx == 0) return 0.0; // invalid light profile

    int slot = lp_idx - 1;
    LightprofileData lp = uLightprofileData[slot];

    // map theta to 0..1 range
    float u = (theta_phi.x - lp.theta_phi_start.x) *
        lp.theta_phi_inv_delta.x * lp.inv_angular_resolution.x;

    // converting input phi from -pi..pi to 0..2pi
    float phi = (theta_phi.y > 0.0) ? theta_phi.y : (2.0 * MDL_PI + theta_phi.y);

    // floor wraps phi range into 0..2pi
    phi = phi - lp.theta_phi_start.y -
        floor((phi - lp.theta_phi_start.y) * (0.5 * MDL_ONE_OVER_PI)) * (2.0 * MDL_PI);

    // (phi < 0.0) is no problem, this is handled by the (black) border
    // since it implies lp.theta_phi_start.y > 0 (and we really have "no data" below that)
    float v = phi * lp.theta_phi_inv_delta.y * lp.inv_angular_resolution.y;

    // half pixel offset for linear filtering
    u += 0.5 * lp.inv_angular_resolution.x;
    v += 0.5 * lp.inv_angular_resolution.y;

    // wrap_mode: border black would be an alternative (but it produces artifacts at low res)
    if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) return 0.0;

    return texture(uLightprofileEvalData[nonuniformEXT(slot)], vec2(u, v)).x * lp.candela_multiplier;
}

vec3 df_light_profile_sample(int lp_idx, vec3 xi)
{
    // negative theta means no emission
    vec3 result = vec3(-1.0, -1.0, 0.0);
    if (lp_idx == 0) return result; // invalid light profile

    int slot = lp_idx - 1;
    LightprofileData lp = uLightprofileData[slot];
    uvec2 res = lp.angular_resolution;
    if (res.x <= 2u || res.y <= 2u)
        return result; // invalid resolution

    // sample theta_out
    float xi0 = xi.x;
    uint idx_theta = lightprofile_sample_cdf(slot, 0u, res.x - 1u, xi0);

    float prob_theta = uLightprofileSampleData[nonuniformEXT(slot)].data[idx_theta];
    if (idx_theta > 0u)
    {
        float tmp = uLightprofileSampleData[nonuniformEXT(slot)].data[idx_theta - 1u];
        prob_theta -= tmp;
        xi0 -= tmp;
    }
    xi0 /= prob_theta; // rescale for re-usage

    // sample phi_out
    float xi1 = xi.y;
    uint phi_data_offset = (res.x - 1u) + (idx_theta * (res.y - 1u));
    uint idx_phi = lightprofile_sample_cdf(slot, phi_data_offset, res.y - 1u, xi1);

    float prob_phi = uLightprofileSampleData[nonuniformEXT(slot)].data[phi_data_offset + idx_phi];
    if (idx_phi > 0u)
    {
        float tmp = uLightprofileSampleData[nonuniformEXT(slot)].data[phi_data_offset + idx_phi - 1u];
        prob_phi -= tmp;
        xi1 -= tmp;
    }
    xi1 /= prob_phi; // rescale for re-usage

    // sample uniformly within the patch (grid cell)
    vec2 start = lp.theta_phi_start;
    vec2 delta = lp.theta_phi_delta;

    float cos_theta_0 = cos(start.x + float(idx_theta) * delta.x);
    float cos_theta_1 = cos(start.x + float(idx_theta + 1u) * delta.x);

    // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
    float cos_theta = cos_theta_0 + xi1 * (cos_theta_1 - cos_theta_0);
    result.x = acos(cos_theta);
    result.y = start.y + (float(idx_phi) + xi0) * delta.y;

    // align phi
    if (result.y > 2.0 * MDL_PI) result.y -= 2.0 * MDL_PI;              // wrap
    if (result.y > 1.0 * MDL_PI) result.y = -2.0 * MDL_PI + result.y;  // to [-pi, pi]

    result.z = prob_theta * prob_phi / (delta.y * (cos_theta_0 - cos_theta_1));
    return result;
}

float df_light_profile_pdf(int lp_idx, vec2 theta_phi)
{
    if (lp_idx == 0) return 0.0; // invalid light profile

    int slot = lp_idx - 1;
    LightprofileData lp = uLightprofileData[slot];
    uvec2 res = lp.angular_resolution;

    // map theta to 0..1 range
    float theta = theta_phi.x - lp.theta_phi_start.x;
    int idx_theta = int(theta * lp.theta_phi_inv_delta.x);

    // converting input phi from -pi..pi to 0..2pi
    float phi = (theta_phi.y > 0.0) ? theta_phi.y : (2.0 * MDL_PI + theta_phi.y);

    // floor wraps phi range into 0..2pi
    phi = phi - lp.theta_phi_start.y -
        floor((phi - lp.theta_phi_start.y) * (0.5 * MDL_ONE_OVER_PI)) * (2.0 * MDL_PI);

    int idx_phi = int(phi * lp.theta_phi_inv_delta.y);

    if (idx_theta < 0 || idx_theta > int(res.x) - 2 || idx_phi < 0 || idx_phi > int(res.y) - 2)
        return 0.0;

    float prob_theta = uLightprofileSampleData[nonuniformEXT(slot)].data[idx_theta];
    if (idx_theta > 0)
    {
        float tmp = uLightprofileSampleData[nonuniformEXT(slot)].data[idx_theta - 1];
        prob_theta -= tmp;
    }

    uint phi_data_offset = (res.x - 1u) + (uint(idx_theta) * (res.y - 1u));
    float prob_phi = uLightprofileSampleData[nonuniformEXT(slot)].data[phi_data_offset + uint(idx_phi)];
    if (idx_phi > 0)
    {
        float tmp = uLightprofileSampleData[nonuniformEXT(slot)].data[phi_data_offset + uint(idx_phi) - 1u];
        prob_phi -= tmp;
    }

    vec2 start = lp.theta_phi_start;
    vec2 delta = lp.theta_phi_delta;

    float cos_theta_0 = cos(start.x + float(idx_theta) * delta.x);
    float cos_theta_1 = cos(start.x + float(idx_theta + 1) * delta.x);

    return prob_theta * prob_phi / (delta.y * (cos_theta_0 - cos_theta_1));
}


// ------------------------------------------------------------------------------------------------
// Scene Data API function implementations (not supported by this example)
// ------------------------------------------------------------------------------------------------

bool scene_data_isvalid(State_core state, int scene_data_id)
{
    return false;
}

vec4 scene_data_lookup_float4(State_core state, int scene_data_id, vec4 default_value, bool uniform_lookup)
{
    return default_value;
}

vec3 scene_data_lookup_float3(State_core state, int scene_data_id, vec3 default_value, bool uniform_lookup)
{
    return default_value;
}

vec3 scene_data_lookup_color(State_core state, int scene_data_id, vec3 default_value, bool uniform_lookup)
{
    return default_value;
}

vec2 scene_data_lookup_float2(State_core state, int scene_data_id, vec2 default_value, bool uniform_lookup)
{
    return default_value;
}

float scene_data_lookup_float(State_core state, int scene_data_id, float default_value, bool uniform_lookup)
{
    return default_value;
}

ivec4 scene_data_lookup_int4(State_core state, int scene_data_id, ivec4 default_value, bool uniform_lookup)
{
    return default_value;
}

ivec3 scene_data_lookup_int3(State_core state, int scene_data_id, ivec3 default_value, bool uniform_lookup)
{
    return default_value;
}

ivec2 scene_data_lookup_int2(State_core state, int scene_data_id, ivec2 default_value, bool uniform_lookup)
{
    return default_value;
}

int scene_data_lookup_int(State_core state, int scene_data_id, int default_value, bool uniform_lookup)
{
    return default_value;
}

mat4 scene_data_lookup_float4x4(State_core state, int scene_data_id, mat4 default_value, bool uniform_lookup)
{
    return default_value;
}


#ifdef ENABLE_DERIVATIVES
// Scene data is unavailable, so preserve the default's value and derivatives.
Derived_float scene_data_lookup_deriv_float(
    State_core state, int scene_data_id, Derived_float default_value, bool uniform_lookup)
{
    return default_value;
}

Derived_float2 scene_data_lookup_deriv_float2(
    State_core state, int scene_data_id, Derived_float2 default_value, bool uniform_lookup)
{
    return default_value;
}

Derived_float3 scene_data_lookup_deriv_float3(
    State_core state, int scene_data_id, Derived_float3 default_value, bool uniform_lookup)
{
    return default_value;
}

Derived_float4 scene_data_lookup_deriv_float4(
    State_core state, int scene_data_id, Derived_float4 default_value, bool uniform_lookup)
{
    return default_value;
}

Derived_float3 scene_data_lookup_deriv_color(
    State_core state, int scene_data_id, Derived_float3 default_value, bool uniform_lookup)
{
    return default_value;
}
#endif

// ------------------------------------------------------------------------------------------------
// Spectral rendering runtime functions
// Called by MDL-generated GLSL code when libbsdf_enable_spectral is active.
// ------------------------------------------------------------------------------------------------

#ifdef MDL_SPECTRAL_RENDERING

// D65 standard illuminant spectral power distribution, 360-830 nm in 5 nm steps (95 entries).
// Scaled so that the luminance integral (Y channel) equals 1.
const float s_cie_d65[95] = float[](
    6.462114e-06, 6.839740e-06, 7.217367e-06, 7.070938e-06,
    6.924510e-06, 7.248223e-06, 7.571951e-06, 9.519149e-06,
    1.146636e-05, 1.207124e-05, 1.267613e-05, 1.281093e-05,
    1.294573e-05, 1.247813e-05, 1.201053e-05, 1.327021e-05,
    1.452989e-05, 1.537108e-05, 1.621241e-05, 1.626811e-05,
    1.632381e-05, 1.611929e-05, 1.591492e-05, 1.598850e-05,
    1.606207e-05, 1.556936e-05, 1.507664e-05, 1.511419e-05,
    1.515188e-05, 1.504436e-05, 1.493684e-05, 1.472817e-05,
    1.451950e-05, 1.472027e-05, 1.492118e-05, 1.469367e-05,
    1.446616e-05, 1.444122e-05, 1.441642e-05, 1.413611e-05,
    1.385581e-05, 1.360185e-05, 1.334788e-05, 1.331004e-05,
    1.327220e-05, 1.278016e-05, 1.228811e-05, 1.237960e-05,
    1.247109e-05, 1.244288e-05, 1.241468e-05, 1.228302e-05,
    1.215136e-05, 1.184583e-05, 1.154031e-05, 1.156876e-05,
    1.159720e-05, 1.134278e-05, 1.108836e-05, 1.110137e-05,
    1.111438e-05, 1.125732e-05, 1.140026e-05, 1.112358e-05,
    1.084691e-05, 1.025367e-05, 9.660451e-06, 9.791236e-06,
    9.922021e-06, 1.011183e-05, 1.030166e-05, 9.418694e-06,
    8.535733e-06, 9.109474e-06, 9.683216e-06, 1.004356e-05,
    1.040391e-05, 9.607591e-06, 8.811283e-06, 7.621443e-06,
    6.431617e-06, 7.844023e-06, 9.256429e-06, 9.019315e-06,
    8.782200e-06, 8.846020e-06, 8.909840e-06, 8.573684e-06,
    8.237542e-06, 7.718434e-06, 7.199340e-06, 7.579100e-06,
    7.958860e-06, 8.157816e-06, 8.356785e-06
);

float lookup_d65(float lambda)
{
    float f = (lambda - 360.0) / (830.0 - 360.0);
    if (f < 0.0 || f > 1.0)
        return 0.0;
    f *= float(95 - 1);
    int b0 = min(int(f), 95 - 1);
    int b1 = (b0 < (95 - 1)) ? (b0 + 1) : b0;
    float w1 = f - float(b0);
    // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
    return s_cie_d65[b0] + w1 * (s_cie_d65[b1] - s_cie_d65[b0]);
}

// RGB-to-spectral conversion.
// Uses Jendersie - "Fast Spectral Upsampling of Volume Attenuation Coefficients".
Spectral_sample rgb_to_spectral(vec3 rgb, Spectral_sample lambdas, bool is_emission)
{
    Spectral_sample s;
    for (int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
    {
        float lambda = lambdas.values[i];
        s.values[i] = (lambda < 485.0) ? rgb.b : ((lambda < 595.9) ? rgb.g : rgb.r);

        // for emission, apply spectral illuminant
        if (is_emission)
            s.values[i] *= lookup_d65(lambda);
    }
    return s;
}

// Piecewise-linear IOR spectrum: point samples at 435 nm (blue), 546 nm (green), 700 nm (red).
Spectral_sample mdl_rgb_to_spectral_ior(inout State_core state, vec3 rgb)
{
    Spectral_sample s;
    for (int i = 0; i < MDL_DF_SPECTRAL_SAMPLES; ++i)
    {
        float lambda = state.spectral_wavelengths.values[i];
        // lerp(a, b, t) = a + t * (b - a), more stable than a * (1 - t) + b * t
        if (lambda > 546.0) {
            float t = min((lambda - 546.0) * (1.0 / (700.0 - 546.0)), 1.0);
            s.values[i] = rgb.g + t * (rgb.r - rgb.g);
        } else {
            float t = max((lambda - 435.0) * (1.0 / (546.0 - 435.0)), 0.0);
            s.values[i] = rgb.b + t * (rgb.g - rgb.b);
        }
    }
    return s;
}

// RGB-to-spectral conversion for reflectance.
Spectral_sample mdl_rgb_to_spectral_reflectance(inout State_core state, vec3 rgb)
{
    return rgb_to_spectral(rgb, state.spectral_wavelengths, false);
}

// RGB-to-spectral conversion weighted by the D65 illuminant (for emission/luminance).
Spectral_sample mdl_rgb_to_spectral_luminance(inout State_core state, vec3 rgb)
{
    return rgb_to_spectral(rgb, state.spectral_wavelengths, true);
}

// Volume attenuation coefficients use the same reflectance mapping as non-emission.
Spectral_sample mdl_rgb_to_spectral_volume_coefficient(inout State_core state, vec3 rgb)
{
    return mdl_rgb_to_spectral_reflectance(state, rgb);
}

// Return the active wavelengths stored in the shading state.
Spectral_sample mdl_get_wavelengths(inout State_core state)
{
    return state.spectral_wavelengths;
}

#endif // MDL_SPECTRAL_RENDERING

#endif // MDL_RUNTIME_GLSL
