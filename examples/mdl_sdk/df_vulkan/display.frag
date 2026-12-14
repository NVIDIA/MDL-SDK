/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// examples/mdl_sdk/df_vulkan/display.frag

#version 450

layout(location = 0) out vec4 FragColor;

layout(rgba32f, set = 0, binding = 0) uniform readonly restrict image2D uBeautyBuffer;
#ifdef ENABLE_AUXILIARY
layout(rgba32f, set = 0, binding = 1) uniform readonly restrict image2D uAuxAlbedoDiffuseBuffer;
layout(rgba32f, set = 0, binding = 2) uniform readonly restrict image2D uAuxAlbedoGlossyBuffer;
layout(rgba32f, set = 0, binding = 3) uniform readonly restrict image2D uAuxNormalBuffer;
layout(rgba32f, set = 0, binding = 4) uniform readonly restrict image2D uAuxRoughnessBuffer;
#endif

layout(push_constant) uniform UserData
{
    uint uBufferIndex;
};

void main()
{
    ivec2 uv = ivec2(gl_FragCoord.xy);

    // Flip image because Vulkan uses the bottom-left corner as the origin,
    // but the rendering code assumed the origin to be the top-left corner.
    uv.y = imageSize(uBeautyBuffer).y - uv.y - 1;

    vec3 color;
    switch (uBufferIndex)
    {
#ifdef ENABLE_AUXILIARY
    case 1:
        color = imageLoad(uAuxAlbedoDiffuseBuffer, uv).xyz + imageLoad(uAuxAlbedoGlossyBuffer, uv).xyz;
        break;

    case 2:
        color = imageLoad(uAuxAlbedoDiffuseBuffer, uv).xyz;
        break;

    case 3:
        color = imageLoad(uAuxAlbedoGlossyBuffer, uv).xyz;
        break;

    case 4:
        color = imageLoad(uAuxNormalBuffer, uv).xyz;
        if (dot(color, color) > 0.01)
            color = normalize(color) * 0.5 + 0.5;
        break;

    case 5:
        color = imageLoad(uAuxRoughnessBuffer, uv).xyz;
        break;
#endif

    default:
        color = imageLoad(uBeautyBuffer, uv).xyz;
        break;
    }

    // Apply reinhard tone mapping
    const float burn_out = 0.1;
    color *= (vec3(1.0) + color * burn_out) / (vec3(1.0) + color);

    // Apply gamma correction
    color = pow(clamp(color, 0.0, 1.0), vec3(1.0 / 2.2));

    FragColor = vec4(color, 1.0);
}
