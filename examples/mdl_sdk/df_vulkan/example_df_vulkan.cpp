/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// examples/mdl_sdk/df_vulkan/example_df_vulkan.cpp
//
// Simple Vulkan renderer using compiled BSDFs with a material parameter editor GUI.

#include "example_shared.h"
#include "example_color_space_shared.h"
#include "example_materialx_shared.h"
#include "example_vulkan_shared.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_vulkan.h>

#include <numeric>
#define _USE_MATH_DEFINES
#include <math.h>

#ifdef MDL_ENABLE_MATERIALX
#include <MaterialXGenMdl/MdlShaderGenerator.h>
#endif // MDL_ENABLE_MATERIALX

using mi::examples::io::parse_number;

static const VkFormat g_accumulation_texture_format = VK_FORMAT_R32G32B32A32_SFLOAT;

// Local group size for the path tracing compute shader
static const uint32_t g_local_size_x = 16;
static const uint32_t g_local_size_y = 8;

// Descriptor set bindings. Used as a define in the shaders.
static const uint32_t g_binding_beauty_buffer = 0;
static const uint32_t g_binding_aux_albedo_diffuse_buffer = 1;
static const uint32_t g_binding_aux_albedo_glossy_buffer = 2;
static const uint32_t g_binding_aux_normal_buffer = 3;
static const uint32_t g_binding_aux_roughness_buffer = 4;
static const uint32_t g_binding_render_params = 5;
static const uint32_t g_binding_environment_map = 6;
static const uint32_t g_binding_environment_sampling_data = 7;
static const uint32_t g_binding_material_textures_2d = 8;
static const uint32_t g_binding_material_textures_3d = 9;
static const uint32_t g_binding_ro_data_buffer = 10;
static const uint32_t g_binding_argument_block_buffer = 11;
static const uint32_t g_binding_mbsdf_part_data = 12;
static const uint32_t g_binding_mbsdf_eval_data = 13;
static const uint32_t g_binding_mbsdf_sample_data = 14;
static const uint32_t g_binding_mbsdf_albedo_data = 15;
static const uint32_t g_binding_lightprofile_data = 16;
static const uint32_t g_binding_lightprofile_eval_data = 17;
static const uint32_t g_binding_lightprofile_sample_data = 18;

static const uint32_t g_set_ro_data_buffer = 0;
static const uint32_t g_set_argument_block_buffer = 0;
static const uint32_t g_set_material_textures = 0;
static const uint32_t g_set_mbsdf_data = 0;
static const uint32_t g_set_lightprofile_data = 0;

// Maximum descriptor-array sizes used by the path-tracing descriptor layout.
static const uint32_t g_max_num_textures = 100;
static const uint32_t g_max_num_mbsdf_parts = 100;
static const uint32_t g_max_num_lightprofiles = 100;

// Command line options structure.
struct Options
{
    bool no_window = false;
    std::string output_file = "output.exr";
    uint32_t res_x = 1024;
    uint32_t res_y = 768;
    uint32_t num_images = 3;
    int32_t device_index = -1;
    uint32_t samples_per_pixel = 4096;
    uint32_t samples_per_iteration = 8;
    uint32_t max_path_length = 4;
    uint32_t max_sss_steps = 256;
    float cam_fov = 96.0f;
    mi::Float32_3 cam_pos = { 0.0f, 0.0f, 3.0f };
    mi::Float32_3 cam_lookat = { 0.0f, 0.0f, 0.0f };
    mi::Float32_3 light_pos = { 10.0f, 0.0f, 5.0f };
    mi::Float32_3 light_intensity = { 1.0f, 0.95f, 0.9f };
    bool light_enabled = false;
    std::string hdr_file = "nvidia/sdk_examples/resources/environment.hdr";
    float hdr_intensity = 1.0f;
    float hdr_rotate = 0.0f;
    bool background_color_enabled = false;
    mi::Float32_3 background_color = { 0.0f, 0.0f, 0.0f };
    bool uv_flip = false;
    mi::Float32_2 uv_scale = { 1.0f, 1.0f };
    mi::Float32_2 uv_offset = { 0.0f, 0.0f };
    bool uv_repeat = false;
    bool uv_clamp = false;
    bool materialxtest_mode = false;
    bool use_class_compilation = true;
    bool enable_auxiliary_output = true;
    bool enable_derivatives = false;
    uint32_t tex_results_cache_size = 16;
    bool enable_ro_segment = false;
    // Max size of constants baked into generated GLSL. Larger constants go into the
    // SSBO (default) or the read-only data segment. Vulkan always uses an SSBO for
    // oversized constants; capping this keeps shaders from embedding huge tables.
    static constexpr uint32_t MAX_CONST_DATA_LIMIT = 32768;
    uint32_t max_const_data = 1024;
    std::string material_name = "::nvidia::sdk_examples::tutorials::example_df";
    bool enable_validation_layers = false;
    bool enable_shader_optimization = true;
#ifdef MDL_ENABLE_MATERIALX
    std::vector<std::string> mtlx_paths;
    std::vector<std::string> mtlx_libraries;
    mi::neuraylib::Mdl_version mtlx_to_mdl_target_version = mi::neuraylib::MDL_VERSION_LATEST;
    std::string dump_mdl;
#endif
    bool dump_glsl = false;
    bool hide_gui = false;
    bool enable_bsdf_flags = false;
    bool enable_spectral = false;
    float spectral_min_wavelength = 400.0f;
    float spectral_max_wavelength = 700.0f;
    mi::neuraylib::Df_flags allowed_scatter_mode =
        mi::neuraylib::DF_FLAGS_ALLOW_REFLECT_AND_TRANSMIT;
    bool nostdpath = false;
};

using Vulkan_texture = mi::examples::vk::Vulkan_texture;
using Vulkan_buffer = mi::examples::vk::Vulkan_buffer;

Vulkan_buffer create_storage_buffer(
    VkDevice device,
    VkPhysicalDevice physical_device,
    VkQueue queue,
    VkCommandPool command_pool,
    const void* buffer_data,
    mi::Size buffer_size)
{
    Vulkan_buffer storage_buffer;

    { // Create the storage buffer in device local memory (VRAM)
        VkBufferCreateInfo buffer_create_info = {};
        buffer_create_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buffer_create_info.size = buffer_size;
        buffer_create_info.usage
            = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;

        VK_CHECK(vkCreateBuffer(
            device, &buffer_create_info, nullptr, &storage_buffer.buffer));

        // Allocate device memory for the buffer.
        storage_buffer.device_memory = mi::examples::vk::allocate_and_bind_buffer_memory(
            device, physical_device, storage_buffer.buffer,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    {
        mi::examples::vk::Staging_buffer staging_buffer(
            device, physical_device, buffer_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);

        // Memcpy the data into the staging buffer
        void* mapped_data = staging_buffer.map_memory();
        std::memcpy(mapped_data, buffer_data, buffer_size);
        staging_buffer.unmap_memory();

        // Upload the data from the staging buffer into the storage buffer
        mi::examples::vk::Temporary_command_buffer command_buffer(device, command_pool);
        command_buffer.begin();

        VkBufferCopy copy_region = {};
        copy_region.size = buffer_size;

        vkCmdCopyBuffer(command_buffer.get(),
            staging_buffer.get(), storage_buffer.buffer, 1, &copy_region);

        command_buffer.end_and_submit(queue);
    }

    return storage_buffer;
}


//------------------------------------------------------------------------------
// MDL-Vulkan resource interop
//------------------------------------------------------------------------------

// Host-side mirror of the GLSL MbsdfPartData struct from mdl_runtime.glsl. Layout matches
// std430: 32 bytes per entry, alignment 8 (driven by the uvec2 / vec2 members). Keep this in
// sync with the GLSL definition.
struct Mbsdf_part_data
{
    uint32_t angular_resolution_theta;
    uint32_t angular_resolution_phi;
    float    inv_angular_resolution_theta;
    float    inv_angular_resolution_phi;
    uint32_t num_channels;
    uint32_t has_data;
    float    max_albedo;
    float    _pad;
};
static_assert(sizeof(Mbsdf_part_data) == 32,
    "Mbsdf_part_data must match the std430 layout in mdl_runtime.glsl");

// All Vulkan resources backing one MDL bsdf_measurement. Each measurement has two parts
// (reflection, transmission); a part with no data leaves its slots empty (no Vulkan resources
// allocated) -- the per-part metadata SSBO carries the has_data flag that the runtime checks.
struct Mbsdf
{
    Vulkan_texture eval_data[2] = {};          // 3D RGBA32F sampled image per part
    Vulkan_buffer  sample_data_buffer[2] = {}; // SSBO holding the CDFs
    Vulkan_buffer  albedo_data_buffer[2] = {}; // SSBO holding the per-theta_in albedo
    Mbsdf_part_data part_data[2] = {};

    void destroy(VkDevice device)
    {
        for (int p = 0; p < 2; ++p)
        {
            eval_data[p].destroy(device);
            sample_data_buffer[p].destroy(device);
            albedo_data_buffer[p].destroy(device);
        }
    }
};

// Builds the CDFs / albedo / 3D eval volume for one part (reflection or transmission) of an
// MDL bsdf_measurement and creates the Vulkan resources. Returns false if the upload failed; a part
// without source data is reported as success with has_data = 0 (and no Vulkan resources).
bool prepare_mbsdf_part(
    VkDevice device,
    VkPhysicalDevice physical_device,
    VkQueue queue,
    VkCommandPool command_pool,
    mi::neuraylib::Mbsdf_part part,
    const mi::neuraylib::IBsdf_measurement* bsdf_measurement,
    Mbsdf& mbsdf_out)
{
    const uint32_t part_idx = static_cast<uint32_t>(part);

    mi::base::Handle<const mi::neuraylib::Bsdf_isotropic_data> dataset;
    switch (part)
    {
    case mi::neuraylib::MBSDF_DATA_REFLECTION:
        dataset = bsdf_measurement->get_reflection<mi::neuraylib::Bsdf_isotropic_data>();
        break;
    case mi::neuraylib::MBSDF_DATA_TRANSMISSION:
        dataset = bsdf_measurement->get_transmission<mi::neuraylib::Bsdf_isotropic_data>();
        break;
    }

    // no data for this part: leave has_data = 0 (default) and skip resource creation
    if (!dataset)
        return true;

    const uint32_t res_x = dataset->get_resolution_theta();
    const uint32_t res_y = dataset->get_resolution_phi();
    const uint32_t num_channels =
        dataset->get_type() == mi::neuraylib::BSDF_SCALAR ? 1u : 3u;

    Mbsdf_part_data& pd = mbsdf_out.part_data[part_idx];
    pd.angular_resolution_theta = res_x;
    pd.angular_resolution_phi = res_y;
    pd.inv_angular_resolution_theta = 1.0f / float(res_x);
    pd.inv_angular_resolution_phi = 1.0f / float(res_y);
    pd.num_channels = num_channels;

    mi::base::Handle<const mi::neuraylib::IBsdf_buffer> buffer(dataset->get_bsdf_buffer());
    const mi::Float32* src_data = buffer->get_data();

    // ------------------------------------------------------------------------------------
    // Build the two-stage CDF used for importance sampling: first theta_out given theta_in,
    // then phi_delta given (theta_in, theta_out). The maximum color channel is used as the
    // "probability" for color-valued measurements.
    const uint32_t cdf_theta_size = res_x * res_x;
    const size_t sample_data_size = size_t(cdf_theta_size) + size_t(cdf_theta_size) * res_y;

    std::vector<float> sample_data(sample_data_size);
    std::vector<float> albedo_data(res_x);

    float* sample_data_theta = sample_data.data();
    float* sample_data_phi = sample_data.data() + cdf_theta_size;

    const float step_theta = static_cast<float>(M_PI * 0.5) / float(res_x);
    const float step_phi = static_cast<float>(M_PI) / float(res_y);
    const float sin_step_theta = std::sin(step_theta);

    float max_albedo = 0.0f;
    for (uint32_t t_in = 0; t_in < res_x; ++t_in)
    {
        /*
        The projected area of a sphere patch (in lat-long parameterization):
            int_phi0^phi1 int_theta0^theta1 sin(theta) cos(theta) dtheta dphi
                = 1/2 (phi1 - phi0) (sin^2(theta1) - sin^2(theta0))

        Using the product identity
            sin^2(a) - sin^2(b) = sin(a + b) sin(a - b)

        and the uniform theta step
            theta0 = t_out * step_theta, theta1 = (t_out + 1) * step_theta

        gives:
            1/2 * step_phi * sin((2 * t_out + 1) * step_theta) * sin(step_theta)
        */
        float sum_theta = 0.0f;
        for (uint32_t t_out = 0; t_out < res_x; ++t_out)
        {
            // BSDFs are symmetric: f(w_in, w_out) = f(w_out, w_in); average both samples.
            const float proj_area = std::sin(float(2 * t_out + 1) * step_theta)
                                  * sin_step_theta * step_phi * 0.5f;

            const uint32_t offset_phi  = (t_in * res_x + t_out) * res_y;
            const uint32_t offset_phi2 = (t_out * res_x + t_in) * res_y;

            float sum_phi = 0.0f;
            for (uint32_t p_out = 0; p_out < res_y; ++p_out)
            {
                const uint32_t idx  = offset_phi  + p_out;
                const uint32_t idx2 = offset_phi2 + p_out;

                float value = 0.0f;
                if (num_channels == 3)
                {
                    value = std::max(std::max(src_data[3 * idx + 0], src_data[3 * idx + 1]),
                                     std::max(src_data[3 * idx + 2], 0.0f))
                          + std::max(std::max(src_data[3 * idx2 + 0], src_data[3 * idx2 + 1]),
                                     std::max(src_data[3 * idx2 + 2], 0.0f));
                }
                else
                {
                    value = std::max(src_data[idx], 0.0f) + std::max(src_data[idx2], 0.0f);
                }

                sum_phi += value * proj_area;
                sample_data_phi[idx] = sum_phi;
            }

            // normalize phi CDF
            for (uint32_t p_out = 0; p_out < res_y; ++p_out)
            {
                const uint32_t idx = offset_phi + p_out;
                sample_data_phi[idx] = (sum_phi > 0.0f) ? (sample_data_phi[idx] / sum_phi) : 0.0f;
            }

            sum_theta += sum_phi;
            sample_data_theta[t_in * res_x + t_out] = sum_theta;
        }

        if (sum_theta > max_albedo)
            max_albedo = sum_theta;
        albedo_data[t_in] = sum_theta;

        // normalize theta CDF
        for (uint32_t t_out = 0; t_out < res_x; ++t_out)
        {
            const uint32_t idx = t_in * res_x + t_out;
            sample_data_theta[idx] = (sum_theta > 0.0f) ? (sample_data_theta[idx] / sum_theta) : 0.0f;
        }
    }
    pd.max_albedo = max_albedo;

    // Upload CDF and albedo to device-local SSBOs.
    mbsdf_out.sample_data_buffer[part_idx] = create_storage_buffer(
        device, physical_device, queue, command_pool,
        sample_data.data(), sample_data_size * sizeof(float));
    mbsdf_out.albedo_data_buffer[part_idx] = create_storage_buffer(
        device, physical_device, queue, command_pool,
        albedo_data.data(), albedo_data.size() * sizeof(float));

    // ------------------------------------------------------------------------------------
    // Build the eval volume (phi_delta x theta_out x theta_in). To keep a single sampler3D
    // array on the GLSL side we always upload as RGBA32F; for 1-channel data the scalar is
    // replicated into RGB so that the same `.rgb` lookup works for both 1- and 3-channel
    // measurements.
    std::vector<float> lookup_data(size_t(4) * res_y * res_x * res_x);
    for (uint32_t t_in = 0; t_in < res_x; ++t_in)
    {
        for (uint32_t t_out = 0; t_out < res_x; ++t_out)
        {
            const uint32_t offset_phi  = (t_in * res_x + t_out) * res_y;
            const uint32_t offset_phi2 = (t_out * res_x + t_in) * res_y;
            for (uint32_t p_out = 0; p_out < res_y; ++p_out)
            {
                const uint32_t idx  = offset_phi  + p_out;
                const uint32_t idx2 = offset_phi2 + p_out;
                if (num_channels == 3)
                {
                    lookup_data[4 * idx + 0] = (src_data[3 * idx + 0] + src_data[3 * idx2 + 0]) * 0.5f;
                    lookup_data[4 * idx + 1] = (src_data[3 * idx + 1] + src_data[3 * idx2 + 1]) * 0.5f;
                    lookup_data[4 * idx + 2] = (src_data[3 * idx + 2] + src_data[3 * idx2 + 2]) * 0.5f;
                    lookup_data[4 * idx + 3] = 1.0f;
                }
                else
                {
                    const float v = (src_data[idx] + src_data[idx2]) * 0.5f;
                    lookup_data[4 * idx + 0] = v;
                    lookup_data[4 * idx + 1] = v;
                    lookup_data[4 * idx + 2] = v;
                    lookup_data[4 * idx + 3] = 1.0f;
                }
            }
        }
    }

    // Create the 3D image.
    Vulkan_texture& eval_tex = mbsdf_out.eval_data[part_idx];
    {
        VkImageCreateInfo image_create_info = {};
        image_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        image_create_info.imageType = VK_IMAGE_TYPE_3D;
        image_create_info.format = VK_FORMAT_R32G32B32A32_SFLOAT;
        image_create_info.extent = { res_y, res_x, res_x };
        image_create_info.mipLevels = 1;
        image_create_info.arrayLayers = 1;
        image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
        image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        image_create_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        image_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        image_create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VK_CHECK(vkCreateImage(device, &image_create_info, nullptr, &eval_tex.image));

        eval_tex.device_memory = mi::examples::vk::allocate_and_bind_image_memory(
            device, physical_device, eval_tex.image, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    {
        const size_t staging_size = lookup_data.size() * sizeof(float);
        mi::examples::vk::Staging_buffer staging_buffer(
            device, physical_device, staging_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);

        void* mapped = staging_buffer.map_memory();
        std::memcpy(mapped, lookup_data.data(), staging_size);
        staging_buffer.unmap_memory();

        mi::examples::vk::Temporary_command_buffer command_buffer(device, command_pool);
        command_buffer.begin();

        mi::examples::vk::transitionImageLayout(command_buffer.get(),
            /*image=*/           eval_tex.image,
            /*src_access_mask=*/ 0,
            /*dst_access_mask=*/ VK_ACCESS_TRANSFER_WRITE_BIT,
            /*old_layout=*/      VK_IMAGE_LAYOUT_UNDEFINED,
            /*new_layout=*/      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            /*src_stage_mask=*/  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            /*dst_stage_mask=*/  VK_PIPELINE_STAGE_TRANSFER_BIT);

        VkBufferImageCopy copy_region = {};
        copy_region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy_region.imageSubresource.layerCount = 1;
        copy_region.imageExtent = { res_y, res_x, res_x };

        vkCmdCopyBufferToImage(command_buffer.get(), staging_buffer.get(),
            eval_tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

        mi::examples::vk::transitionImageLayout(command_buffer.get(),
            /*image=*/           eval_tex.image,
            /*src_access_mask=*/ VK_ACCESS_TRANSFER_WRITE_BIT,
            /*dst_access_mask=*/ VK_ACCESS_SHADER_READ_BIT,
            /*old_layout=*/      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            /*new_layout=*/      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            /*src_stage_mask=*/  VK_PIPELINE_STAGE_TRANSFER_BIT,
            /*dst_stage_mask=*/  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        command_buffer.end_and_submit(queue);
    }

    VkImageViewCreateInfo image_view_create_info = {};
    image_view_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    image_view_create_info.image = eval_tex.image;
    image_view_create_info.viewType = VK_IMAGE_VIEW_TYPE_3D;
    image_view_create_info.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    image_view_create_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    image_view_create_info.subresourceRange.baseMipLevel = 0;
    image_view_create_info.subresourceRange.levelCount = 1;
    image_view_create_info.subresourceRange.baseArrayLayer = 0;
    image_view_create_info.subresourceRange.layerCount = 1;

    VK_CHECK(vkCreateImageView(
        device, &image_view_create_info, nullptr, &eval_tex.image_view));

    pd.has_data = 1;
    return true;
}

// Loads the bsdf_measurement identified by mbsdf_index from the target code, computes the CDFs
// and uploads everything (eval volume, CDF SSBO, albedo SSBO) to Vulkan. Both reflection and
// transmission parts are handled; a part that has no source data leaves has_data = 0 in its
// metadata entry and does not allocate any Vulkan resources for that part.
Mbsdf create_material_mbsdf(
    VkDevice device,
    VkPhysicalDevice physical_device,
    VkQueue queue,
    VkCommandPool command_pool,
    mi::neuraylib::ITransaction* transaction,
    const mi::neuraylib::ITarget_code* target_code,
    mi::Size mbsdf_index)
{
    Mbsdf mbsdf;

    mi::base::Handle<const mi::neuraylib::IBsdf_measurement> bsdf_measurement(
        transaction->access<mi::neuraylib::IBsdf_measurement>(
            target_code->get_bsdf_measurement(mbsdf_index)));
    if (!bsdf_measurement)
    {
        std::cerr << "Failed to access bsdf_measurement resource at index "
                  << mbsdf_index << "; rendering it as the invalid measurement.\n";
        return mbsdf;
    }

    if (!prepare_mbsdf_part(device, physical_device, queue, command_pool,
        mi::neuraylib::MBSDF_DATA_REFLECTION, bsdf_measurement.get(), mbsdf))
    {
        std::cerr << "Failed to upload reflection part of bsdf_measurement index "
                  << mbsdf_index << "\n";
    }
    if (!prepare_mbsdf_part(device, physical_device, queue, command_pool,
        mi::neuraylib::MBSDF_DATA_TRANSMISSION, bsdf_measurement.get(), mbsdf))
    {
        std::cerr << "Failed to upload transmission part of bsdf_measurement index "
                  << mbsdf_index << "\n";
    }

    return mbsdf;
}

// Host-side mirror of the GLSL LightprofileData struct from mdl_runtime.glsl. Layout matches
// std430: 48 bytes per entry, alignment 8 (driven by the uvec2 / vec2 members). Keep this in
// sync with the GLSL definition.
struct Lightprofile_data
{
    uint32_t angular_resolution_theta;
    uint32_t angular_resolution_phi;
    float    inv_angular_resolution_theta;
    float    inv_angular_resolution_phi;
    float    theta_phi_start_x;
    float    theta_phi_start_y;
    float    theta_phi_delta_x;
    float    theta_phi_delta_y;
    float    theta_phi_inv_delta_x;
    float    theta_phi_inv_delta_y;
    float    candela_multiplier;
    float    total_power;
};
static_assert(sizeof(Lightprofile_data) == 48,
    "Lightprofile_data must match the std430 layout in mdl_runtime.glsl");

// All Vulkan resources backing one MDL light_profile (IES).
struct Lightprofile
{
    Vulkan_texture eval_data = {};           // 2D R32F sampled image
    Vulkan_buffer  sample_data_buffer = {};  // SSBO holding the CDFs
    Lightprofile_data data = {};
    bool has_data = false;

    void destroy(VkDevice device)
    {
        eval_data.destroy(device);
        sample_data_buffer.destroy(device);
    }
};

// Loads the light_profile identified by lightprofile_index from the target code, computes the
// CDFs used for importance sampling, and uploads the eval texture plus CDF SSBO to Vulkan.
// Mirrors Material_gpu_context::prepare_lightprofile() / DXR Light_profile::create().
Lightprofile create_material_lightprofile(
    VkDevice device,
    VkPhysicalDevice physical_device,
    VkQueue queue,
    VkCommandPool command_pool,
    mi::neuraylib::ITransaction* transaction,
    const mi::neuraylib::ITarget_code* target_code,
    mi::Size lightprofile_index)
{
    Lightprofile lightprofile;

    mi::base::Handle<const mi::neuraylib::ILightprofile> lprof(
        transaction->access<mi::neuraylib::ILightprofile>(
            target_code->get_light_profile(lightprofile_index)));
    if (!lprof)
    {
        std::cerr << "Failed to access light_profile resource at index "
                  << lightprofile_index << "; rendering it as the invalid light profile.\n";
        return lightprofile;
    }

    const uint32_t res_x = lprof->get_resolution_theta();
    const uint32_t res_y = lprof->get_resolution_phi();
    if (res_x < 2 || res_y < 2)
    {
        std::cerr << "Invalid angular resolution for light_profile index "
                  << lightprofile_index << "\n";
        return lightprofile;
    }

    const float start_x = lprof->get_theta(0);
    const float start_y = lprof->get_phi(0);
    const float delta_x = lprof->get_theta(1) - start_x;
    const float delta_y = lprof->get_phi(1) - start_y;
    const float candela_multiplier = float(lprof->get_candela_multiplier());

    // phi-mayor: [res.x x res.y]
    const float* data = lprof->get_data();
    if (!data)
    {
        std::cerr << "Failed to read data for light_profile index "
                  << lightprofile_index << "\n";
        return lightprofile;
    }

    // --------------------------------------------------------------------------------------------
    // compute total power
    // compute inverse CDF data for sampling
    // sampling will work on cells rather than grid nodes (used for evaluation)

    // first (res.x-1) for the cdf for sampling theta
    // rest (rex.x-1) * (res.y-1) for the individual cdfs for sampling phi (after theta)
    const size_t cdf_data_size = size_t(res_x - 1) + size_t(res_x - 1) * size_t(res_y - 1);
    std::vector<float> cdf_data(cdf_data_size);

    float sum_theta = 0.0f;
    float cos_theta0 = std::cos(start_x);
    for (uint32_t t = 0; t < res_x - 1; ++t)
    {
        const float cos_theta1 = std::cos(start_x + float(t + 1) * delta_x);

        // area of the patch (grid cell)
        // \mu = int_{theta0}^{theta1} sin{theta} \delta theta
        const float mu = cos_theta0 - cos_theta1;
        cos_theta0 = cos_theta1;

        // build CDF for phi
        float* cdf_data_phi = cdf_data.data() + (res_x - 1) + t * (res_y - 1);
        float sum_phi = 0.0f;
        for (uint32_t p = 0; p < res_y - 1; ++p)
        {
            // the probability to select a patch corresponds to the value times area
            // the value of a cell is the average of the corners
            // omit the *1/4 as we normalize in the end
            const float value = data[p * res_x + t]
                              + data[p * res_x + t + 1]
                              + data[(p + 1) * res_x + t]
                              + data[(p + 1) * res_x + t + 1];

            sum_phi += value * mu;
            cdf_data_phi[p] = sum_phi;
        }

        // normalize CDF for phi
        for (uint32_t p = 0; p < res_y - 2; ++p)
            cdf_data_phi[p] = sum_phi ? (cdf_data_phi[p] / sum_phi) : 0.0f;

        cdf_data_phi[res_y - 2] = 1.0f;

        // build CDF for theta
        sum_theta += sum_phi;
        cdf_data[t] = sum_theta;
    }

    const float total_power = sum_theta * 0.25f * delta_y * candela_multiplier;

    // normalize CDF for theta
    for (uint32_t t = 0; t < res_x - 2; ++t)
        cdf_data[t] = sum_theta ? (cdf_data[t] / sum_theta) : cdf_data[t];

    cdf_data[res_x - 2] = 1.0f;

    lightprofile.sample_data_buffer = create_storage_buffer(
        device, physical_device, queue, command_pool,
        cdf_data.data(), cdf_data_size * sizeof(float));

    // --------------------------------------------------------------------------------------------
    // prepare evaluation data
    //  - use a 2d texture that allows bilinear interpolation
    {
        VkImageCreateInfo image_create_info = {};
        image_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        image_create_info.imageType = VK_IMAGE_TYPE_2D;
        image_create_info.format = VK_FORMAT_R32_SFLOAT;
        image_create_info.extent = { res_x, res_y, 1 };
        image_create_info.mipLevels = 1;
        image_create_info.arrayLayers = 1;
        image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
        image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
        image_create_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
        image_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        image_create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

        VK_CHECK(vkCreateImage(
            device, &image_create_info, nullptr, &lightprofile.eval_data.image));

        lightprofile.eval_data.device_memory = mi::examples::vk::allocate_and_bind_image_memory(
            device, physical_device, lightprofile.eval_data.image,
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    {
        const size_t staging_size = size_t(res_x) * size_t(res_y) * sizeof(float);
        mi::examples::vk::Staging_buffer staging_buffer(
            device, physical_device, staging_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);

        void* mapped = staging_buffer.map_memory();
        std::memcpy(mapped, data, staging_size);
        staging_buffer.unmap_memory();

        mi::examples::vk::Temporary_command_buffer command_buffer(device, command_pool);
        command_buffer.begin();

        mi::examples::vk::transitionImageLayout(command_buffer.get(),
            /*image=*/           lightprofile.eval_data.image,
            /*src_access_mask=*/ 0,
            /*dst_access_mask=*/ VK_ACCESS_TRANSFER_WRITE_BIT,
            /*old_layout=*/      VK_IMAGE_LAYOUT_UNDEFINED,
            /*new_layout=*/      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            /*src_stage_mask=*/  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            /*dst_stage_mask=*/  VK_PIPELINE_STAGE_TRANSFER_BIT);

        VkBufferImageCopy copy_region = {};
        copy_region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy_region.imageSubresource.layerCount = 1;
        copy_region.imageExtent = { res_x, res_y, 1 };

        vkCmdCopyBufferToImage(command_buffer.get(), staging_buffer.get(),
            lightprofile.eval_data.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

        mi::examples::vk::transitionImageLayout(command_buffer.get(),
            /*image=*/           lightprofile.eval_data.image,
            /*src_access_mask=*/ VK_ACCESS_TRANSFER_WRITE_BIT,
            /*dst_access_mask=*/ VK_ACCESS_SHADER_READ_BIT,
            /*old_layout=*/      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            /*new_layout=*/      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            /*src_stage_mask=*/  VK_PIPELINE_STAGE_TRANSFER_BIT,
            /*dst_stage_mask=*/  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

        command_buffer.end_and_submit(queue);
    }

    {
        VkImageViewCreateInfo image_view_create_info = {};
        image_view_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        image_view_create_info.image = lightprofile.eval_data.image;
        image_view_create_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
        image_view_create_info.format = VK_FORMAT_R32_SFLOAT;
        image_view_create_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        image_view_create_info.subresourceRange.baseMipLevel = 0;
        image_view_create_info.subresourceRange.levelCount = 1;
        image_view_create_info.subresourceRange.baseArrayLayer = 0;
        image_view_create_info.subresourceRange.layerCount = 1;

        VK_CHECK(vkCreateImageView(
            device, &image_view_create_info, nullptr, &lightprofile.eval_data.image_view));
    }

    Lightprofile_data& lp = lightprofile.data;
    lp.angular_resolution_theta = res_x;
    lp.angular_resolution_phi = res_y;
    lp.inv_angular_resolution_theta = 1.0f / float(res_x);
    lp.inv_angular_resolution_phi = 1.0f / float(res_y);
    lp.theta_phi_start_x = start_x;
    lp.theta_phi_start_y = start_y;
    lp.theta_phi_delta_x = delta_x;
    lp.theta_phi_delta_y = delta_y;
    lp.theta_phi_inv_delta_x = delta_x ? (1.0f / delta_x) : 0.0f;
    lp.theta_phi_inv_delta_y = delta_y ? (1.0f / delta_y) : 0.0f;
    lp.candela_multiplier = candela_multiplier;
    lp.total_power = total_power;
    lightprofile.has_data = true;

    return lightprofile;
}

// Creates the image and image view for the given texture index.
Vulkan_texture create_material_texture(
    VkDevice device,
    VkPhysicalDevice physical_device,
    VkQueue queue,
    VkCommandPool command_pool,
    mi::neuraylib::ITransaction* transaction,
    mi::neuraylib::IImage_api* image_api,
    const mi::neuraylib::ITarget_code* target_code,
    mi::Size texture_index,
    bool enable_derivatives)
{
    // Get access to the texture data by the texture database name from the target code.
    mi::base::Handle<const mi::neuraylib::ITexture> texture(
        transaction->access<mi::neuraylib::ITexture>(target_code->get_texture(texture_index)));
    mi::base::Handle<const mi::neuraylib::IImage> image(
        transaction->access<mi::neuraylib::IImage>(texture->get_image()));
    mi::base::Handle<const mi::neuraylib::ICanvas> canvas(image->get_canvas(0, 0, 0));
    mi::Uint32 tex_width = canvas->get_resolution_x();
    mi::Uint32 tex_height = canvas->get_resolution_y();
    mi::Uint32 tex_layers = canvas->get_layers_size();

    if (image->is_uvtile() || image->is_animated())
    {
        std::cerr << "The example does not support uvtile and/or animated textures!" << std::endl;
        terminate();
    }

    // For simplicity, the texture access functions are only implemented for float4, so the
    // texture data is converted into the operating color space and to "Color" here.
    const char* texture_name = target_code->get_texture(texture_index);
    if (mi::examples::color_space::convert_to_operating_color_space(
            image_api, texture.get(), /*frame_id*/ 0, /*uvtile_id*/ 0, "Color",
            canvas, texture_name) != 0)
    {
        terminate();
    }

    // Create the Vulkan image
    VkImageCreateInfo image_create_info = {};
    image_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_create_info.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_create_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    image_create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    // This example supports only 2D and 3D textures (no PTEX or cube)
    mi::neuraylib::ITarget_code::Texture_shape texture_shape
        = target_code->get_texture_shape(texture_index);

    std::vector<mi::base::Handle<const mi::neuraylib::ICanvas>> mip_canvases;
    mip_canvases.push_back(canvas);
    if (enable_derivatives
        && texture_shape == mi::neuraylib::ITarget_code::Texture_shape_2d
        && tex_width > 1 && tex_height > 1)
    {
        // Generate mip levels in the operating color space.
        // The SDK stops the chain once either dimension reaches one pixel.
        mi::base::Handle<mi::IArray> mipmaps(image_api->create_mipmap(canvas.get(), 1.0f));
        check_success(mipmaps);
        for (mi::Size level = 0; level < mipmaps->get_length(); ++level)
        {
            mi::base::Handle<mi::IPointer> ptr(mipmaps->get_element<mi::IPointer>(level));
            mi::base::Handle<const mi::neuraylib::ICanvas> level_canvas(
                ptr->get_pointer<mi::neuraylib::ICanvas>());
            check_success(level_canvas);
            mip_canvases.push_back(level_canvas);
        }
    }

    if (texture_shape == mi::neuraylib::ITarget_code::Texture_shape_2d)
    {
        image_create_info.imageType = VK_IMAGE_TYPE_2D;
        image_create_info.extent.width = tex_width;
        image_create_info.extent.height = tex_height;
        image_create_info.extent.depth = 1;
        image_create_info.arrayLayers = 1;
        image_create_info.mipLevels = static_cast<uint32_t>(mip_canvases.size());
    }
    else if (texture_shape == mi::neuraylib::ITarget_code::Texture_shape_3d
        || texture_shape == mi::neuraylib::ITarget_code::Texture_shape_bsdf_data)
    {
        image_create_info.imageType = VK_IMAGE_TYPE_3D;
        image_create_info.extent.width = tex_width;
        image_create_info.extent.height = tex_height;
        image_create_info.extent.depth = tex_layers;
        image_create_info.arrayLayers = 1;
        image_create_info.mipLevels = 1;
    }
    else
    {
        std::cerr << "Unsupported texture shape!" << std::endl;
        terminate();
    }

    Vulkan_texture material_texture;

    VK_CHECK(vkCreateImage(device, &image_create_info, nullptr,
        &material_texture.image));

    // Allocate device memory for the texture.
    material_texture.device_memory = mi::examples::vk::allocate_and_bind_image_memory(
        device, physical_device, material_texture.image, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    {
        size_t staging_buffer_size = 0;
        std::vector<VkBufferImageCopy> copy_regions;
        for (uint32_t level = 0; level < mip_canvases.size(); ++level)
        {
            const auto& level_canvas = mip_canvases[level];
            VkBufferImageCopy region = {};
            region.bufferOffset = staging_buffer_size;
            region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            region.imageSubresource.mipLevel = level;
            region.imageSubresource.layerCount = 1;
            region.imageExtent = { level_canvas->get_resolution_x(),
                level_canvas->get_resolution_y(), level_canvas->get_layers_size() };
            copy_regions.push_back(region);
            staging_buffer_size += size_t(region.imageExtent.width) * region.imageExtent.height
                * region.imageExtent.depth * sizeof(float) * 4; // RGBA32F
        }

        mi::examples::vk::Staging_buffer staging_buffer(device, physical_device,
            staging_buffer_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);

        // Pack all mip levels and layers into one staging buffer.
        uint8_t* mapped_data = static_cast<uint8_t*>(staging_buffer.map_memory());
        for (const auto& level_canvas : mip_canvases)
        {
            const size_t layer_size = size_t(level_canvas->get_resolution_x())
                * level_canvas->get_resolution_y() * sizeof(float) * 4;
            for (mi::Uint32 layer = 0; layer < level_canvas->get_layers_size(); ++layer)
            {
                mi::base::Handle<const mi::neuraylib::ITile> tile(level_canvas->get_tile(layer));
                std::memcpy(mapped_data, tile->get_data(), layer_size);
                mapped_data += layer_size;
            }
        }
        staging_buffer.unmap_memory();

        // Upload the mip chain and make every level visible to the path tracer.
        mi::examples::vk::Temporary_command_buffer command_buffer(device, command_pool);
        command_buffer.begin();

        mi::examples::vk::transitionImageLayout(command_buffer.get(),
            /*image=*/           material_texture.image,
            /*src_access_mask=*/ 0,
            /*dst_access_mask=*/ VK_ACCESS_TRANSFER_WRITE_BIT,
            /*old_layout=*/      VK_IMAGE_LAYOUT_UNDEFINED,
            /*new_layout=*/      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            /*src_stage_mask=*/  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            /*dst_stage_mask=*/  VK_PIPELINE_STAGE_TRANSFER_BIT,
            /*aspect_mask=*/     VK_IMAGE_ASPECT_COLOR_BIT,
            /*base_mip_level=*/  0,
            /*mip_level_count=*/ image_create_info.mipLevels);

        vkCmdCopyBufferToImage(command_buffer.get(), staging_buffer.get(),
            material_texture.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            static_cast<uint32_t>(copy_regions.size()), copy_regions.data());

        mi::examples::vk::transitionImageLayout(command_buffer.get(),
            /*image=*/           material_texture.image,
            /*src_access_mask=*/ VK_ACCESS_TRANSFER_WRITE_BIT,
            /*dst_access_mask=*/ VK_ACCESS_SHADER_READ_BIT,
            /*old_layout=*/      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            /*new_layout=*/      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            /*src_stage_mask=*/  VK_PIPELINE_STAGE_TRANSFER_BIT,
            /*dst_stage_mask=*/  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            /*aspect_mask=*/     VK_IMAGE_ASPECT_COLOR_BIT,
            /*base_mip_level=*/  0,
            /*mip_level_count=*/ image_create_info.mipLevels);

        command_buffer.end_and_submit(queue);
    }

    // Create the image view
    VkImageViewCreateInfo image_view_create_info = {};
    image_view_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    image_view_create_info.image = material_texture.image;
    image_view_create_info.viewType = (image_create_info.imageType == VK_IMAGE_TYPE_2D)
        ? VK_IMAGE_VIEW_TYPE_2D : VK_IMAGE_VIEW_TYPE_3D;
    image_view_create_info.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    image_view_create_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    image_view_create_info.subresourceRange.baseMipLevel = 0;
    image_view_create_info.subresourceRange.levelCount = image_create_info.mipLevels;
    image_view_create_info.subresourceRange.baseArrayLayer = 0;
    image_view_create_info.subresourceRange.layerCount = 1;

    VK_CHECK(vkCreateImageView(
        device, &image_view_create_info, nullptr, &material_texture.image_view));

    return material_texture;
}


//------------------------------------------------------------------------------
// Application and rendering logic
//------------------------------------------------------------------------------
class Df_vulkan_app : public mi::examples::vk::Vulkan_example_app
{
public:
    Df_vulkan_app(
        mi::base::Handle<mi::neuraylib::ITransaction> transaction,
        mi::base::Handle<mi::neuraylib::INeuray> neuray,
        mi::base::Handle<const mi::neuraylib::ITarget_code> target_code,
        mi::base::Handle<const mi::neuraylib::ICompiled_material> compiled_material,
        mi::base::Handle<const mi::neuraylib::IAnnotation_list> material_parameter_annotations,
        mi::Size argument_block_index,
        const Options& options)
    : Vulkan_example_app(neuray.get())
    , m_transaction(transaction)
    , m_target_code(target_code)
    , m_compiled_material(compiled_material)
    , m_material_parameter_annotations(material_parameter_annotations)
    , m_argument_block_index(argument_block_index)
    , m_options(options)
    {
    }

    virtual void init_resources() override;
    virtual void cleanup_resources() override;

    // All framebuffer size dependent resources need to be recreated
    // when the swapchain is recreated due to not being optimal anymore
    // or because the window was resized.
    virtual void recreate_size_dependent_resources() override;

    // Updates the application logic. This is called right before the
    // next frame is rendered.
    virtual void update(float elapsed_seconds, uint32_t frame_index) override;

    // Populates the current frame's command buffer. The base application's
    // render pass has already been started at this point.
    virtual void render(VkCommandBuffer command_buffer, uint32_t frame_index, uint32_t image_index) override;

    // Window event handlers.
    virtual void key_callback(int key, int action, int mods) override;
    virtual void mouse_button_callback(int button, int action) override;
    virtual void mouse_scroll_callback(float offset_x, float offset_y) override;
    virtual void mouse_move_callback(float pos_x, float pos_y) override;
    virtual void resized_callback(uint32_t width, uint32_t height) override;

private:
    struct Camera_state
    {
        float base_distance;
        float theta;
        float phi;
        float zoom;
    };

    struct Render_params
    {
        // Camera
        alignas(16) mi::Float32_3 cam_pos;
        alignas(16) mi::Float32_3 cam_dir;
        alignas(16) mi::Float32_3 cam_right;
        alignas(16) mi::Float32_3 cam_up;
        float cam_focal;

        // Point light
        alignas(16) mi::Float32_3 point_light_pos;
        alignas(16) mi::Float32_3 point_light_color;
        float point_light_intensity;

        // Environment
        float environment_intensity_factor;
        float environment_inv_integral;
        float environment_rotation;
        uint32_t background_color_enabled;
        alignas(16) mi::Float32_3 background_color;

        // Render params
        uint32_t max_path_length;
        uint32_t samples_per_iteration;
        uint32_t progressive_iteration;
        uint32_t uv_flip;
        alignas(8) mi::Float32_2 uv_scale;
        mi::Float32_2 uv_offset;
        uint32_t uv_repeat;
        uint32_t uv_clamp;
        uint32_t bsdf_data_flags;

        // Spectral rendering
        float spectral_min_wavelength;
        float spectral_max_wavelength;
    };

private:
    void do_settings_and_stats_gui();

    void update_camera_render_params(const Camera_state& cam_state);

    void create_accumulation_images();

    // Creates the rendering shader module. The generated GLSL target code,
    // GLSL MDL renderer runtime implementation, and renderer code are compiled
    // and linked together here.
    VkShaderModule create_path_trace_shader_module();

    // Creates the descriptors set layout which is used to create the
    // pipeline layout. Here the number of material resources is declared.
    void create_descriptor_set_layouts();

    // Create the pipeline layout and state for rendering a fullscreen triangle.
    void create_pipeline_layouts();
    void create_pipelines();

    void create_render_params_buffers();

    void create_environment_map();

    // Creates the descriptor pool and set that hold enough space for all
    // material resources, and are used during rendering to access the
    // the resources.
    void create_descriptor_pool_and_sets();

    void create_query_pool();

    void update_accumulation_image_descriptors();

    void write_accum_images_to_files();

private:
    mi::base::Handle<mi::neuraylib::ITransaction> m_transaction;
    mi::base::Handle<const mi::neuraylib::ITarget_code> m_target_code;
    mi::base::Handle<const mi::neuraylib::ICompiled_material> m_compiled_material;
    mi::base::Handle<const mi::neuraylib::IAnnotation_list> m_material_parameter_annotations;
    mi::Size m_argument_block_index;
    Options m_options;

    enum AccumImage
    {
        ACCUM_IMAGE_BEAUTY = 0,
        ACCUM_IMAGE_AUX_ALBEDO_DIFFUSE,
        ACCUM_IMAGE_AUX_ALBEDO_GLOSSY,
        ACCUM_IMAGE_AUX_NORMAL,
        ACCUM_IMAGE_AUX_ROUGHNESS,
        ACCUM_IMAGE_COUNT
    };
    Vulkan_texture m_accum_images[ACCUM_IMAGE_COUNT];
    VkSampler m_linear_sampler = nullptr;
    VkSampler m_derivative_sampler = nullptr;

    VkRenderPass m_path_trace_render_pass = nullptr;
    VkPipelineLayout m_path_trace_pipeline_layout = nullptr;
    VkPipelineLayout m_display_pipeline_layout = nullptr;
    VkPipeline m_path_trace_pipeline = nullptr;
    VkPipeline m_display_pipeline = nullptr;

    VkDescriptorSetLayout m_path_trace_descriptor_set_layout = nullptr;
    VkDescriptorSetLayout m_display_descriptor_set_layout = nullptr;
    VkDescriptorPool m_descriptor_pool = nullptr;
    std::vector<VkDescriptorSet> m_path_trace_descriptor_sets;
    VkDescriptorSet m_display_descriptor_set;
    std::vector<Vulkan_buffer> m_render_params_buffers;
    VkQueryPool m_query_pool;

    Vulkan_texture m_environment_map;
    Vulkan_buffer m_environment_sampling_data_buffer;
    VkSampler m_environment_sampler;

    // Material resources
    Vulkan_buffer m_ro_data_buffer;
    Vulkan_buffer m_argument_block_buffer;
    std::vector<mi::examples::vk::Staging_buffer> m_argument_block_staging_buffers;
    std::vector<Vulkan_texture> m_material_textures_2d;
    std::vector<Vulkan_texture> m_material_textures_3d;
    mi::base::Handle<mi::neuraylib::ITarget_argument_block> m_argument_block;

    // Measured-BSDF resources (df::measured_bsdf). Empty when the material does not reference
    // any bsdf_measurement.
    std::vector<Mbsdf> m_mbsdfs;
    Vulkan_buffer m_mbsdf_part_data_buffer; // single SSBO holding 2 * m_mbsdfs.size() entries
    VkSampler m_mbsdf_sampler = nullptr;

    // Light-profile resources (df::measured_edf / IES). Empty when the material does not
    // reference any light_profile.
    std::vector<Lightprofile> m_lightprofiles;
    Vulkan_buffer m_lightprofile_data_buffer; // single SSBO holding m_lightprofiles.size() entries
    VkSampler m_lightprofile_sampler = nullptr;

    Render_params m_render_params;
    bool m_restart_progressive = true; // Restart progressive rendering in the next frame
    bool m_material_changed = false; // If the argument buffer needs to be updated
    uint32_t m_display_buffer_index = 0; // Which buffer to display
    bool m_show_gui = true;
    bool m_first_stats_update = true;
    double m_last_stats_update;
    float m_render_time = 0.0f;
    bool m_vsync_enabled = true;

    // Camera movement
    Camera_state m_camera_state;
    mi::Float32_2 m_mouse_start;
    bool m_camera_moving = false;
};

void Df_vulkan_app::init_resources()
{
    glslang::InitializeProcess();

    m_linear_sampler = mi::examples::vk::create_linear_sampler(m_device);

    if (m_options.enable_derivatives)
    {
        VkSamplerCreateInfo sampler_info = {};
        sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sampler_info.magFilter = VK_FILTER_LINEAR;
        sampler_info.minFilter = VK_FILTER_LINEAR;
        sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sampler_info.maxLod = VK_LOD_CLAMP_NONE;
        // Use anisotropic filtering when supported; otherwise use trilinear filtering.
        sampler_info.anisotropyEnable = m_max_sampler_anisotropy > 1.0f;
        sampler_info.maxAnisotropy = std::min(16.0f, m_max_sampler_anisotropy);
        VK_CHECK(vkCreateSampler(m_device, &sampler_info, nullptr, &m_derivative_sampler));
    }

    // Create the render resources for the material
    //
    // Create the storage buffer for the material's read-only data
    mi::Size num_segments = m_target_code->get_ro_data_segment_count();
    if (num_segments > 0)
    {
        if (num_segments > 1)
        {
            std::cerr << "Multiple data segments are defined for read-only data."
                << " This should not be the case if a read-only segment or SSBO is used.\n";
            terminate();
        }

        m_ro_data_buffer = create_storage_buffer(
            m_device, m_physical_device, m_graphics_queue, m_command_pool,
            m_target_code->get_ro_data_segment_data(0),
            m_target_code->get_ro_data_segment_size(0));
    }

    // Create the storage buffers for the material's argument block
    bool is_class_compiled = (m_argument_block_index != mi::Size(-1));
    if (is_class_compiled)
    {
        // We create our own copy of the argument data block, so we can modify the material parameters
        mi::base::Handle<const mi::neuraylib::ITarget_argument_block> readonly_argument_block(
            m_target_code->get_argument_block(m_argument_block_index));
        m_argument_block = readonly_argument_block->clone();

        // We create a device-local storage buffer for the argument block for simplicity since we
        // we don't expect to change the material parameters every frame.
        // This choice is not meant to be a recommendation. The appropriate memory properties and
        // buffer update strategies depend on the application.
        m_argument_block_buffer = create_storage_buffer(
            m_device, m_physical_device, m_graphics_queue, m_command_pool,
            m_argument_block->get_data(), m_argument_block->get_size());

        // Need the staging buffer so we can update the argument block storage buffers later
        m_argument_block_staging_buffers.reserve(m_image_count);
        for (uint32_t i = 0; i < m_image_count; i++)
        {
            m_argument_block_staging_buffers.emplace_back(
                m_device, m_physical_device, m_argument_block->get_size(), VK_BUFFER_USAGE_TRANSFER_SRC_BIT);
        }
    }

    // Record the indices of each texture in their respective array
    // e.g. the indices of 2D textures in the m_material_textures_2d array
    std::vector<uint32_t> material_textures_indices;

    // Create the textures for the material
    if (m_target_code->get_texture_count() > 0)
    {
        // The first texture (index = 0) is always the invalid texture in MDL
        material_textures_indices.reserve(m_target_code->get_texture_count() - 1);

        for (mi::Size i = 1; i < m_target_code->get_texture_count(); i++)
        {
            Vulkan_texture texture = create_material_texture(
                m_device, m_physical_device, m_graphics_queue, m_command_pool,
                m_transaction.get(), m_image_api.get(), m_target_code.get(), i,
                m_options.enable_derivatives);

            switch (m_target_code->get_texture_shape(i))
            {
            case mi::neuraylib::ITarget_code::Texture_shape_2d:
                material_textures_indices.push_back(static_cast<uint32_t>(m_material_textures_2d.size()));
                m_material_textures_2d.push_back(texture);
                break;
            case mi::neuraylib::ITarget_code::Texture_shape_3d:
            case mi::neuraylib::ITarget_code::Texture_shape_bsdf_data:
                material_textures_indices.push_back(static_cast<uint32_t>(m_material_textures_3d.size()));
                m_material_textures_3d.push_back(texture);
                break;
            default:
                std::cerr << "Unsupported texture shape!" << std::endl;
                terminate();
                break;
            }
        }
    }

    // Load measured BSDFs (df::measured_bsdf). Slot 0 is always the "invalid" measurement so
    // we start at 1, matching the convention used for textures above and in the GLSL runtime
    // (bm_idx - 1 indexes into uMbsdfPartData / uMbsdf*[]).
    if (m_target_code->get_bsdf_measurement_count() > 1)
    {
        m_mbsdfs.reserve(m_target_code->get_bsdf_measurement_count() - 1);
        for (mi::Size i = 1; i < m_target_code->get_bsdf_measurement_count(); ++i)
        {
            m_mbsdfs.push_back(create_material_mbsdf(
                m_device, m_physical_device, m_graphics_queue, m_command_pool,
                m_transaction.get(), m_target_code.get(), i));
        }

        // Pack the per-part metadata into a single SSBO. The SSBO is indexed by
        // 2*(bm_idx - 1) + part on the GLSL side. Entries for measurements that did not
        // load have has_data = 0 (set by default-initialization in Mbsdf::part_data) and
        // are returned as the invalid measurement by the runtime.
        std::vector<Mbsdf_part_data> part_data;
        part_data.reserve(m_mbsdfs.size() * 2);
        for (const Mbsdf& mb : m_mbsdfs)
        {
            part_data.push_back(mb.part_data[0]);
            part_data.push_back(mb.part_data[1]);
        }

        m_mbsdf_part_data_buffer = create_storage_buffer(
            m_device, m_physical_device, m_graphics_queue, m_command_pool,
            part_data.data(), part_data.size() * sizeof(Mbsdf_part_data));

        VkSamplerCreateInfo sampler_create_info = {};
        sampler_create_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sampler_create_info.magFilter = VK_FILTER_LINEAR;
        sampler_create_info.minFilter = VK_FILTER_LINEAR;
        sampler_create_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sampler_create_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler_create_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler_create_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler_create_info.unnormalizedCoordinates = VK_FALSE;
        VK_CHECK(vkCreateSampler(
            m_device, &sampler_create_info, nullptr, &m_mbsdf_sampler));
    }

    // Load light profiles (df::measured_edf / IES). Slot 0 is always the "invalid" profile so
    // we start at 1, matching the texture / MBSDF convention and the GLSL runtime
    // (lp_idx - 1 indexes into uLightprofileData / uLightprofile*[]).
    if (m_target_code->get_light_profile_count() > 1)
    {
        m_lightprofiles.reserve(m_target_code->get_light_profile_count() - 1);
        for (mi::Size i = 1; i < m_target_code->get_light_profile_count(); ++i)
        {
            m_lightprofiles.push_back(create_material_lightprofile(
                m_device, m_physical_device, m_graphics_queue, m_command_pool,
                m_transaction.get(), m_target_code.get(), i));
        }

        std::vector<Lightprofile_data> lp_data;
        lp_data.reserve(m_lightprofiles.size());
        for (const Lightprofile& lp : m_lightprofiles)
            lp_data.push_back(lp.data);

        m_lightprofile_data_buffer = create_storage_buffer(
            m_device, m_physical_device, m_graphics_queue, m_command_pool,
            lp_data.data(), lp_data.size() * sizeof(Lightprofile_data));

        VkSamplerCreateInfo sampler_create_info = {};
        sampler_create_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sampler_create_info.magFilter = VK_FILTER_LINEAR;
        sampler_create_info.minFilter = VK_FILTER_LINEAR;
        sampler_create_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        sampler_create_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler_create_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler_create_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sampler_create_info.unnormalizedCoordinates = VK_FALSE;
        VK_CHECK(vkCreateSampler(
            m_device, &sampler_create_info, nullptr, &m_lightprofile_sampler));
    }

    create_descriptor_set_layouts();
    create_pipeline_layouts();
    create_accumulation_images();
    create_pipelines();
    create_render_params_buffers();
    create_environment_map();
    create_descriptor_pool_and_sets();
    create_query_pool();

    // Initialize render parameters
    m_render_params.progressive_iteration = 0;
    m_render_params.max_path_length = m_options.max_path_length;
    m_render_params.samples_per_iteration = m_options.samples_per_iteration;
    m_render_params.uv_flip = m_options.uv_flip ? 1 : 0;
    m_render_params.uv_scale = m_options.uv_scale;
    m_render_params.uv_offset = m_options.uv_offset;
    m_render_params.uv_repeat = m_options.uv_repeat ? 1 : 0;
    m_render_params.uv_clamp = m_options.uv_clamp ? 1 : 0;
    m_render_params.bsdf_data_flags = m_options.allowed_scatter_mode;

    m_render_params.point_light_pos = m_options.light_pos;
    m_render_params.point_light_intensity = m_options.light_enabled
        ? std::max(std::max(m_options.light_intensity.x, m_options.light_intensity.y), m_options.light_intensity.z)
        : 0.0f;
    m_render_params.point_light_color = m_render_params.point_light_intensity > 0.0f
        ? m_options.light_intensity / m_render_params.point_light_intensity
        : m_options.light_intensity;

    m_render_params.environment_intensity_factor = m_options.hdr_intensity;
    m_render_params.environment_rotation = m_options.hdr_rotate;
    m_render_params.background_color = m_options.background_color;
    m_render_params.background_color_enabled = m_options.background_color_enabled ? 1 : 0;
    m_render_params.spectral_min_wavelength = m_options.spectral_min_wavelength;
    m_render_params.spectral_max_wavelength = m_options.spectral_max_wavelength;

    const float fov = m_options.cam_fov;
    const float to_radians = static_cast<float>(M_PI / 180.0);
    m_render_params.cam_focal = 1.0f / mi::math::tan(fov / 2.0f * to_radians);

    // Setup camera
    mi::Float32_3 inv_dir = m_options.cam_pos - m_options.cam_lookat;
    m_camera_state.base_distance = mi::math::length(inv_dir);
    inv_dir /= m_camera_state.base_distance;
    m_camera_state.phi = mi::math::atan2(inv_dir.x, inv_dir.z);
    m_camera_state.theta = mi::math::acos(inv_dir.y);
    m_camera_state.zoom = 0;

    update_camera_render_params(m_camera_state);

    // Init gui
    if (!m_options.no_window)
    {
        IMGUI_CHECKVERSION();
        ImGui::CreateContext();

        ImGui_ImplVulkan_InitInfo imgui_init_info = {};
        imgui_init_info.Instance = m_instance;
        imgui_init_info.PhysicalDevice = m_physical_device;
        imgui_init_info.Device = m_device;
        imgui_init_info.QueueFamily = m_graphics_queue_family_index;
        imgui_init_info.Queue = m_graphics_queue;
        imgui_init_info.DescriptorPool = m_descriptor_pool;
        imgui_init_info.RenderPass = m_main_render_pass;
        imgui_init_info.MinImageCount = m_image_count;
        imgui_init_info.ImageCount = m_image_count;

        ImGui_ImplGlfw_InitForVulkan(m_window, false);
        ImGui_ImplVulkan_Init(&imgui_init_info);
        ImGui::GetIO().IniFilename = nullptr; // disable creating imgui.ini
        ImGui::StyleColorsDark();
        ImGui::GetStyle().Alpha = 0.7f;
        ImGui::GetStyle().WindowBorderSize = 0;

        glfwSetCharCallback(m_window, ImGui_ImplGlfw_CharCallback);

        m_show_gui = !m_options.hide_gui;
    }
}

void Df_vulkan_app::cleanup_resources()
{
    // In headless mode we output the accumulation buffers to files
    if (m_options.no_window)
        write_accum_images_to_files();

    // Cleanup imgui
    if (!m_options.no_window)
    {
        ImGui_ImplVulkan_Shutdown();
        ImGui_ImplGlfw_Shutdown();
        ImGui::DestroyContext();
    }

    // Cleanup resources
    for (Vulkan_texture& texture : m_material_textures_3d)
        texture.destroy(m_device);
    for (Vulkan_texture& texture : m_material_textures_2d)
        texture.destroy(m_device);
    for (Mbsdf& mbsdf : m_mbsdfs)
        mbsdf.destroy(m_device);
    m_mbsdf_part_data_buffer.destroy(m_device);
    if (m_mbsdf_sampler != VK_NULL_HANDLE)
        vkDestroySampler(m_device, m_mbsdf_sampler, nullptr);
    for (Lightprofile& lightprofile : m_lightprofiles)
        lightprofile.destroy(m_device);
    m_lightprofile_data_buffer.destroy(m_device);
    if (m_lightprofile_sampler != VK_NULL_HANDLE)
        vkDestroySampler(m_device, m_lightprofile_sampler, nullptr);
    m_ro_data_buffer.destroy(m_device);
    m_argument_block_buffer.destroy(m_device);
    m_argument_block_staging_buffers.clear();

    m_environment_sampling_data_buffer.destroy(m_device);
    m_environment_map.destroy(m_device);

    for (Vulkan_buffer& buffer : m_render_params_buffers)
        buffer.destroy(m_device);

    vkDestroyQueryPool(m_device, m_query_pool, nullptr);
    vkDestroyDescriptorPool(m_device, m_descriptor_pool, nullptr);
    vkDestroyDescriptorSetLayout(m_device, m_display_descriptor_set_layout, nullptr);
    vkDestroyDescriptorSetLayout(m_device, m_path_trace_descriptor_set_layout, nullptr);
    vkDestroyPipelineLayout(m_device, m_display_pipeline_layout, nullptr);
    vkDestroyPipelineLayout(m_device, m_path_trace_pipeline_layout, nullptr);
    vkDestroyPipeline(m_device, m_path_trace_pipeline, nullptr);
    vkDestroyPipeline(m_device, m_display_pipeline, nullptr);
    vkDestroyRenderPass(m_device, m_path_trace_render_pass, nullptr);
    vkDestroySampler(m_device, m_linear_sampler, nullptr);
    vkDestroySampler(m_device, m_derivative_sampler, nullptr);

    for (Vulkan_texture& texture : m_accum_images)
        texture.destroy(m_device);
    vkDestroySampler(m_device, m_environment_sampler, nullptr);

    glslang::FinalizeProcess();
}

// All framebuffer size dependent resources need to be recreated
// when the swapchain is recreated due to not being optimal anymore
// or because the window was resized.
void Df_vulkan_app::recreate_size_dependent_resources()
{
    vkDestroyPipeline(m_device, m_path_trace_pipeline, nullptr);
    vkDestroyPipeline(m_device, m_display_pipeline, nullptr);
    vkDestroyRenderPass(m_device, m_path_trace_render_pass, nullptr);

    for (Vulkan_texture& texture : m_accum_images)
        texture.destroy(m_device);

    create_accumulation_images();
    create_pipelines();

    update_accumulation_image_descriptors();
}

// Updates the application logic. This is called right before the
// next frame is rendered.
void Df_vulkan_app::update(float elapsed_seconds, uint32_t frame_index)
{
    uint64_t timestamps[2];
    VkResult result = vkGetQueryPoolResults(m_device, m_query_pool, frame_index * 2, 2,
        sizeof(uint64_t) * 2, timestamps, sizeof(uint64_t), VK_QUERY_RESULT_64_BIT);
    if (result == VK_SUCCESS)
    {
        auto time_now = glfwGetTime();
        if (time_now - m_last_stats_update > 0.5 || m_first_stats_update)
        {
            VkPhysicalDeviceProperties device_properties;
            vkGetPhysicalDeviceProperties(m_physical_device, &device_properties);

            m_render_time = (float)((timestamps[1] - timestamps[0])
                * (double)device_properties.limits.timestampPeriod * 1e-6);

            m_first_stats_update = false;
            m_last_stats_update = time_now;
        }
    }

    if (!m_options.no_window && m_show_gui)
        do_settings_and_stats_gui();

    if (m_restart_progressive)
        m_render_params.progressive_iteration = 0;

    // Update current frame's render params uniform buffer
    std::memcpy(m_render_params_buffers[frame_index].mapped_data,
        &m_render_params, sizeof(Render_params));

    m_render_params.progressive_iteration += m_options.samples_per_iteration;
}

// Populates the current frame's command buffer.
void Df_vulkan_app::render(VkCommandBuffer command_buffer, uint32_t frame_index, uint32_t image_index)
{
    // Update the storage buffer for the material's argument block if any argument value changed
    if (m_material_changed)
    {
        m_material_changed = false;

        void* mapped_data = m_argument_block_staging_buffers[frame_index].map_memory();
        std::memcpy(mapped_data, m_argument_block->get_data(), m_argument_block->get_size());
        m_argument_block_staging_buffers[frame_index].unmap_memory();

        VkBufferCopy copy_region = {};
        copy_region.size = m_argument_block->get_size();

        vkCmdCopyBuffer(command_buffer,
            m_argument_block_staging_buffers[frame_index].get(), m_argument_block_buffer.buffer, 1, &copy_region);
    }

    // Path trace compute pass
    vkCmdBindPipeline(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE, m_path_trace_pipeline);

    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_COMPUTE,
        m_path_trace_pipeline_layout, 0, 1, &m_path_trace_descriptor_sets[frame_index],
        0, nullptr);

    if (m_restart_progressive)
    {
        m_restart_progressive = false;

        for (const Vulkan_texture& accum_image : m_accum_images)
        {
            VkClearColorValue clear_color = { { 0.0f, 0.0f, 0.0f, 0.0f } };

            VkImageSubresourceRange clear_range;
            clear_range.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            clear_range.baseMipLevel = 0;
            clear_range.levelCount = 1;
            clear_range.baseArrayLayer = 0;
            clear_range.layerCount = 1;

            vkCmdClearColorImage(command_buffer,
                accum_image.image, VK_IMAGE_LAYOUT_GENERAL, &clear_color, 1, &clear_range);
        }
    }

    vkCmdResetQueryPool(command_buffer, m_query_pool, frame_index * 2, 2);
    vkCmdWriteTimestamp(command_buffer, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, m_query_pool, frame_index * 2);

    uint32_t group_count_x = (m_image_width + g_local_size_x - 1) / g_local_size_x;
    uint32_t group_count_y = (m_image_height + g_local_size_y - 1) / g_local_size_y;
    vkCmdDispatch(command_buffer, group_count_x, group_count_y, 1);

    vkCmdWriteTimestamp(command_buffer, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, m_query_pool, frame_index * 2 + 1);

    for (const Vulkan_texture& accum_image : m_accum_images)
    {
        mi::examples::vk::transitionImageLayout(command_buffer,
            /*image=*/           accum_image.image,
            /*src_access_mask=*/ VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
            /*dst_access_mask=*/ VK_ACCESS_SHADER_READ_BIT,
            /*old_layout=*/      VK_IMAGE_LAYOUT_GENERAL,
            /*new_layout=*/      VK_IMAGE_LAYOUT_GENERAL,
            /*src_stage_mask=*/  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            /*dst_stage_mask=*/  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    }

    // Display render pass
    VkRenderPassBeginInfo render_pass_begin_info = {};
    render_pass_begin_info.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
    render_pass_begin_info.renderPass = m_main_render_pass;
    render_pass_begin_info.framebuffer = m_framebuffers[image_index];
    render_pass_begin_info.renderArea = { {0, 0}, {m_image_width, m_image_height} };

    VkClearValue clear_values[2];
    clear_values[0].color = { { 0.0f, 0.0f, 0.0f, 1.0f } };
    clear_values[1].depthStencil = { 1.0f, 0 };
    render_pass_begin_info.clearValueCount = std::size(clear_values);
    render_pass_begin_info.pClearValues = clear_values;

    vkCmdBeginRenderPass(
        command_buffer, &render_pass_begin_info, VK_SUBPASS_CONTENTS_INLINE);

    vkCmdBindPipeline(
        command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS, m_display_pipeline);

    vkCmdBindDescriptorSets(command_buffer, VK_PIPELINE_BIND_POINT_GRAPHICS,
        m_display_pipeline_layout, 0, 1, &m_display_descriptor_set, 0, nullptr);

    vkCmdPushConstants(command_buffer, m_display_pipeline_layout,
        VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(uint32_t), &m_display_buffer_index);

    vkCmdDraw(command_buffer, 3, 1, 0, 0);

    if (!m_options.no_window && m_show_gui)
        ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), command_buffer);
    vkCmdEndRenderPass(command_buffer);
}

// Handles keyboard input from the window.
void Df_vulkan_app::key_callback(int key, int action, int mods)
{
    if (action == GLFW_PRESS && !ImGui::GetIO().WantCaptureKeyboard)
    {
        if (key == GLFW_KEY_ENTER)
            request_screenshot();

        if (key == GLFW_KEY_SPACE)
            m_show_gui = !m_show_gui;

        if (key == GLFW_KEY_R)
            m_restart_progressive = true;

        if (key >= GLFW_KEY_1 && key <= GLFW_KEY_6)
            m_display_buffer_index = key - GLFW_KEY_1;
    }

    ImGui_ImplGlfw_KeyCallback(m_window, key, glfwGetKeyScancode(key), action, mods);
}

void Df_vulkan_app::mouse_button_callback(int button, int action)
{
    if (button == GLFW_MOUSE_BUTTON_LEFT && !ImGui::GetIO().WantCaptureMouse)
    {
        m_camera_moving = (action == GLFW_PRESS);

        double mouse_x, mouse_y;
        glfwGetCursorPos(m_window, &mouse_x, &mouse_y);
        m_mouse_start.x = static_cast<float>(mouse_x);
        m_mouse_start.y = static_cast<float>(mouse_y);
    }

    ImGui_ImplGlfw_MouseButtonCallback(m_window, button, action, 0);
}

void Df_vulkan_app::mouse_scroll_callback(float offset_x, float offset_y)
{
    if (!ImGui::GetIO().WantCaptureMouse)
    {
        if (offset_y < 0.0f)
            m_camera_state.zoom -= 1.0f;
        else if (offset_y > 0.0f)
            m_camera_state.zoom += 1.0f;

        update_camera_render_params(m_camera_state);
        m_restart_progressive = true;
    }

    ImGui_ImplGlfw_ScrollCallback(m_window, offset_x, offset_y);
}

void Df_vulkan_app::mouse_move_callback(float pos_x, float pos_y)
{
    if (m_camera_moving)
    {
        float dx = pos_x - m_mouse_start.x;
        float dy = pos_y - m_mouse_start.y;
        m_mouse_start.x = pos_x;
        m_mouse_start.y = pos_y;

        m_camera_state.phi -= static_cast<float>(dx * 0.001f * M_PI);
        m_camera_state.theta -= static_cast<float>(dy * 0.001f * M_PI);
        m_camera_state.theta = mi::math::max(
            m_camera_state.theta, static_cast<float>(0.0f * M_PI));
        m_camera_state.theta = mi::math::min(
            m_camera_state.theta, static_cast<float>(1.0f * M_PI));

        update_camera_render_params(m_camera_state);
        m_restart_progressive = true;
    }
}

// Gets called when the window is resized.
void Df_vulkan_app::resized_callback(uint32_t width, uint32_t height)
{
    m_restart_progressive = true;
}

void Df_vulkan_app::do_settings_and_stats_gui()
{
    bool changed = false;

    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();

    // Stats overlay
    ImGuiWindowFlags window_flags =
        ImGuiWindowFlags_NoDecoration
        | ImGuiWindowFlags_AlwaysAutoResize
        | ImGuiWindowFlags_NoSavedSettings
        | ImGuiWindowFlags_NoFocusOnAppearing
        | ImGuiWindowFlags_NoNav
        | ImGuiWindowFlags_NoMove;

    const ImGuiViewport* viewport = ImGui::GetMainViewport();
    ImVec2 window_pos(viewport->WorkPos.x + viewport->WorkSize.x - 10.0f, viewport->WorkPos.y + 10.0f);
    ImGui::SetNextWindowPos(window_pos, ImGuiCond_Always, ImVec2(1, 0));
    ImGui::SetNextWindowSize(ImVec2(230, 0));
    ImGui::SetNextWindowBgAlpha(0.4f);

    ImGui::Begin("stats overlay", nullptr, window_flags);
    ImGui::Text("%s", ("progressive iteration: " + std::to_string(m_render_params.progressive_iteration)).c_str());
    ImGui::Separator();
    ImGui::Text("%s", ("render time: " + std::to_string(m_render_time) + " ms").c_str());
    ImGui::End();

    // Settings window
    ImGui::SetNextWindowPos(ImVec2(10, 10), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(360, m_options.use_class_compilation ? 550.0f : 275.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowBgAlpha(0.4f);
    ImGui::Begin("Settings");
    ImGui::PushItemWidth(150);

    ImGui::Text("Display options:");
    ImGui::Separator();
    if (ImGui::Checkbox("Enable VSync", &m_vsync_enabled))
    {
        set_vsync_enabled(m_vsync_enabled);
        changed = true;
    }
    {
        const char* options[] = { "Beauty", "Albedo", "Albedo (Diffuse)", "Albedo (Glossy)", "Normal", "Roughness"};
        changed |= ImGui::Combo("Buffer", (int*)&m_display_buffer_index, options, IM_ARRAYSIZE(options));
    }
    if (m_options.enable_bsdf_flags)
    {
        const char* options[] = { "None", "Reflect only", "Transmit only", "Reflect+Transmit" };
        changed |= ImGui::Combo("BSDF flags", (int*)&m_render_params.bsdf_data_flags, options, IM_ARRAYSIZE(options));
    }
    ImGui::Spacing();

    ImGui::Text("Light parameters:");
    ImGui::Separator();
    changed |= ImGui::ColorEdit3("Point Light Color", m_render_params.point_light_color.begin());
    changed |= ImGui::DragFloat("Point Light Intensity", &m_render_params.point_light_intensity, 10.0f, 0.0f, std::numeric_limits<float>::max());
    changed |= ImGui::DragFloat("Environment Intensity", &m_render_params.environment_intensity_factor, 0.01f, 0.0f, std::numeric_limits<float>::max());
    ImGui::Spacing();

    ImGui::Text("Material parameters:");
    ImGui::Separator();
    if (m_options.use_class_compilation)
    {
        bool material_changed = false;

        mi::base::Handle<const mi::neuraylib::ITarget_value_layout> layout(
            m_target_code->get_argument_block_layout(m_argument_block_index));

        for (mi::Size i = 0; i < m_compiled_material->get_parameter_count(); i++)
        {
            const char* parameter_name = m_compiled_material->get_parameter_name(i);

            const char* display_name = parameter_name;
            float range_min = -std::numeric_limits<float>::max();
            float range_max = std::numeric_limits<float>::max();

            mi::base::Handle<const mi::neuraylib::IAnnotation_block> anno_block(
                m_material_parameter_annotations->get_annotation_block(parameter_name));
            if (anno_block)
            {
                mi::neuraylib::Annotation_wrapper annos(anno_block.get());

                mi::Size anno_index =
                    annos.get_annotation_index("::anno::soft_range(float,float)");
                if (anno_index == mi::Size(-1))
                    anno_index = annos.get_annotation_index("::anno::hard_range(float,float)");
                if (anno_index != mi::Size(-1))
                {
                    annos.get_annotation_param_value(anno_index, 0, range_min);
                    annos.get_annotation_param_value(anno_index, 1, range_max);
                }

                anno_index = annos.get_annotation_index("::anno::display_name(string)");
                if (anno_index != mi::Size(-1))
                    annos.get_annotation_param_value(anno_index, 0, display_name);
            }

            mi::base::Handle<const mi::neuraylib::IValue> argument(
                m_compiled_material->get_argument(i));
            mi::neuraylib::Target_value_layout_state state = layout->get_nested_state(i);

            mi::neuraylib::IValue::Kind argument_kind;
            mi::Size argument_size;
            mi::Size data_offset = layout->get_layout(argument_kind, argument_size, state);
            char* data_ptr = m_argument_block->get_data() + data_offset;

            switch (argument_kind)
            {
            case mi::neuraylib::IValue::VK_FLOAT:
                material_changed |= ImGui::DragFloat(display_name, reinterpret_cast<float*>(data_ptr), 0.01f, range_min, range_max);
                break;
            case mi::neuraylib::IValue::VK_INT:
                material_changed |= ImGui::DragInt(display_name, reinterpret_cast<int*>(data_ptr), 0.25f, (int)range_min, (int)range_max);
                break;
            case mi::neuraylib::IValue::VK_BOOL:
                material_changed |= ImGui::Checkbox(display_name, reinterpret_cast<bool*>(data_ptr));
                break;
            case mi::neuraylib::IValue::VK_VECTOR:
            {
                auto value_vector = argument.get_interface<const mi::neuraylib::IValue_vector>();
                if (value_vector->get_size() == 2)
                    material_changed |= ImGui::DragFloat2(display_name, reinterpret_cast<float*>(data_ptr), 0.01f, range_min, range_max);
                else if (value_vector->get_size() == 3)
                    material_changed |= ImGui::DragFloat3(display_name, reinterpret_cast<float*>(data_ptr), 0.01f, range_min, range_max);
                else if (value_vector->get_size() == 4)
                    material_changed |= ImGui::DragFloat4(display_name, reinterpret_cast<float*>(data_ptr), 0.01f, range_min, range_max);
                break;
            }
            case mi::neuraylib::IValue::VK_COLOR:
                material_changed |= ImGui::ColorEdit3(display_name, reinterpret_cast<float*>(data_ptr));
                break;
            case mi::neuraylib::IValue::VK_ENUM:
            {
                auto value_enum = argument.get_interface<const mi::neuraylib::IValue_enum>();
                auto type_enum = mi::base::make_handle(value_enum->get_type());

                std::vector<const char*> names;
                names.reserve(type_enum->get_size());
                for (mi::Size index = 0; index < type_enum->get_size(); index++)
                    names.push_back(type_enum->get_value_name(index));

                material_changed |= ImGui::Combo(display_name, reinterpret_cast<int*>(data_ptr), names.data(), names.size());
                break;
            }
            case mi::neuraylib::IValue::VK_STRING:
            {
                int* value = reinterpret_cast<int*>(data_ptr);
                char buffer[128];
                const char* str = m_target_code->get_string_constant(*value);
                std::strcpy(buffer, str ? str : "");
                if (ImGui::InputText(display_name, buffer, 128, ImGuiInputTextFlags_EnterReturnsTrue))
                {
                    *value = (int)m_target_code->get_string_constant_count();
                    for (mi::Size index = 0; index < m_target_code->get_string_constant_count(); index++)
                    {
                        if (std::strcmp(buffer, m_target_code->get_string_constant(index)) == 0)
                        {
                            *value = (int)index;
                            break;
                        }
                    }
                    material_changed = true;
                }
                break;
            }
            case mi::neuraylib::IValue::VK_TEXTURE:
            {
                auto get_url = [&](int index)
                {
                    if (index <= 0)
                        return "<unset>";
                    const char* db_name = m_target_code->get_texture(index);
                    auto texture = mi::base::make_handle(
                        m_transaction->access<const mi::neuraylib::ITexture>(db_name));
                    if (texture)
                    {
                        auto image = mi::base::make_handle(
                            m_transaction->access<const mi::neuraylib::IImage>(texture->get_image()));
                        return image->get_filename(0, 0);
                    }
                    return db_name;
                };

                std::vector<const char*> urls;
                urls.reserve(m_target_code->get_texture_count());
                for (mi::Size index = 0; index < m_target_code->get_texture_count(); index++)
                    urls.push_back(get_url((int)index));

                material_changed |= ImGui::Combo(display_name, reinterpret_cast<int*>(data_ptr), urls.data(), urls.size());
                break;
            }
            default:
                break;
            }
        }

        changed |= material_changed;
        m_material_changed = material_changed;
    }
    else
        ImGui::Text("Parameter editing requires class compilation.");

    if (m_options.enable_spectral)
    {
        ImGui::Spacing();
        ImGui::Text("Spectral Rendering:");
        ImGui::Separator();
        if (ImGui::SliderFloat("Min Wavelength (nm)", &m_render_params.spectral_min_wavelength, 380.0f, 780.0f))
        {
            changed = true;
            if (m_render_params.spectral_max_wavelength < m_render_params.spectral_min_wavelength)
                m_render_params.spectral_max_wavelength = m_render_params.spectral_min_wavelength;
        }
        if (ImGui::SliderFloat("Max Wavelength (nm)", &m_render_params.spectral_max_wavelength, 380.0f, 780.0f))
        {
            changed = true;
            if (m_render_params.spectral_min_wavelength > m_render_params.spectral_max_wavelength)
                m_render_params.spectral_min_wavelength = m_render_params.spectral_max_wavelength;
        }
    }

    if (changed)
        m_restart_progressive = true;

    ImGui::End();
    ImGui::Render();
}

void Df_vulkan_app::update_camera_render_params(const Camera_state& cam_state)
{
    m_render_params.cam_dir.x = -mi::math::sin(cam_state.phi) * mi::math::sin(cam_state.theta);
    m_render_params.cam_dir.y = -mi::math::cos(cam_state.theta);
    m_render_params.cam_dir.z = -mi::math::cos(cam_state.phi) * mi::math::sin(cam_state.theta);

    m_render_params.cam_right.x = mi::math::cos(cam_state.phi);
    m_render_params.cam_right.y = 0.0f;
    m_render_params.cam_right.z = -mi::math::sin(cam_state.phi);

    m_render_params.cam_up.x = -mi::math::sin(cam_state.phi) * mi::math::cos(cam_state.theta);
    m_render_params.cam_up.y = mi::math::sin(cam_state.theta);
    m_render_params.cam_up.z = -mi::math::cos(cam_state.phi) * mi::math::cos(cam_state.theta);

    const float dist = cam_state.base_distance * mi::math::pow(0.95f, cam_state.zoom);
    m_render_params.cam_pos = m_options.cam_lookat - m_render_params.cam_dir * dist;
}

void Df_vulkan_app::create_accumulation_images()
{
    VkImageCreateInfo image_create_info = {};
    image_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_create_info.imageType = VK_IMAGE_TYPE_2D;
    image_create_info.format = g_accumulation_texture_format;
    image_create_info.extent.width = m_image_width;
    image_create_info.extent.height = m_image_height;
    image_create_info.extent.depth = 1;
    image_create_info.mipLevels = 1;
    image_create_info.arrayLayers = 1;
    image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_create_info.usage = VK_IMAGE_USAGE_STORAGE_BIT
        | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    image_create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    for (Vulkan_texture& accum_image : m_accum_images)
    {
        VK_CHECK(vkCreateImage(m_device, &image_create_info, nullptr, &accum_image.image));

        accum_image.device_memory = mi::examples::vk::allocate_and_bind_image_memory(
            m_device, m_physical_device, accum_image.image, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    }

    { // Transition image layout
        mi::examples::vk::Temporary_command_buffer command_buffer(m_device, m_command_pool);
        command_buffer.begin();

        for (Vulkan_texture& accum_image : m_accum_images)
        {
            mi::examples::vk::transitionImageLayout(command_buffer.get(),
                /*image=*/           accum_image.image,
                /*src_access_mask=*/ 0,
                /*dst_access_mask=*/ VK_ACCESS_SHADER_READ_BIT,
                /*old_layout=*/      VK_IMAGE_LAYOUT_UNDEFINED,
                /*new_layout=*/      VK_IMAGE_LAYOUT_GENERAL,
                /*src_stage_mask=*/  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                /*dst_stage_mask=*/  VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        }

        command_buffer.end_and_submit(m_graphics_queue);
    }

    VkImageViewCreateInfo image_view_create_info = {};
    image_view_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    image_view_create_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    image_view_create_info.format = g_accumulation_texture_format;
    image_view_create_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    image_view_create_info.subresourceRange.baseMipLevel = 0;
    image_view_create_info.subresourceRange.levelCount = 1;
    image_view_create_info.subresourceRange.baseArrayLayer = 0;
    image_view_create_info.subresourceRange.layerCount = 1;

    for (Vulkan_texture& accum_image : m_accum_images)
    {
        image_view_create_info.image = accum_image.image;

        VK_CHECK(vkCreateImageView(
            m_device, &image_view_create_info, nullptr, &accum_image.image_view));
    }
}
VkShaderModule Df_vulkan_app::create_path_trace_shader_module()
{
    std::string df_glsl_source = m_target_code->get_code();

    std::string path_trace_path
        = mi::examples::mdl::find_resource_file(MDL_EXAMPLE_RELATIVE_DIRECTORY, "path_trace.comp");
    if (path_trace_path.empty()) {
        std::cerr << "Failed to find shader file path_trace.comp" << std::endl;
        terminate();
    }
    std::string path_trace_shader_source
        = mi::examples::io::read_text_file(path_trace_path);

    std::vector<std::string> defines;
    defines.push_back("LOCAL_SIZE_X=" + std::to_string(g_local_size_x));
    defines.push_back("LOCAL_SIZE_Y=" + std::to_string(g_local_size_y));
    defines.push_back("MAX_SSS_STEPS=" + std::to_string(m_options.max_sss_steps));
    if (m_options.enable_auxiliary_output)
        defines.push_back("ENABLE_AUXILIARY");
    if (m_options.enable_derivatives)
        defines.push_back("ENABLE_DERIVATIVES");

    defines.push_back("BINDING_RENDER_PARAMS=" + std::to_string(g_binding_render_params));
    defines.push_back("BINDING_ENV_MAP=" + std::to_string(g_binding_environment_map));
    defines.push_back("BINDING_ENV_MAP_SAMPLING_DATA=" + std::to_string(g_binding_environment_sampling_data));
    defines.push_back("BINDING_BEAUTY_BUFFER=" + std::to_string(g_binding_beauty_buffer));
    defines.push_back("BINDING_AUX_ALBEDO_DIFFUSE_BUFFER=" + std::to_string(g_binding_aux_albedo_diffuse_buffer));
    defines.push_back("BINDING_AUX_ALBEDO_GLOSSY_BUFFER=" + std::to_string(g_binding_aux_albedo_glossy_buffer));
    defines.push_back("BINDING_AUX_NORMAL_BUFFER=" + std::to_string(g_binding_aux_normal_buffer));
    defines.push_back("BINDING_AUX_ROUGHNESS_BUFFER=" + std::to_string(g_binding_aux_roughness_buffer));

    defines.push_back("MDL_SET_MATERIAL_TEXTURES_2D=" + std::to_string(g_set_material_textures));
    defines.push_back("MDL_SET_MATERIAL_TEXTURES_3D=" + std::to_string(g_set_material_textures));
    defines.push_back("MDL_SET_MATERIAL_ARGUMENT_BLOCK=" + std::to_string(g_set_argument_block_buffer));
    defines.push_back("MDL_SET_MATERIAL_RO_DATA_SEGMENT=" + std::to_string(g_set_ro_data_buffer));
    defines.push_back("MDL_SET_MBSDF_DATA=" + std::to_string(g_set_mbsdf_data));
    defines.push_back("MDL_SET_LIGHTPROFILE_DATA=" + std::to_string(g_set_lightprofile_data));
    defines.push_back("MDL_BINDING_MATERIAL_TEXTURES_2D=" + std::to_string(g_binding_material_textures_2d));
    defines.push_back("MDL_BINDING_MATERIAL_TEXTURES_3D=" + std::to_string(g_binding_material_textures_3d));
    defines.push_back("MDL_BINDING_MATERIAL_ARGUMENT_BLOCK=" + std::to_string(g_binding_argument_block_buffer));
    defines.push_back("MDL_BINDING_MATERIAL_RO_DATA_SEGMENT=" + std::to_string(g_binding_ro_data_buffer));
    defines.push_back("MDL_BINDING_MBSDF_PART_DATA=" + std::to_string(g_binding_mbsdf_part_data));
    defines.push_back("MDL_BINDING_MBSDF_EVAL_DATA=" + std::to_string(g_binding_mbsdf_eval_data));
    defines.push_back("MDL_BINDING_MBSDF_SAMPLE_DATA=" + std::to_string(g_binding_mbsdf_sample_data));
    defines.push_back("MDL_BINDING_MBSDF_ALBEDO_DATA=" + std::to_string(g_binding_mbsdf_albedo_data));
    defines.push_back("MDL_BINDING_LIGHTPROFILE_DATA=" + std::to_string(g_binding_lightprofile_data));
    defines.push_back("MDL_BINDING_LIGHTPROFILE_EVAL_DATA=" + std::to_string(g_binding_lightprofile_eval_data));
    defines.push_back("MDL_BINDING_LIGHTPROFILE_SAMPLE_DATA=" + std::to_string(g_binding_lightprofile_sample_data));
    defines.push_back("MDL_NUM_MBSDFS=" + std::to_string(m_mbsdfs.size()));
    defines.push_back("MDL_NUM_LIGHTPROFILES=" + std::to_string(m_lightprofiles.size()));

    if (m_options.tex_results_cache_size > 0)
        defines.push_back("NUM_TEX_RESULTS=" + std::to_string(m_options.tex_results_cache_size));

    if (m_options.enable_ro_segment)
        defines.push_back("USE_RO_DATA_SEGMENT");

    if (m_options.enable_spectral)
    {
        defines.push_back("MDL_SPECTRAL_RENDERING");
        defines.push_back("MDL_DF_SPECTRAL_SAMPLES=" MI_BASE_STRINGIZE(MDL_DF_SPECTRAL_SAMPLES));
    }

    // Check if functions for backface were generated
    for (mi::Size i = 0; i < m_target_code->get_callable_function_count(); i++)
    {
        const char* fname = m_target_code->get_callable_function(i);

        if (std::strcmp(fname, "mdl_backface_bsdf_sample") == 0)
            defines.push_back("MDL_HAS_BACKFACE_BSDF");
        else if (std::strcmp(fname, "mdl_backface_edf_sample") == 0)
            defines.push_back("MDL_HAS_BACKFACE_EDF");
        else if (std::strcmp(fname, "mdl_backface_emission_intensity") == 0)
            defines.push_back("MDL_HAS_BACKFACE_EMISSION_INTENSITY");
        else if (std::strcmp(fname, "mdl_volume_scattering_coefficient") == 0)
            defines.push_back("MDL_HAS_VOLUME_SCATTERING");
        else if (std::strcmp(fname, "mdl_volume_scattering_directional_bias") == 0)
            defines.push_back("MDL_HAS_VOLUME_SCATTERING_DIRECTIONAL_BIAS");
        else if (std::strcmp(fname, "mdl_volume_absorption_coefficient") == 0)
            defines.push_back("MDL_HAS_VOLUME_ABSORPTION");
    }

    auto t0 = std::chrono::steady_clock::now();
    VkShaderModule shader_module = mi::examples::vk::create_shader_module_from_sources(
        m_device, { df_glsl_source, path_trace_shader_source }, MDL_EXAMPLE_RELATIVE_DIRECTORY,
        EShLangCompute, defines, m_options.enable_shader_optimization);
    auto t1 = std::chrono::steady_clock::now();
    if (!m_path_trace_pipeline) // Print only the first time
        std::cout << "Compile GLSL to SPIR-V: " << std::chrono::duration<float>(t1 - t0).count() << "s\n";

    return shader_module;
}

// Creates the descriptors set layout which is used to create the
// pipeline layout. Here the number of material resources is declared.
void Df_vulkan_app::create_descriptor_set_layouts()
{
    {
        auto make_binding = [](uint32_t binding, VkDescriptorType type, uint32_t count)
        {
            VkDescriptorSetLayoutBinding layout_binding = {};
            layout_binding.binding = binding;
            layout_binding.descriptorType = type;
            layout_binding.descriptorCount = count;
            layout_binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
            return layout_binding;
        };

        std::vector<VkDescriptorSetLayoutBinding> bindings;
        bindings.push_back(make_binding(g_binding_render_params, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1));
        bindings.push_back(make_binding(g_binding_environment_map, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1));
        bindings.push_back(make_binding(g_binding_environment_sampling_data, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1));
        const size_t binding_textures_start_index = bindings.size();
        bindings.push_back(make_binding(g_binding_material_textures_2d, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, g_max_num_textures));
        bindings.push_back(make_binding(g_binding_material_textures_3d, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, g_max_num_textures));
        bindings.push_back(make_binding(g_binding_beauty_buffer, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1));
        if (m_options.enable_auxiliary_output)
        {
            bindings.push_back(make_binding(g_binding_aux_albedo_diffuse_buffer, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1));
            bindings.push_back(make_binding(g_binding_aux_albedo_glossy_buffer, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1));
            bindings.push_back(make_binding(g_binding_aux_normal_buffer, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1));
            bindings.push_back(make_binding(g_binding_aux_roughness_buffer, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1));
        }
        bindings.push_back(make_binding(g_binding_ro_data_buffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1));
        bindings.push_back(make_binding(g_binding_argument_block_buffer, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1));

        const size_t binding_mbsdf_start_index = bindings.size();
        bindings.push_back(make_binding(g_binding_mbsdf_part_data, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1));
        bindings.push_back(make_binding(g_binding_mbsdf_eval_data, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, g_max_num_mbsdf_parts));
        bindings.push_back(make_binding(g_binding_mbsdf_sample_data, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, g_max_num_mbsdf_parts));
        bindings.push_back(make_binding(g_binding_mbsdf_albedo_data, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, g_max_num_mbsdf_parts));

        const size_t binding_lightprofile_start_index = bindings.size();
        bindings.push_back(make_binding(g_binding_lightprofile_data, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1));
        bindings.push_back(make_binding(g_binding_lightprofile_eval_data, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, g_max_num_lightprofiles));
        bindings.push_back(make_binding(g_binding_lightprofile_sample_data, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, g_max_num_lightprofiles));

        VkDescriptorSetLayoutCreateInfo descriptor_set_layout_create_info = {};
        descriptor_set_layout_create_info.sType
            = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        descriptor_set_layout_create_info.bindingCount = static_cast<uint32_t>(bindings.size());
        descriptor_set_layout_create_info.pBindings = bindings.data();

        // Resource bindings can contain unused descriptors: MDL textures share one index
        // range across separate GLSL arrays for 2D and 3D textures, and measured BSDF
        // and light-profile arrays may be only partially populated. Their metadata buffers
        // can also be omitted when the material uses no resources of that kind.
        // PARTIALLY_BOUND allows descriptors that are not dynamically used by the shader
        // to remain unpopulated. See create_descriptor_pool_and_sets() for population.
        std::vector<VkDescriptorBindingFlags> binding_flags(bindings.size(), 0);
        binding_flags[binding_textures_start_index]     = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT_EXT; // g_binding_material_textures_2d
        binding_flags[binding_textures_start_index + 1] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT_EXT; // g_binding_material_textures_3d
        binding_flags[binding_mbsdf_start_index]        = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT_EXT; // g_binding_mbsdf_part_data
        binding_flags[binding_mbsdf_start_index + 1]    = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT_EXT; // g_binding_mbsdf_eval_data
        binding_flags[binding_mbsdf_start_index + 2]    = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT_EXT; // g_binding_mbsdf_sample_data
        binding_flags[binding_mbsdf_start_index + 3]    = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT_EXT; // g_binding_mbsdf_albedo_data
        binding_flags[binding_lightprofile_start_index]     = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT_EXT; // g_binding_lightprofile_data
        binding_flags[binding_lightprofile_start_index + 1] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT_EXT; // g_binding_lightprofile_eval_data
        binding_flags[binding_lightprofile_start_index + 2] = VK_DESCRIPTOR_BINDING_PARTIALLY_BOUND_BIT_EXT; // g_binding_lightprofile_sample_data

        VkDescriptorSetLayoutBindingFlagsCreateInfoEXT descriptor_set_layout_binding_flags = {};
        descriptor_set_layout_binding_flags.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO_EXT;
        descriptor_set_layout_binding_flags.bindingCount = static_cast<uint32_t>(bindings.size());
        descriptor_set_layout_binding_flags.pBindingFlags = binding_flags.data();
        descriptor_set_layout_create_info.pNext = &descriptor_set_layout_binding_flags;

        VK_CHECK(vkCreateDescriptorSetLayout(
            m_device, &descriptor_set_layout_create_info, nullptr, &m_path_trace_descriptor_set_layout));
    }

    {
        VkDescriptorSetLayoutBinding layout_bindings[ACCUM_IMAGE_COUNT];
        for (uint32_t i = 0; i < ACCUM_IMAGE_COUNT; i++)
        {
            layout_bindings[i].binding = i;
            layout_bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
            layout_bindings[i].descriptorCount = 1;
            layout_bindings[i].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            layout_bindings[i].pImmutableSamplers = nullptr;
        }

        VkDescriptorSetLayoutCreateInfo descriptor_set_layout_create_info = {};
        descriptor_set_layout_create_info.sType
            = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        descriptor_set_layout_create_info.bindingCount = std::size(layout_bindings);
        descriptor_set_layout_create_info.pBindings = layout_bindings;

        VK_CHECK(vkCreateDescriptorSetLayout(
            m_device, &descriptor_set_layout_create_info, nullptr, &m_display_descriptor_set_layout));
    }
}

void Df_vulkan_app::create_pipeline_layouts()
{
    { // Path trace compute pipeline layout
        VkPipelineLayoutCreateInfo pipeline_layout_create_info = {};
        pipeline_layout_create_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipeline_layout_create_info.setLayoutCount = 1;
        pipeline_layout_create_info.pSetLayouts = &m_path_trace_descriptor_set_layout;
        pipeline_layout_create_info.pushConstantRangeCount = 0;
        pipeline_layout_create_info.pPushConstantRanges = nullptr;

        VK_CHECK(vkCreatePipelineLayout(
            m_device, &pipeline_layout_create_info, nullptr, &m_path_trace_pipeline_layout));
    }

    { // Display graphics pipeline layout
        VkPushConstantRange push_constant_range;
        push_constant_range.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
        push_constant_range.offset = 0;
        push_constant_range.size = sizeof(uint32_t);

        VkPipelineLayoutCreateInfo pipeline_layout_create_info = {};
        pipeline_layout_create_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pipeline_layout_create_info.setLayoutCount = 1;
        pipeline_layout_create_info.pSetLayouts = &m_display_descriptor_set_layout;
        pipeline_layout_create_info.pushConstantRangeCount = 1;
        pipeline_layout_create_info.pPushConstantRanges = &push_constant_range;

        VK_CHECK(vkCreatePipelineLayout(
            m_device, &pipeline_layout_create_info, nullptr, &m_display_pipeline_layout));
    }
}

void Df_vulkan_app::create_pipelines()
{
    { // Create path trace compute pipeline
        VkShaderModule path_trace_compute_shader = create_path_trace_shader_module();

        VkPipelineShaderStageCreateInfo compute_shader_stage = {};
        compute_shader_stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        compute_shader_stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        compute_shader_stage.module = path_trace_compute_shader;
        compute_shader_stage.pName = "main";

        VkComputePipelineCreateInfo pipeline_create_info = {};
        pipeline_create_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        pipeline_create_info.stage = compute_shader_stage;
        pipeline_create_info.layout = m_path_trace_pipeline_layout;

        vkCreateComputePipelines(
            m_device, nullptr, 1, &pipeline_create_info, nullptr, &m_path_trace_pipeline);

        vkDestroyShaderModule(m_device, path_trace_compute_shader, nullptr);
    }

    { // Create display graphics pipeline
        std::vector<std::string> defines;
        if (m_options.enable_auxiliary_output)
            defines.push_back("ENABLE_AUXILIARY");

        VkShaderModule fullscreen_triangle_vertex_shader
            = mi::examples::vk::create_shader_module_from_file(
                m_device, MDL_EXAMPLE_RELATIVE_DIRECTORY, "display.vert", EShLangVertex, defines, m_options.enable_shader_optimization);
        VkShaderModule display_fragment_shader
            = mi::examples::vk::create_shader_module_from_file(
                m_device, MDL_EXAMPLE_RELATIVE_DIRECTORY, "display.frag", EShLangFragment, defines, m_options.enable_shader_optimization);

        m_display_pipeline = mi::examples::vk::create_fullscreen_triangle_graphics_pipeline(
            m_device, m_display_pipeline_layout, fullscreen_triangle_vertex_shader,
            display_fragment_shader, m_main_render_pass, 0, m_image_width, m_image_height, false);

        vkDestroyShaderModule(m_device, fullscreen_triangle_vertex_shader, nullptr);
        vkDestroyShaderModule(m_device, display_fragment_shader, nullptr);
    }
}

void Df_vulkan_app::create_render_params_buffers()
{
    m_render_params_buffers.resize(m_image_count);

    for (uint32_t i = 0; i < m_image_count; i++)
    {
        VkBufferCreateInfo create_info = {};
        create_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        create_info.size = sizeof(Render_params);
        create_info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
        create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VK_CHECK(vkCreateBuffer(
            m_device, &create_info, nullptr, &m_render_params_buffers[i].buffer));

        m_render_params_buffers[i].device_memory = mi::examples::vk::allocate_and_bind_buffer_memory(
            m_device, m_physical_device, m_render_params_buffers[i].buffer,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);

        VK_CHECK(vkMapMemory(m_device, m_render_params_buffers[i].device_memory,
            0, sizeof(Render_params), 0, &m_render_params_buffers[i].mapped_data));
    }
}

void Df_vulkan_app::create_environment_map()
{
    // Load environment texture
    mi::base::Handle<mi::neuraylib::IImage> image(
        m_transaction->create<mi::neuraylib::IImage>("Image"));
    check_success(image->reset_file(m_options.hdr_file.c_str()) == 0);

    mi::base::Handle<const mi::neuraylib::ICanvas> canvas(image->get_canvas(0, 0, 0));
    const mi::Uint32 res_x = canvas->get_resolution_x();
    const mi::Uint32 res_y = canvas->get_resolution_y();

    // The environment map is a DB image rather than a DB texture, so the source
    // color space is the one the image file reader tagged the canvas with.
    check_success(mi::examples::color_space::convert_to_operating_color_space(
        m_image_api.get(), "Color", canvas, m_options.hdr_file.c_str()) == 0);

    // Create the Vulkan texture
    VkImageCreateInfo image_create_info = {};
    image_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_create_info.imageType = VK_IMAGE_TYPE_2D;
    image_create_info.format = VK_FORMAT_R32G32B32A32_SFLOAT;
    image_create_info.extent = { res_x, res_y, 1 };
    image_create_info.mipLevels = 1;
    image_create_info.arrayLayers = 1;
    image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_create_info.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    image_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VK_CHECK(vkCreateImage(m_device, &image_create_info, nullptr, &m_environment_map.image));

    m_environment_map.device_memory = mi::examples::vk::allocate_and_bind_image_memory(
        m_device, m_physical_device, m_environment_map.image, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

    VkImageViewCreateInfo image_view_create_info = {};
    image_view_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    image_view_create_info.image = m_environment_map.image;
    image_view_create_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    image_view_create_info.format = image_create_info.format;
    image_view_create_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    image_view_create_info.subresourceRange.baseMipLevel = 0;
    image_view_create_info.subresourceRange.levelCount = 1;
    image_view_create_info.subresourceRange.baseArrayLayer = 0;
    image_view_create_info.subresourceRange.layerCount = 1;

    VK_CHECK(vkCreateImageView(
        m_device, &image_view_create_info, nullptr, &m_environment_map.image_view));

    { // Upload image data to the GPU
        size_t staging_buffer_size = res_x * res_y * sizeof(float) * 4; // RGBA32F
        mi::examples::vk::Staging_buffer staging_buffer(m_device, m_physical_device,
            staging_buffer_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT);

        // Memcpy the read-only data into the staging buffer
        mi::base::Handle<const mi::neuraylib::ITile> tile(canvas->get_tile());
        void* mapped_data = staging_buffer.map_memory();
        std::memcpy(mapped_data, tile->get_data(), staging_buffer_size);
        staging_buffer.unmap_memory();

        // Upload the read-only data from the staging buffer into the storage buffer
        mi::examples::vk::Temporary_command_buffer command_buffer(m_device, m_command_pool);
        command_buffer.begin();

        mi::examples::vk::transitionImageLayout(command_buffer.get(),
            /*image=*/           m_environment_map.image,
            /*src_access_mask=*/ 0,
            /*dst_access_mask=*/ VK_ACCESS_TRANSFER_WRITE_BIT,
            /*old_layout=*/      VK_IMAGE_LAYOUT_UNDEFINED,
            /*new_layout=*/      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            /*src_stage_mask=*/  VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
            /*dst_stage_mask=*/  VK_PIPELINE_STAGE_TRANSFER_BIT);

        VkBufferImageCopy copy_region = {};
        copy_region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        copy_region.imageSubresource.layerCount = 1;
        copy_region.imageExtent = { res_x, res_y, 1 };

        vkCmdCopyBufferToImage(
            command_buffer.get(), staging_buffer.get(), m_environment_map.image,
            VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy_region);

        mi::examples::vk::transitionImageLayout(command_buffer.get(),
            /*image=*/           m_environment_map.image,
            /*src_access_mask=*/ VK_ACCESS_TRANSFER_WRITE_BIT,
            /*dst_access_mask=*/ VK_ACCESS_SHADER_READ_BIT,
            /*old_layout=*/      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            /*new_layout=*/      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            /*src_stage_mask=*/  VK_PIPELINE_STAGE_TRANSFER_BIT,
            /*dst_stage_mask=*/  VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

        command_buffer.end_and_submit(m_graphics_queue);
    }

    // Create alias map
    struct Env_accel {
        uint32_t alias;
        float q;
    };

    auto build_alias_map = [](
        const std::vector<float>& data,
        std::vector<Env_accel>& accel) -> float
    {
        // Create qs (normalized)
        float sum = std::accumulate(data.begin(), data.end(), 0.0f);
        uint32_t size = static_cast<uint32_t>(data.size());

        for (uint32_t i = 0; i < size; i++)
            accel[i].q = static_cast<float>(size) * data[i] / sum;

        // Create partition table
        std::vector<uint32_t> partition_table(size);
        uint32_t s = 0;
        uint32_t large = size;
        for (uint32_t i = 0; i < size; i++)
            partition_table[(accel[i].q < 1.0f) ? (s++) : (--large)] = accel[i].alias = i;

        // Create alias map
        for (s = 0; s < large && large < size; ++s)
        {
            uint32_t j = partition_table[s];
            uint32_t k = partition_table[large];
            accel[j].alias = k;
            accel[k].q += accel[j].q - 1.0f;
            large = (accel[k].q < 1.0f) ? (large + 1) : large;
        }

        return sum;
    };

    // Create importance sampling data
    mi::base::Handle<const mi::neuraylib::ITile> tile(canvas->get_tile());
    const float* pixels = static_cast<const float*>(tile->get_data());

    std::vector<Env_accel> env_accel_data(res_x * res_y);
    std::vector<float> importance_data(res_x * res_y);
    float cos_theta0 = 1.0f;
    const float step_phi = static_cast<float>(2.0 * M_PI / res_x);
    const float step_theta = static_cast<float>(M_PI / res_y);
    for (uint32_t y = 0; y < res_y; y++)
    {
        const float theta1 = static_cast<float>(y + 1) * step_theta;
        const float cos_theta1 = std::cos(theta1);
        const float area = (cos_theta0 - cos_theta1) * step_phi;
        cos_theta0 = cos_theta1;

        for (uint32_t x = 0; x < res_x; x++)
        {
            const uint32_t idx = y * res_x + x;
            const uint32_t idx4 = idx * 4;
            const float max_channel
                = std::max(pixels[idx4], std::max(pixels[idx4 + 1], pixels[idx4 + 2]));
            importance_data[idx] = area * max_channel;
        }
    }
    float integral = build_alias_map(importance_data, env_accel_data);
    m_render_params.environment_inv_integral = 1.0f / integral;

    // Create Vulkan buffer for importance sampling data
    m_environment_sampling_data_buffer = create_storage_buffer(m_device, m_physical_device,
        m_graphics_queue, m_command_pool, env_accel_data.data(), env_accel_data.size() * sizeof(Env_accel));

    // Create sampler
    VkSamplerCreateInfo sampler_create_info = {};
    sampler_create_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_create_info.magFilter = VK_FILTER_LINEAR;
    sampler_create_info.minFilter = VK_FILTER_LINEAR;
    sampler_create_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sampler_create_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_create_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_create_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
    sampler_create_info.unnormalizedCoordinates = false;

    VK_CHECK(vkCreateSampler(m_device, &sampler_create_info, nullptr, &m_environment_sampler));
}

// Creates the descriptor pool and set that hold enough space for all
// material resources, and are used during rendering to access the
// the resources.
void Df_vulkan_app::create_descriptor_pool_and_sets()
{
    // Descriptor pools must contain all descriptors declared by every
    // allocated set, including partially-bound array elements.
    const uint32_t path_trace_combined_image_samplers =
        1 +                           // environment map
        2 * g_max_num_textures +       // 2D and 3D textures
        g_max_num_mbsdf_parts +
        g_max_num_lightprofiles;

    const uint32_t path_trace_storage_buffers =
        5 +                           // environment, RO, argument, MBSDF and LP data
        2 * g_max_num_mbsdf_parts +    // MBSDF sampling and albedo data
        g_max_num_lightprofiles;       // light-profile sampling data

    const uint32_t path_trace_storage_images =
        m_options.enable_auxiliary_output ? ACCUM_IMAGE_COUNT : 1;

    const VkDescriptorPoolSize pool_sizes[] = {
        { VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, m_image_count },
        { VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
            m_image_count * path_trace_combined_image_samplers + 1 }, // one extra descriptor for the ImGui font texture
        { VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            m_image_count * path_trace_storage_buffers },
        { VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
            m_image_count * path_trace_storage_images + ACCUM_IMAGE_COUNT }
    };

    VkDescriptorPoolCreateInfo descriptor_pool_create_info = {};
    descriptor_pool_create_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    descriptor_pool_create_info.maxSets = m_image_count + 2; // img_cnt for path_trace + 1 set for display and imgui each
    descriptor_pool_create_info.poolSizeCount = std::size(pool_sizes);
    descriptor_pool_create_info.pPoolSizes = pool_sizes;
    descriptor_pool_create_info.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT; // required for imgui

    VK_CHECK(vkCreateDescriptorPool(
        m_device, &descriptor_pool_create_info, nullptr, &m_descriptor_pool));

    // Allocate descriptor set
    {
        std::vector<VkDescriptorSetLayout> set_layouts(
            m_image_count, m_path_trace_descriptor_set_layout);

        VkDescriptorSetAllocateInfo descriptor_set_alloc_info = {};
        descriptor_set_alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        descriptor_set_alloc_info.descriptorPool = m_descriptor_pool;
        descriptor_set_alloc_info.descriptorSetCount = m_image_count;
        descriptor_set_alloc_info.pSetLayouts = set_layouts.data();

        m_path_trace_descriptor_sets.resize(m_image_count);
        VK_CHECK(vkAllocateDescriptorSets(
            m_device, &descriptor_set_alloc_info, m_path_trace_descriptor_sets.data()));
    }

    {
        VkDescriptorSetAllocateInfo descriptor_set_alloc_info = {};
        descriptor_set_alloc_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        descriptor_set_alloc_info.descriptorPool = m_descriptor_pool;
        descriptor_set_alloc_info.descriptorSetCount = 1;
        descriptor_set_alloc_info.pSetLayouts = &m_display_descriptor_set_layout;

        VK_CHECK(vkAllocateDescriptorSets(
            m_device, &descriptor_set_alloc_info, &m_display_descriptor_set));
    }

    // Populate descriptor sets
    std::vector<VkDescriptorBufferInfo> descriptor_buffer_infos;
    std::vector<VkDescriptorImageInfo> descriptor_image_infos;
    std::vector<VkWriteDescriptorSet> descriptor_writes;

    // Reserve enough space. This is way too much, but sizing them perfectly
    // would make the code less readable.
    //
    // NOTE: descriptor writes below store pointers into these vectors. Those
    // pointers are invalidated if the vector reallocates, so the reserve must
    // be large enough to fit every push that can happen below.
    descriptor_buffer_infos.reserve(1000);
    descriptor_image_infos.reserve(1000);

    for (uint32_t i = 0; i < m_image_count; i++)
    {
        VkWriteDescriptorSet descriptor_write = {};
        descriptor_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptor_write.dstSet = m_path_trace_descriptor_sets[i];

        { // Render params buffer
            VkDescriptorBufferInfo descriptor_buffer_info = {};
            descriptor_buffer_info.buffer = m_render_params_buffers[i].buffer;
            descriptor_buffer_info.range = VK_WHOLE_SIZE;
            descriptor_buffer_infos.push_back(descriptor_buffer_info);

            VkWriteDescriptorSet descriptor_write = {};
            descriptor_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            descriptor_write.dstSet = m_path_trace_descriptor_sets[i];
            descriptor_write.dstBinding = g_binding_render_params;
            descriptor_write.descriptorCount = 1;
            descriptor_write.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            descriptor_write.pBufferInfo = &descriptor_buffer_infos.back();
            descriptor_writes.push_back(descriptor_write);
        }

        { // Environment map
            VkDescriptorImageInfo descriptor_image_info = {};
            descriptor_image_info.sampler = m_environment_sampler;
            descriptor_image_info.imageView = m_environment_map.image_view;
            descriptor_image_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            descriptor_image_infos.push_back(descriptor_image_info);

            VkWriteDescriptorSet descriptor_write = {};
            descriptor_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            descriptor_write.dstSet = m_path_trace_descriptor_sets[i];
            descriptor_write.dstBinding = g_binding_environment_map;
            descriptor_write.descriptorCount = 1;
            descriptor_write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
            descriptor_write.pImageInfo = &descriptor_image_infos.back();
            descriptor_writes.push_back(descriptor_write);
        }

        { // Environment map sampling data
            VkDescriptorBufferInfo descriptor_buffer_info = {};
            descriptor_buffer_info.buffer = m_environment_sampling_data_buffer.buffer;
            descriptor_buffer_info.range = VK_WHOLE_SIZE;
            descriptor_buffer_infos.push_back(descriptor_buffer_info);

            VkWriteDescriptorSet descriptor_write = {};
            descriptor_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            descriptor_write.dstSet = m_path_trace_descriptor_sets[i];
            descriptor_write.dstBinding = g_binding_environment_sampling_data;
            descriptor_write.descriptorCount = 1;
            descriptor_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            descriptor_write.pBufferInfo = &descriptor_buffer_infos.back();
            descriptor_writes.push_back(descriptor_write);
        }

        // Material textures
        //
        // We rely on the partially bound bit when creating the descriptor set layout,
        // so we can leave holes in the descriptor sets (or leave them empty).
        // For each MDL texture index only one of the GLSL texture arrays is populated.
        size_t texture_2d_index = 0;
        size_t texture_3d_index = 0;

        for (mi::Size tex = 1; tex < m_target_code->get_texture_count(); tex++)
        {
            VkDescriptorImageInfo descriptor_image_info = {};
            descriptor_image_info.sampler = m_linear_sampler;
            descriptor_image_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

            VkWriteDescriptorSet descriptor_write = {};
            descriptor_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            descriptor_write.dstSet = m_path_trace_descriptor_sets[i];
            descriptor_write.dstArrayElement = static_cast<uint32_t>(tex - 1);
            descriptor_write.descriptorCount = 1;
            descriptor_write.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;

            mi::neuraylib::ITarget_code::Texture_shape shape
                = m_target_code->get_texture_shape(tex);
            if (shape == mi::neuraylib::ITarget_code::Texture_shape_2d)
            {
                if (m_options.enable_derivatives)
                    descriptor_image_info.sampler = m_derivative_sampler;
                descriptor_image_info.imageView = m_material_textures_2d[texture_2d_index++].image_view;
                descriptor_image_infos.push_back(descriptor_image_info);

                descriptor_write.dstBinding = g_binding_material_textures_2d;
                descriptor_write.pImageInfo = &descriptor_image_infos.back();
                descriptor_writes.push_back(descriptor_write);
            }
            else if (shape == mi::neuraylib::ITarget_code::Texture_shape_3d
                || shape == mi::neuraylib::ITarget_code::Texture_shape_bsdf_data)
            {
                descriptor_image_info.imageView = m_material_textures_3d[texture_3d_index++].image_view;
                descriptor_image_infos.push_back(descriptor_image_info);

                descriptor_write.dstBinding = g_binding_material_textures_3d;
                descriptor_write.pImageInfo = &descriptor_image_infos.back();
                descriptor_writes.push_back(descriptor_write);
            }
        }

        // Read-only data buffer
        if (m_ro_data_buffer.buffer)
        {
            VkDescriptorBufferInfo descriptor_buffer_info = {};
            descriptor_buffer_info.buffer = m_ro_data_buffer.buffer;
            descriptor_buffer_info.range = VK_WHOLE_SIZE;
            descriptor_buffer_infos.push_back(descriptor_buffer_info);

            VkWriteDescriptorSet descriptor_write = {};
            descriptor_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            descriptor_write.dstSet = m_path_trace_descriptor_sets[i];
            descriptor_write.dstBinding = g_binding_ro_data_buffer;
            descriptor_write.descriptorCount = 1;
            descriptor_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            descriptor_write.pBufferInfo = &descriptor_buffer_infos.back();
            descriptor_writes.push_back(descriptor_write);
        }

        // Material argument block buffer
        if (m_argument_block_buffer.buffer)
        {
            VkDescriptorBufferInfo descriptor_buffer_info = {};
            descriptor_buffer_info.buffer = m_argument_block_buffer.buffer;
            descriptor_buffer_info.range = VK_WHOLE_SIZE;
            descriptor_buffer_infos.push_back(descriptor_buffer_info);

            VkWriteDescriptorSet descriptor_write = {};
            descriptor_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            descriptor_write.dstSet = m_path_trace_descriptor_sets[i];
            descriptor_write.dstBinding = g_binding_argument_block_buffer;
            descriptor_write.descriptorCount = 1;
            descriptor_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            descriptor_write.pBufferInfo = &descriptor_buffer_infos.back();
            descriptor_writes.push_back(descriptor_write);
        }

        // Measured BSDF resources. Indexed by slot = 2*(bm_idx - 1) + part on the GLSL side.
        // Slots whose part has no source data are left unbound (partially-bound flag); the
        // GLSL runtime checks the has_data flag from the metadata SSBO before sampling.
        if (!m_mbsdfs.empty() && m_mbsdf_part_data_buffer.buffer)
        {
            VkDescriptorBufferInfo part_data_buffer_info = {};
            part_data_buffer_info.buffer = m_mbsdf_part_data_buffer.buffer;
            part_data_buffer_info.range = VK_WHOLE_SIZE;
            descriptor_buffer_infos.push_back(part_data_buffer_info);

            VkWriteDescriptorSet part_data_write = {};
            part_data_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            part_data_write.dstSet = m_path_trace_descriptor_sets[i];
            part_data_write.dstBinding = g_binding_mbsdf_part_data;
            part_data_write.descriptorCount = 1;
            part_data_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            part_data_write.pBufferInfo = &descriptor_buffer_infos.back();
            descriptor_writes.push_back(part_data_write);

            for (size_t mb = 0; mb < m_mbsdfs.size(); ++mb)
            {
                const Mbsdf& mbsdf = m_mbsdfs[mb];
                for (uint32_t part = 0; part < 2; ++part)
                {
                    if (mbsdf.part_data[part].has_data == 0)
                        continue;

                    const uint32_t slot = static_cast<uint32_t>(2 * mb + part);

                    // Eval volume (3D sampled image)
                    {
                        VkDescriptorImageInfo image_info = {};
                        image_info.sampler = m_mbsdf_sampler;
                        image_info.imageView = mbsdf.eval_data[part].image_view;
                        image_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        descriptor_image_infos.push_back(image_info);

                        VkWriteDescriptorSet w = {};
                        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        w.dstSet = m_path_trace_descriptor_sets[i];
                        w.dstBinding = g_binding_mbsdf_eval_data;
                        w.dstArrayElement = slot;
                        w.descriptorCount = 1;
                        w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                        w.pImageInfo = &descriptor_image_infos.back();
                        descriptor_writes.push_back(w);
                    }

                    // CDF SSBO
                    {
                        VkDescriptorBufferInfo bi = {};
                        bi.buffer = mbsdf.sample_data_buffer[part].buffer;
                        bi.range = VK_WHOLE_SIZE;
                        descriptor_buffer_infos.push_back(bi);

                        VkWriteDescriptorSet w = {};
                        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        w.dstSet = m_path_trace_descriptor_sets[i];
                        w.dstBinding = g_binding_mbsdf_sample_data;
                        w.dstArrayElement = slot;
                        w.descriptorCount = 1;
                        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        w.pBufferInfo = &descriptor_buffer_infos.back();
                        descriptor_writes.push_back(w);
                    }

                    // Albedo SSBO
                    {
                        VkDescriptorBufferInfo bi = {};
                        bi.buffer = mbsdf.albedo_data_buffer[part].buffer;
                        bi.range = VK_WHOLE_SIZE;
                        descriptor_buffer_infos.push_back(bi);

                        VkWriteDescriptorSet w = {};
                        w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                        w.dstSet = m_path_trace_descriptor_sets[i];
                        w.dstBinding = g_binding_mbsdf_albedo_data;
                        w.dstArrayElement = slot;
                        w.descriptorCount = 1;
                        w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        w.pBufferInfo = &descriptor_buffer_infos.back();
                        descriptor_writes.push_back(w);
                    }
                }
            }
        }

        // Light profile resources. Indexed by slot = lp_idx - 1 on the GLSL side.
        // Profiles that failed to load leave has_data = false and are left unbound
        // (partially-bound flag); the GLSL runtime checks lp_idx != 0 before sampling.
        if (!m_lightprofiles.empty() && m_lightprofile_data_buffer.buffer)
        {
            VkDescriptorBufferInfo lp_data_buffer_info = {};
            lp_data_buffer_info.buffer = m_lightprofile_data_buffer.buffer;
            lp_data_buffer_info.range = VK_WHOLE_SIZE;
            descriptor_buffer_infos.push_back(lp_data_buffer_info);

            VkWriteDescriptorSet lp_data_write = {};
            lp_data_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            lp_data_write.dstSet = m_path_trace_descriptor_sets[i];
            lp_data_write.dstBinding = g_binding_lightprofile_data;
            lp_data_write.descriptorCount = 1;
            lp_data_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            lp_data_write.pBufferInfo = &descriptor_buffer_infos.back();
            descriptor_writes.push_back(lp_data_write);

            for (size_t lp = 0; lp < m_lightprofiles.size(); ++lp)
            {
                const Lightprofile& lightprofile = m_lightprofiles[lp];
                if (!lightprofile.has_data)
                    continue;

                const uint32_t slot = static_cast<uint32_t>(lp);

                // Eval texture (2D sampled image)
                {
                    VkDescriptorImageInfo image_info = {};
                    image_info.sampler = m_lightprofile_sampler;
                    image_info.imageView = lightprofile.eval_data.image_view;
                    image_info.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    descriptor_image_infos.push_back(image_info);

                    VkWriteDescriptorSet w = {};
                    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    w.dstSet = m_path_trace_descriptor_sets[i];
                    w.dstBinding = g_binding_lightprofile_eval_data;
                    w.dstArrayElement = slot;
                    w.descriptorCount = 1;
                    w.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                    w.pImageInfo = &descriptor_image_infos.back();
                    descriptor_writes.push_back(w);
                }

                // CDF SSBO
                {
                    VkDescriptorBufferInfo bi = {};
                    bi.buffer = lightprofile.sample_data_buffer.buffer;
                    bi.range = VK_WHOLE_SIZE;
                    descriptor_buffer_infos.push_back(bi);

                    VkWriteDescriptorSet w = {};
                    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
                    w.dstSet = m_path_trace_descriptor_sets[i];
                    w.dstBinding = g_binding_lightprofile_sample_data;
                    w.dstArrayElement = slot;
                    w.descriptorCount = 1;
                    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                    w.pBufferInfo = &descriptor_buffer_infos.back();
                    descriptor_writes.push_back(w);
                }
            }
        }
    }

    vkUpdateDescriptorSets(
        m_device, static_cast<uint32_t>(descriptor_writes.size()),
        descriptor_writes.data(), 0, nullptr);

    update_accumulation_image_descriptors();
}

void Df_vulkan_app::create_query_pool()
{
    VkQueryPoolCreateInfo query_pool_create_info = {};
    query_pool_create_info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    query_pool_create_info.queryType = VK_QUERY_TYPE_TIMESTAMP;
    query_pool_create_info.queryCount = m_image_count * 2;

    VK_CHECK(vkCreateQueryPool(m_device, &query_pool_create_info, nullptr, &m_query_pool));

    mi::examples::vk::Temporary_command_buffer command_buffer(m_device, m_command_pool);
    command_buffer.begin();
    vkCmdResetQueryPool(command_buffer.get(), m_query_pool, 0, query_pool_create_info.queryCount);
    command_buffer.end_and_submit(m_graphics_queue);
}

void Df_vulkan_app::update_accumulation_image_descriptors()
{
    std::vector<VkWriteDescriptorSet> descriptor_writes;

    size_t accum_image_count = m_options.enable_auxiliary_output ? ACCUM_IMAGE_COUNT : 1;

    std::vector<VkDescriptorImageInfo> descriptor_image_infos;
    descriptor_image_infos.reserve(m_image_count * accum_image_count + accum_image_count);

    const uint32_t accum_image_bindings[] = {
        g_binding_beauty_buffer,
        g_binding_aux_albedo_diffuse_buffer,
        g_binding_aux_albedo_glossy_buffer,
        g_binding_aux_normal_buffer,
        g_binding_aux_roughness_buffer
    };

    for (uint32_t i = 0; i < m_image_count; i++)
    {
        VkDescriptorImageInfo descriptor_image_info = {};
        descriptor_image_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

        VkWriteDescriptorSet descriptor_write = {};
        descriptor_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        descriptor_write.dstSet = m_path_trace_descriptor_sets[i];
        descriptor_write.descriptorCount = 1;
        descriptor_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

        for (size_t j = 0; j < accum_image_count; j++)
        {
            descriptor_image_info.imageView = m_accum_images[j].image_view;
            descriptor_image_infos.push_back(descriptor_image_info);

            descriptor_write.dstBinding = accum_image_bindings[j];
            descriptor_write.pImageInfo = &descriptor_image_infos.back();
            descriptor_writes.push_back(descriptor_write);
        }
    }

    VkDescriptorImageInfo descriptor_info = {};
    descriptor_info.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    VkWriteDescriptorSet descriptor_write = {};
    descriptor_write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    descriptor_write.dstSet = m_display_descriptor_set;
    descriptor_write.dstArrayElement = 0;
    descriptor_write.descriptorCount = 1;
    descriptor_write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;

    for (uint32_t i = 0; i < accum_image_count; i++)
    {
        descriptor_info.imageView = m_accum_images[i].image_view;
        descriptor_image_infos.push_back(descriptor_info);

        descriptor_write.dstBinding = i;
        descriptor_write.pImageInfo = &descriptor_image_infos.back();
        descriptor_writes.push_back(descriptor_write);
    }

    vkUpdateDescriptorSets(
        m_device, static_cast<uint32_t>(descriptor_writes.size()),
        descriptor_writes.data(), 0, nullptr);
}

void Df_vulkan_app::write_accum_images_to_files()
{
    auto export_pixels_rgba32f = [&](const std::vector<uint8_t>& pixels, const std::string& filename)
    {
        mi::base::Handle<mi::neuraylib::ICanvas> canvas(
            m_image_api->create_canvas("Color", m_image_width, m_image_height));
        mi::base::Handle<mi::neuraylib::ITile> tile(canvas->get_tile());
        std::memcpy(tile->get_data(), pixels.data(), pixels.size());
        canvas = m_image_api->convert_pixel_type(canvas.get(), "Rgb_fp");
        // Let the exporter pick the color space matching the exported pixel type
        mi::base::Handle option_force_default_color_space(m_factory->create<mi::IBoolean>());
        option_force_default_color_space->set_value(true);
        mi::base::Handle export_options(m_factory->create<mi::IMap>("Map<Interface>"));
        export_options->insert(
            "force_default_color_space", option_force_default_color_space.get());
        m_mdl_impexp_api->export_canvas(filename.c_str(), canvas.get(), export_options.get());
    };

    uint32_t image_bpp = mi::examples::vk::get_image_format_bpp(g_accumulation_texture_format);

    std::vector<uint8_t> image_pixels[ACCUM_IMAGE_COUNT];
    size_t accum_image_count = m_options.enable_auxiliary_output ? ACCUM_IMAGE_COUNT : 1;
    for (uint32_t i = 0; i < accum_image_count; i++)
    {
        image_pixels[i] = mi::examples::vk::copy_image_to_buffer(
            m_device, m_physical_device, m_command_pool, m_graphics_queue,
            m_accum_images[i].image, m_image_width, m_image_height, image_bpp,
            VK_IMAGE_LAYOUT_GENERAL, false);
    }

    std::vector<uint8_t> albedo_pixels;
    if (m_options.enable_auxiliary_output)
    {
        albedo_pixels.resize(m_image_width * m_image_height * image_bpp);
        float* albedo_ptr = reinterpret_cast<float*>(albedo_pixels.data());
        float* albedo_diffuse_ptr = reinterpret_cast<float*>(image_pixels[ACCUM_IMAGE_AUX_ALBEDO_DIFFUSE].data());
        float* albedo_glossy_ptr = reinterpret_cast<float*>(image_pixels[ACCUM_IMAGE_AUX_ALBEDO_GLOSSY].data());
        for (size_t i = 0; i < albedo_pixels.size() / sizeof(float); i++)
            albedo_ptr[i] = albedo_diffuse_ptr[i] + albedo_glossy_ptr[i];
    }

    std::string filename_base = m_options.output_file;
    std::string filename_ext;

    size_t dot_pos = m_options.output_file.rfind('.');
    if (dot_pos != std::string::npos)
    {
        filename_base = m_options.output_file.substr(0, dot_pos);
        filename_ext = m_options.output_file.substr(dot_pos);
    }

    export_pixels_rgba32f(image_pixels[ACCUM_IMAGE_BEAUTY], filename_base + filename_ext);
    if (m_options.enable_auxiliary_output)
    {
        export_pixels_rgba32f(albedo_pixels, filename_base + "_albedo" + filename_ext);
        export_pixels_rgba32f(image_pixels[ACCUM_IMAGE_AUX_ALBEDO_DIFFUSE], filename_base + "_albedo_diffuse" + filename_ext);
        export_pixels_rgba32f(image_pixels[ACCUM_IMAGE_AUX_ALBEDO_GLOSSY], filename_base + "_albedo_glossy" + filename_ext);
        export_pixels_rgba32f(image_pixels[ACCUM_IMAGE_AUX_NORMAL], filename_base + "_normal" + filename_ext);
        export_pixels_rgba32f(image_pixels[ACCUM_IMAGE_AUX_ROUGHNESS], filename_base + "_roughness" + filename_ext);
    }
}


//------------------------------------------------------------------------------
// MDL material compilation helpers
//------------------------------------------------------------------------------
mi::neuraylib::IFunction_call* create_material_instance(
    mi::neuraylib::IMdl_factory* mdl_factory,
    mi::neuraylib::ITransaction* transaction,
    const std::string& qualified_module_name,
    const std::string& material_simple_name,
    mi::base::Handle<const mi::neuraylib::IAnnotation_list>& material_parameter_annotations)
{
    // Get the database name for the module we loaded and check if
    // the module exists in the database.
    mi::base::Handle<const mi::IString> module_db_name(
        mdl_factory->get_db_definition_name(qualified_module_name.c_str()));
    mi::base::Handle<const mi::neuraylib::IModule> module(
        transaction->access<mi::neuraylib::IModule>(module_db_name->get_c_str()));
    if (!module)
        exit_failure("Failed to access the loaded module.");

    // To access the material in the database we need to know the exact material
    // signature, so we append the arguments to the full name (with module).
    std::string material_db_name
        = std::string(module_db_name->get_c_str()) + "::" + material_simple_name;
    material_db_name = mi::examples::mdl::add_missing_material_signature(
        module.get(), material_db_name.c_str());
    if (material_db_name.empty())
        exit_failure("Failed to find the material %s in the module %s.",
            material_simple_name.c_str(), qualified_module_name.c_str());

    mi::base::Handle<const mi::neuraylib::IFunction_definition> material_definition(
        transaction->access<mi::neuraylib::IFunction_definition>(material_db_name.c_str()));
    if (!material_definition)
        exit_failure("Failed to access material definition '%s'.", material_db_name.c_str());

    // Create material instance
    mi::Sint32 result;
    mi::base::Handle<mi::neuraylib::IFunction_call> material_instance(
        material_definition->create_function_call(nullptr, &result));
    if (result != 0)
        exit_failure("Failed to instantiate material '%s'.", material_db_name.c_str());

    material_parameter_annotations = material_definition->get_parameter_annotations();

    return material_instance.extract();
}

mi::neuraylib::ICompiled_material* compile_material_instance(
    mi::neuraylib::IMdl_factory *mdl_factory,
    mi::neuraylib::ITransaction *transaction,
    mi::neuraylib::IFunction_call* material_instance,
    mi::neuraylib::IMdl_execution_context* context,
    bool class_compilation)
{
    mi::base::Handle<const mi::neuraylib::IMaterial_instance> material_instance2(
        material_instance->get_interface<mi::neuraylib::IMaterial_instance>());

    mi::Uint32 compile_flags = class_compilation
        ? mi::neuraylib::IMaterial_instance::CLASS_COMPILATION
        : mi::neuraylib::IMaterial_instance::DEFAULT_OPTIONS;

    // convert to target type SID_MATERIAL
    mi::base::Handle<mi::neuraylib::IType_factory> tf(
        mdl_factory->create_type_factory(transaction));
    mi::base::Handle<const mi::neuraylib::IType> standard_material_type(
        tf->get_predefined_struct(mi::neuraylib::IType_struct::SID_MATERIAL));
    context->set_option("target_type", standard_material_type.get());

    mi::base::Handle<mi::neuraylib::ICompiled_material> compiled_material(
        material_instance2->create_compiled_material(compile_flags, context));
    check_success(print_messages(context));

    return compiled_material.extract();
}

const mi::neuraylib::ITarget_code* generate_glsl_code(
    mi::neuraylib::ICompiled_material* compiled_material,
    mi::neuraylib::IMdl_backend_api* mdl_backend_api,
    mi::neuraylib::ITransaction* transaction,
    mi::neuraylib::IMdl_execution_context* context,
    const Options& options,
    mi::Size& argument_block_index)
{
    // Add compiled material to link unit
    mi::base::Handle<mi::neuraylib::IMdl_backend> be_glsl(
        mdl_backend_api->get_backend(mi::neuraylib::IMdl_backend_api::MB_GLSL));

    check_success(be_glsl->set_option("glsl_version", "450") == 0);
    check_success(be_glsl->set_option(
        "glsl_include_for_api_types", "mdl_target_code_types.glsl") == 0);
    // Vulkan always places oversized uniforms into an SSBO. The RO-segment path is
    // an alternate buffer mechanism, so skip the uniform-SSBO layout then.
    if (!options.enable_ro_segment)
    {
        check_success(be_glsl->set_option("glsl_place_uniforms_into_ssbo", "on") == 0);
        check_success(be_glsl->set_option("glsl_uniform_ssbo_binding",
            std::to_string(g_binding_ro_data_buffer).c_str()) == 0);
        check_success(be_glsl->set_option("glsl_uniform_ssbo_set",
            std::to_string(g_set_ro_data_buffer).c_str()) == 0);
        check_success(be_glsl->set_option("glsl_max_const_data",
            std::to_string(options.max_const_data).c_str()) == 0);
    }
    if (options.enable_ro_segment)
    {
        check_success(be_glsl->set_option("enable_ro_segment", "on") == 0);
        check_success(be_glsl->set_option("max_const_data",
            std::to_string(options.max_const_data).c_str()) == 0);
    }
    check_success(be_glsl->set_option("num_texture_spaces", "1") == 0);
    check_success(be_glsl->set_option("texture_runtime_with_derivs",
        options.enable_derivatives ? "on" : "off") == 0);
    check_success(be_glsl->set_option("num_texture_results",
        std::to_string(options.tex_results_cache_size).c_str()) == 0);
    check_success(be_glsl->set_option("enable_auxiliary",
        options.enable_auxiliary_output ? "on" : "off") == 0);
    check_success(be_glsl->set_option("df_handle_slot_mode", "none") == 0);
    check_success(be_glsl->set_option("libbsdf_flags_in_bsdf_data",
        options.enable_bsdf_flags ? "on" : "off") == 0);
    if (options.enable_spectral)
        check_success(be_glsl->set_option("libbsdf_enable_spectral", "on") == 0);

    mi::base::Handle<mi::neuraylib::ILink_unit> link_unit(
        be_glsl->create_link_unit(transaction, context));

     // Helper function to check if an expression exists in the compiled material
    auto exists = [&compiled_material](const char* expression_path)
    {
        mi::base::Handle<const mi::neuraylib::IExpression> expr(
            compiled_material->lookup_sub_expression(expression_path));
        return expr.is_valid_interface();
    };

    // Helper function to check if a color function needs to be evaluated.
    // Returns true if the expression value is constant black, otherwise false.
    auto is_constant_black_color = [&compiled_material](const char* expression_path)
    {
        mi::base::Handle<const mi::neuraylib::IExpression> expr(
            compiled_material->lookup_sub_expression(expression_path));
        if (expr->get_kind() != mi::neuraylib::IExpression::EK_CONSTANT)
            return false;

        mi::base::Handle expr_constant(expr->get_interface<mi::neuraylib::IExpression_constant>());
        mi::base::Handle value(expr_constant->get_value<mi::neuraylib::IValue_color>());
        if (!value)
            return false;

        for (mi::Size i = 0; i < value->get_size(); ++i)
        {
            mi::base::Handle<const mi::neuraylib::IValue_float> element(value->get_value(i));
            if (element->get_value() != 0.0f)
                return false;
        }
        return true;
    };

    // Helper function to check if a float function needs to be evaluated.
    // Returns true if the expression value is constant 0.0f, otherwise false.
    auto is_constant_0f = [&compiled_material](const char* expression_path)
    {
        mi::base::Handle<const mi::neuraylib::IExpression> expr(
            compiled_material->lookup_sub_expression(expression_path));
        if (expr->get_kind() != mi::neuraylib::IExpression::EK_CONSTANT)
            return false;

        mi::base::Handle expr_constant(expr->get_interface<mi::neuraylib::IExpression_constant>());
        mi::base::Handle value(expr_constant->get_value<mi::neuraylib::IValue_float>());
        if (!value)
            return false;

        if (value->get_value() != 0.0f)
            return false;
        return true;
    };

    // Specify which functions to generate
    std::vector<mi::neuraylib::Target_function_description> function_descs;
    function_descs.emplace_back("init", "mdl_init");
    function_descs.emplace_back("thin_walled", "mdl_thin_walled");
    function_descs.emplace_back("surface.scattering", "mdl_bsdf");
    function_descs.emplace_back("surface.emission.emission", "mdl_edf");
    function_descs.emplace_back("surface.emission.intensity", "mdl_emission_intensity");
    if (!is_constant_black_color("volume.absorption_coefficient"))
        function_descs.emplace_back(
            "volume.absorption_coefficient", "mdl_volume_absorption_coefficient");
    if (!is_constant_black_color("volume.scattering_coefficient"))
        function_descs.emplace_back(
            "volume.scattering_coefficient", "mdl_volume_scattering_coefficient");
    if (   exists("volume.scattering.directional_bias")
        && !is_constant_0f("volume.scattering.directional_bias"))
        function_descs.emplace_back(
            "volume.scattering.directional_bias", "mdl_volume_scattering_directional_bias");

    // Try to determine if the material is thin walled so we can check
    // if backface functions need to be generated.
    bool is_thin_walled_function = true;
    bool thin_walled_value = false;
    mi::base::Handle<const mi::neuraylib::IExpression> thin_walled_expr(
        compiled_material->lookup_sub_expression("thin_walled"));
    if (thin_walled_expr->get_kind() == mi::neuraylib::IExpression::EK_CONSTANT)
    {
        mi::base::Handle<const mi::neuraylib::IExpression_constant> thin_walled_const(
            thin_walled_expr->get_interface<const mi::neuraylib::IExpression_constant>());
        mi::base::Handle<const mi::neuraylib::IValue_bool> thin_walled_bool(
            thin_walled_const->get_value<mi::neuraylib::IValue_bool>());

        is_thin_walled_function = false;
        thin_walled_value = thin_walled_bool->get_value();
    }

    // Back faces could be different for thin walled materials
    bool need_backface_bsdf = false;
    bool need_backface_edf = false;
    bool need_backface_emission_intensity = false;

    if (is_thin_walled_function || thin_walled_value)
    {
        // First, backface DFs are only considered for thin_walled materials

        // Second, we only need to generate new code if surface and backface are different
        need_backface_bsdf =
            compiled_material->get_slot_hash(mi::neuraylib::SLOT_SURFACE_SCATTERING)
            != compiled_material->get_slot_hash(mi::neuraylib::SLOT_BACKFACE_SCATTERING);
        need_backface_edf =
            compiled_material->get_slot_hash(mi::neuraylib::SLOT_SURFACE_EMISSION_EDF_EMISSION)
            != compiled_material->get_slot_hash(mi::neuraylib::SLOT_BACKFACE_EMISSION_EDF_EMISSION);
        need_backface_emission_intensity =
            compiled_material->get_slot_hash(mi::neuraylib::SLOT_SURFACE_EMISSION_INTENSITY)
            != compiled_material->get_slot_hash(mi::neuraylib::SLOT_BACKFACE_EMISSION_INTENSITY);

        // Third, either the bsdf or the edf need to be non-default (black)
        mi::base::Handle<const mi::neuraylib::IExpression> scattering_expr(
            compiled_material->lookup_sub_expression("backface.scattering"));
        mi::base::Handle<const mi::neuraylib::IExpression> emission_expr(
            compiled_material->lookup_sub_expression("backface.emission.emission"));

        if (scattering_expr->get_kind() == mi::neuraylib::IExpression::EK_CONSTANT
            && emission_expr->get_kind() == mi::neuraylib::IExpression::EK_CONSTANT)
        {
            mi::base::Handle<const mi::neuraylib::IExpression_constant> scattering_expr_constant(
                scattering_expr->get_interface<mi::neuraylib::IExpression_constant>());
            mi::base::Handle<const mi::neuraylib::IValue> scattering_value(
                scattering_expr_constant->get_value());

            mi::base::Handle<const mi::neuraylib::IExpression_constant> emission_expr_constant(
                emission_expr->get_interface<mi::neuraylib::IExpression_constant>());
            mi::base::Handle<const mi::neuraylib::IValue> emission_value(
                emission_expr_constant->get_value());

            if (scattering_value->get_kind() == mi::neuraylib::IValue::VK_INVALID_DF
                && emission_value->get_kind() == mi::neuraylib::IValue::VK_INVALID_DF)
            {
                need_backface_bsdf = false;
                need_backface_edf = false;
                need_backface_emission_intensity = false;
            }
        }
    }

    if (need_backface_bsdf)
        function_descs.emplace_back("backface.scattering", "mdl_backface_bsdf");

    if (need_backface_edf)
        function_descs.emplace_back("backface.emission.emission", "mdl_backface_edf");

    if (need_backface_emission_intensity)
        function_descs.emplace_back("backface.emission.intensity", "mdl_backface_emission_intensity");

    link_unit->add_material(
        compiled_material, function_descs.data(), function_descs.size(), context);
    check_success(print_messages(context));

    // Compile cutout_opacity also as standalone version to be used in the anyhit programs
    // to avoid costly precalculation of expressions only used by other expressions.
    // This can be especially useful for anyhit shaders in ray tracing pipelines.
    mi::neuraylib::Target_function_description cutout_opacity_function_desc(
        "geometry.cutout_opacity", "mdl_standalone_cutout_opacity");
    link_unit->add_material(
        compiled_material, &cutout_opacity_function_desc, 1, context);
    check_success(print_messages(context));

    // In class compilation mode each material has an argument block which contains the dynamic parameters.
    // We need the material's argument block index later when creating the matching Vulkan buffer for
    // querying the correct argument block from the target code. The target code contains an argument block
    // for each material, so we need the index to query the correct one.
    // In this example we only support a single material at a time.
    argument_block_index = function_descs[0].argument_block_index;

    // Generate GLSL code
    auto t0 = std::chrono::steady_clock::now();
    mi::base::Handle<const mi::neuraylib::ITarget_code> target_code(
        be_glsl->translate_link_unit(link_unit.get(), context));
    auto t1 = std::chrono::steady_clock::now();
    check_success(print_messages(context));
    check_success(target_code);
    std::cout << "Generate GLSL target code: " << std::chrono::duration<float>(t1 - t0).count() << "s\n";

    return target_code.extract();
}


//------------------------------------------------------------------------------
// Command line helpers
//------------------------------------------------------------------------------
void print_usage(char const* prog_name, int exit_code = EXIT_FAILURE)
{
    std::cout
#ifdef MDL_ENABLE_MATERIALX
        << "Usage: " << prog_name << " [options] [<material_name|absolute_mdle_path|relative_mtlx_path>]\n"
#else
        << "Usage: " << prog_name << " [options] [<material_name|absolute_mdle_path>]\n"
#endif
        << "Options:\n"
        << "  -h|--help                   print this text and exit\n"
        << "  -v|--version                print the MDL SDK version string and exit\n"
        << "  --no_window                 don't show interactive display\n"
        << "  --res <res_x> <res_y>       resolution (default: 1024x768)\n"
        << "  --numimg <n>                swapchain image count (minimum: 2, default: 3)\n"
        << "  --device <id>               run on supported GPU <id>\n"
        << "  -o|--output <outputfile>    image file to write result when --no_window is used\n"
        << "                              (default: output.exr)\n"
        << "  --spp <num>                 samples per pixel for --no_window (default: 4096)\n"
        << "  --spi <num>                 samples per render loop iteration (default: 8)\n"
        << "  --max_path_length <num>     maximum path length (default: 4, range: 2..100)\n"
        << "  --max_sss_steps <num>       maximum number of volume scattering steps in addition to \n"
        << "                              'max_path_length' (default: 256)\n"
        << "  -f|--fov <fov>              the camera field of view in degrees (0 < fov < 180, default: 96.0)\n"
        << "  --camera <px> <py> <pz> <fx> <fy> <fz>  overrides the camera pose defined in the\n"
        << "                                          scene as well as the computed one if the\n"
        << "                                          scene has no camera. Parameters specify\n"
        << "                                          position and focus point (defaults:\n"
        << "                                          0, 0, 3, 0, 0, 0).\n"
        << "  -l|--light <x> <y> <z>      adds an omnidirectional light with the given position\n"
        << "             <r> <g> <b>      and intensity\n"
        << "  --hdr <path>                hdr image file used for the environment map\n"
        << "                              (default: nvidia/sdk_examples/resources/environment.hdr)\n"
        << "  --hdr_intensity <value>     intensity of the environment map (default: 1.0)\n"
        << "  --hdr_rotate <angle>        environment rotation in degrees [0, 360] (default: 0)\n"
        << "  --background <r> <g> <b>    constant background color to replace the environment only \n"
        << "                              if directly visible to the camera. (default: <empty>).\n"
        << "  --uv_flip                   flip texture coordinates in the V direction\n"
        << "  --uv_scale <x> <y>          scale texture coordinates (default: (1, 1))\n"
        << "  --uv_offset <x> <y>         offset scaled texture coordinates (default: (0, 0))\n"
        << "  --uv_clamp                  clamp texture coordinates to (0, 1)\n"
        << "  --uv_repeat                 wrap texture coordinates to (0, 1)\n"
        << "  --nocc                      don't compile the material using class compilation\n"
        << "  -d                          enable use of derivatives\n"
        << "  --noaux                     don't generate code for albedo and normal buffers\n"
        << "  --tex_res <num>             size of the texture results cache\n"
        << "  --enable_ro_segment         enable the read-only data segment\n"
        << "  --max_const_data <size>     maximum size of constants baked into generated\n"
        << "                              code in bytes; larger constants go into the SSBO\n"
        << "                              or read-only data segment\n"
        << "                              (default: 1024, max: 32768)\n"
        << "  -p|--mdl_path <path>        additional MDL search path, can occur multiple times\n"
        << "  -n|--nostdpath              prevent adding the MDL system, user, and example search\n"
        << "                              path(s) to the MDL search path\n"
#ifdef MDL_ENABLE_MATERIALX
        << "  --mtlx_path <path>          Specify an additional absolute search path location\n"
        << "                              (e.g. '/projects/MaterialX'). This path will be queried\n"
        << "                              when locating standard data libraries, XInclude\n"
        << "                              references, and referenced images. Can occur multiple\n"
        << "                              times.\n"
        << "  --mtlx_library <rel_path>   Specify an additional relative path to a custom data\n"
        << "                              library folder (e.g. 'libraries/custom'). MaterialX\n"
        << "                              files at the root of this folder will be included in\n"
        << "                              all content documents. Can occur multiple times.\n"
        << "  --mtlx_to_mdl <version>     Specify the MDL version to generate.\n"
        << "                              Supported values are \"1.6\" up to \"1.10\" and\n"
        << "                              \"latest\". (default: \"latest\")\n"
        << "  --dump_mdl <path>           outputs the MDL code generated from MaterialX to a file\n"
        << "  --materialxtest_mode        setup image and texcoord space to match the test setup\n"
#endif // MDL_ENABLE_MATERIALX
        << "  --vkdebug                   enable the Vulkan validation layers\n"
        << "  --no_shader_opt             disables shader SPIR-V optimization\n"
        << "  --dump_glsl                 outputs the generated GLSL target code to a file\n"
        << "  --hide_gui                  hide the settings gui. Can be toggled with SPACE\n"
        << "  --allowed_scatter_mode <m>  limits the allowed scatter mode to \"none\", \"reflect\",\n"
        << "                              \"transmit\" or \"reflect_and_transmit\"\n"
        << "                              (default: restriction disabled)\n"
        << "  --spectral                  enable spectral rendering mode\n"
        << "  --spectral_min_wavelength <nm>\n"
        << "                              minimum wavelength for spectral rendering in nm\n"
        << "                              (default: 400, range: 380-780)\n"
        << "  --spectral_max_wavelength <nm>\n"
        << "                              maximum wavelength for spectral rendering in nm\n"
        << "                              (default: 700, range: 380-780)\n"
        << "  --fatal, --error, --warning, --info, --verbose, --debug\n"
        << "                              sets the log level accordingly (default: info)"
        << std::endl;

    exit(exit_code);
}

void parse_command_line(
    int argc,
    char* argv[],
    Options& options,
    bool& print_version_and_exit,
    mi::examples::mdl::Configure_options& mdl_configure_options)
{
    for (int i = 1; i < argc; ++i)
    {
        std::string arg(argv[i]);
        if (arg[0] == '-')
        {
            if (arg == "-h" || arg == "--help")
                print_usage(argv[0], EXIT_SUCCESS);
            else if (arg == "-v" || arg == "--version")
                print_version_and_exit = true;
            else if (arg == "--no_window")
                options.no_window = true;
            else if (arg == "--res" && i < argc - 2)
            {
                options.res_x = parse_number<int>(argv[++i], "--res", 1);
                options.res_y = parse_number<int>(argv[++i], "--res", 1);
            }
            else if (arg == "--numimg" && i < argc - 1)
                options.num_images = parse_number<int>(argv[++i], "--numimg", 2);
            else if (arg == "--device" && i < argc - 1)
                options.device_index = parse_number<int>(argv[++i], "--device", -1);
            else if ((arg == "-o" || arg == "--output") && i < argc - 1)
                options.output_file = argv[++i];
            else if (arg == "--spp" && i < argc - 1)
                options.samples_per_pixel = parse_number<uint32_t>(argv[++i], "--spp", 1);
            else if (arg == "--max_sss_steps" && i < argc - 1)
                options.max_sss_steps = parse_number<uint32_t>(argv[++i], "--max_sss_steps", 0);
            else if (arg == "--spi" && i < argc - 1)
                options.samples_per_iteration = parse_number<uint32_t>(argv[++i], "--spi", 1);
            else if (arg == "--max_path_length" && i < argc - 1)
                options.max_path_length = parse_number<int>(argv[++i], "--max_path_length", 2, 100);
            else if ((arg == "-f" || arg == "--fov") && i < argc - 1)
                options.cam_fov = parse_number<float>(
                    argv[++i], "--fov", (std::numeric_limits<float>::min)(), std::nextafter(180.0f, 0.0f));
            else if (arg == "--camera" && i < argc - 6)
            {
                options.cam_pos.x = parse_number<float>(argv[++i], "--camera");
                options.cam_pos.y = parse_number<float>(argv[++i], "--camera");
                options.cam_pos.z = parse_number<float>(argv[++i], "--camera");
                options.cam_lookat.x = parse_number<float>(argv[++i], "--camera");
                options.cam_lookat.y = parse_number<float>(argv[++i], "--camera");
                options.cam_lookat.z = parse_number<float>(argv[++i], "--camera");
            }
            else if ((arg == "-l" || arg == "--light") && i < argc - 6)
            {
                options.light_pos.x = parse_number<float>(argv[++i], "--light");
                options.light_pos.y = parse_number<float>(argv[++i], "--light");
                options.light_pos.z = parse_number<float>(argv[++i], "--light");
                options.light_intensity.x = parse_number<float>(argv[++i], "--light", 0.0f);
                options.light_intensity.y = parse_number<float>(argv[++i], "--light", 0.0f);
                options.light_intensity.z = parse_number<float>(argv[++i], "--light", 0.0f);
                options.light_enabled = true;
            }
            else if (arg == "--hdr" && i < argc - 1)
                options.hdr_file = argv[++i];
            else if (arg == "--hdr_intensity" && i < argc - 1)
                options.hdr_intensity = parse_number<float>(argv[++i], "--hdr_intensity", 0.0f);
            else if (arg == "--hdr_rotate" && i < argc - 1)
                options.hdr_rotate
                    = parse_number<float>(argv[++i], "--hdr_rotate", 0.0f, 360.0f) / 360.0f;
            else if (arg == "--background" && i < argc - 3)
            {
                options.background_color.x = parse_number<float>(argv[++i], "--background", 0.0f);
                options.background_color.y = parse_number<float>(argv[++i], "--background", 0.0f);
                options.background_color.z = parse_number<float>(argv[++i], "--background", 0.0f);
                options.background_color_enabled = true;
            }
            else if (arg == "--uv_flip")
                options.uv_flip = true;
            else if (arg == "--uv_scale" && i < argc - 2)
            {
                options.uv_scale.x = parse_number<float>(argv[++i], "--uv_scale");
                options.uv_scale.y = parse_number<float>(argv[++i], "--uv_scale");
            }
            else if (arg == "--uv_offset" && i < argc - 2)
            {
                options.uv_offset.x = parse_number<float>(argv[++i], "--uv_offset");
                options.uv_offset.y = parse_number<float>(argv[++i], "--uv_offset");
            }
            else if (arg == "--uv_clamp")
                options.uv_clamp = true;
            else if (arg == "--uv_repeat")
                options.uv_repeat = true;
            else if ((arg == "-p" || arg == "--mdl_path") && i < argc - 1)
                mdl_configure_options.additional_mdl_paths.push_back(argv[++i]);
            else if (arg == "-n" || arg == "--nostdpath")
                options.nostdpath = true;
#ifdef MDL_ENABLE_MATERIALX
            else if (arg == "--mtlx_path" && i < argc - 1)
            {
                options.mtlx_paths.push_back(argv[++i]);
            }
            else if (arg == "--mtlx_library" && i < argc - 1)
            {
                options.mtlx_libraries.push_back(argv[++i]);
            }
            else if (arg == "--mtlx_to_mdl" && i < argc - 1)
            {
                std::string version(argv[++i]);
                if (version == "1.6")
                    options.mtlx_to_mdl_target_version = mi::neuraylib::MDL_VERSION_1_6;
                else if (version == "1.7")
                    options.mtlx_to_mdl_target_version = mi::neuraylib::MDL_VERSION_1_7;
                else if (version == "1.8")
                    options.mtlx_to_mdl_target_version = mi::neuraylib::MDL_VERSION_1_8;
                else if (version == "1.9")
                    options.mtlx_to_mdl_target_version = mi::neuraylib::MDL_VERSION_1_9;
                else if (version == "1.10")
                    options.mtlx_to_mdl_target_version = mi::neuraylib::MDL_VERSION_1_10;
                else if (version == "latest")
                    options.mtlx_to_mdl_target_version = mi::neuraylib::MDL_VERSION_LATEST;
                else
                {
                    std::cout << "Unsupported MDL target version: \"" << version << "\""
                              << std::endl;
                    print_usage(argv[0]);
                }
            }
            else if (arg == "--dump_mdl" && i < argc - 1)
            {
                options.dump_mdl = argv[++i];
            }
            else if (arg == "--materialxtest_mode")
            {
#if MATERIALX_VERSION_INDEX <= MATERIALX_GENERATE_INDEX(1, 39, 5)
                options.uv_flip = true;
#endif // MATERIALX_VERSION_INDEX <= MATERIALX_GENERATE_INDEX(1, 39, 5)
                options.uv_scale = mi::Float32_2(0.5f, 1.0f);
                options.uv_offset = mi::Float32_2(0.0f, 0.0f);
                options.uv_repeat = true;
                options.materialxtest_mode = true;
                options.enable_auxiliary_output = false;
                options.use_class_compilation = false;
            }
#endif // MDL_ENABLE_MATERIALX
            else if (arg == "--nocc")
                options.use_class_compilation = false;
            else if (arg == "-d")
                options.enable_derivatives = true;
            else if (arg == "--noaux")
                options.enable_auxiliary_output = false;
            else if (arg == "--tex_res" && i < argc - 1)
                options.tex_results_cache_size = parse_number<uint32_t>(argv[++i], "--tex_res", 0);
            else if (arg == "--enable_ro_segment")
                options.enable_ro_segment = true;
            else if (arg == "--max_const_data" && i < argc - 1)
            {
                options.max_const_data = parse_number<uint32_t>(argv[++i], "--max_const_data", 0, Options::MAX_CONST_DATA_LIMIT);
            }
            else if (arg == "--vkdebug")
                options.enable_validation_layers = true;
            else if (arg == "--no_shader_opt")
                options.enable_shader_optimization = false;
            else if (arg == "--dump_glsl")
                options.dump_glsl = true;
            else if (arg == "--hide_gui")
                options.hide_gui = true;
            else if (arg == "--allowed_scatter_mode" && i < argc - 1)
            {
                options.enable_bsdf_flags = true;
                std::string mode(argv[++i]);
                if (mode == "none")
                    options.allowed_scatter_mode = mi::neuraylib::DF_FLAGS_NONE;
                else if (mode == "reflect")
                    options.allowed_scatter_mode = mi::neuraylib::DF_FLAGS_ALLOW_REFLECT;
                else if (mode == "transmit")
                    options.allowed_scatter_mode = mi::neuraylib::DF_FLAGS_ALLOW_TRANSMIT;
                else if (mode == "reflect_and_transmit")
                    options.allowed_scatter_mode =
                        mi::neuraylib::DF_FLAGS_ALLOW_REFLECT_AND_TRANSMIT;
                else
                {
                    std::cout << "Unknown allowed_scatter_mode: \"" << mode << "\"" << std::endl;
                    print_usage(argv[0]);
                }
            }
            else if (arg == "--spectral")
                options.enable_spectral = true;
            else if (arg == "--spectral_min_wavelength" && i < argc - 1)
                options.spectral_min_wavelength = parse_number<float>(argv[++i], "--spectral_min_wavelength", 380.0f, 780.0f);
            else if (arg == "--spectral_max_wavelength" && i < argc - 1)
                options.spectral_max_wavelength = parse_number<float>(argv[++i], "--spectral_max_wavelength", 380.0f, 780.0f);
            else if (arg == "--fatal")
                mdl_configure_options.log_level = mi::base::MESSAGE_SEVERITY_FATAL;
            else if (arg == "--error")
                mdl_configure_options.log_level = mi::base::MESSAGE_SEVERITY_ERROR;
            else if (arg == "--warning")
                mdl_configure_options.log_level = mi::base::MESSAGE_SEVERITY_WARNING;
            else if (arg == "--info")
                mdl_configure_options.log_level = mi::base::MESSAGE_SEVERITY_INFO;
            else if (arg == "--verbose")
                mdl_configure_options.log_level = mi::base::MESSAGE_SEVERITY_VERBOSE;
            else if (arg == "--debug")
                mdl_configure_options.log_level = mi::base::MESSAGE_SEVERITY_DEBUG;
            else
            {
                std::cout << "Unknown option: \"" << arg << "\"" << std::endl;

                print_usage(argv[0]);
            }
        }
        else
            options.material_name = arg;
    }
}


//------------------------------------------------------------------------------
// Main function
//------------------------------------------------------------------------------
int MAIN_UTF8(int argc, char* argv[])
{
    Options options;
    bool print_version_and_exit = false;
    mi::examples::mdl::Configure_options configure_options;
    parse_command_line(argc, argv, options, print_version_and_exit, configure_options);

    // Access the MDL SDK
    mi::base::Handle<mi::neuraylib::INeuray> neuray(
        mi::examples::mdl::load_and_get_ineuray());
    if (!neuray.is_valid_interface())
        exit_failure("Failed to load the SDK.");

    // Handle the --version flag
    if (print_version_and_exit)
    {
        // Print library version information
        mi::base::Handle<const mi::neuraylib::IVersion> version(
            neuray->get_api_component<const mi::neuraylib::IVersion>());
        std::cout << version->get_string() << "\n";

        // Free the handles and unload the MDL SDK
        version = nullptr;
        neuray = nullptr;
        if (!mi::examples::mdl::unload())
            exit_failure("Failed to unload the SDK.");

        exit_success();
    }

    // Configure the MDL SDK
#ifdef MDL_ENABLE_MATERIALX
    if (!options.nostdpath)
    {
        std::string mdl_search_path_for_materialx_support
            = mi::examples::mdl::find_resource_directory(
                MDL_EXAMPLE_RELATIVE_DIRECTORY, "materialx/mdl");
        configure_options.additional_mdl_paths.push_back(mdl_search_path_for_materialx_support);
    }
    for (const auto& path: options.mtlx_paths)
        configure_options.additional_mdl_paths.push_back(path);
#endif
    if (options.nostdpath)
    {
        configure_options.add_admin_space_search_paths = false;
        configure_options.add_user_space_search_paths = false;
        configure_options.add_example_search_path = false;
    }
    if (!mi::examples::mdl::configure(neuray.get(), configure_options))
        exit_failure("Failed to initialize the SDK.");

    // Start the MDL SDK
    mi::Sint32 result = neuray->start();
    if (result != 0)
        exit_failure("Failed to initialize the SDK. Result code: %d", result);

    {
        // Create a transaction
        mi::base::Handle<mi::neuraylib::IDatabase> database(
            neuray->get_api_component<mi::neuraylib::IDatabase>());
        mi::base::Handle<mi::neuraylib::IScope> scope(database->get_global_scope());
        mi::base::Handle<mi::neuraylib::ITransaction> transaction(scope->create_transaction());

        // Access needed API components
        mi::base::Handle mdl_configuration(
            neuray->get_api_component<mi::neuraylib::IMdl_configuration>());
        mi::base::Handle mdl_factory(
            neuray->get_api_component<mi::neuraylib::IMdl_factory>());
        mi::base::Handle mdl_impexp_api(
            neuray->get_api_component<mi::neuraylib::IMdl_impexp_api>());
        mi::base::Handle mdl_backend_api(
            neuray->get_api_component<mi::neuraylib::IMdl_backend_api>());
        mi::base::Handle image_api(
            neuray->get_api_component<mi::neuraylib::IImage_api>());

        mi::base::Handle<mi::neuraylib::IMdl_execution_context> context(
            mdl_factory->create_execution_context());

        {
            // DB module name of the MDL module
            std::string qualified_module_name;
            // Simple material name
            std::string material_simple_name;

#ifdef MDL_ENABLE_MATERIALX
            // Check if the selected material is a MaterialX material
            if (mi::examples::materialx::is_materialx_resource(options.material_name))
            {
                // Set up MDL generator
                mi::examples::materialx::Mdl_generator generator(MDL_EXAMPLE_RELATIVE_DIRECTORY);
                generator.set_mdl_version(options.mtlx_to_mdl_target_version);
                generator.set_materialxtest_mode(options.materialxtest_mode);
                for (const auto& p : options.mtlx_paths)
                    generator.add_path(p);
                for (const auto& l : options.mtlx_libraries)
                    generator.add_library(l);

                // Split "query" parameter from the MaterialX material name
                std::string mtlx_filename = mi::examples::strings::drop_url_query(options.material_name);
                std::string query = mi::examples::strings::get_url_query(options.material_name);
                std::map<std::string, std::string> query_arguments
                    = mi::examples::strings::parse_url_query(query);
                auto it = query_arguments.find("name");
                std::string mtlx_materialname = it == query_arguments.end() ? "" : it->second;
                generator.set_source(mtlx_filename, mtlx_materialname);

                mi::examples::materialx::Mdl_generator_result generated;
                if (!generator.generate(mdl_configuration.get(), generated))
                {
                    print_message(mi::base::MESSAGE_SEVERITY_ERROR,
                        "Failed to generate MDL code from: " + options.material_name);
                    exit_failure();
                }

                const std::string& code = generated.generated_mdl_code;
                if (!options.dump_mdl.empty())
                {
                    print_message(mi::base::MESSAGE_SEVERITY_INFO,
                        "Dumping generated MDL module to: " + options.dump_mdl);
                    std::ofstream file_stream(options.dump_mdl);
                    file_stream.write(code.c_str(), code.length());
                }

                qualified_module_name = "::app::generated";
                material_simple_name = generated.generated_mdl_name;
                if (mdl_impexp_api->load_module_from_string(
                    transaction.get(), qualified_module_name.c_str(), code.c_str(), context.get()) < 0)
                {
                    print_message(mi::base::MESSAGE_SEVERITY_ERROR,
                        "Failed to load the generated MDL code from: " + options.material_name);
                    print_messages(context.get());
                    exit_failure();
                }
            }
            else
#endif // MDL_ENABLE_MATERIALX
            {
                // Split MDL material name into module and simple material name
                mi::examples::mdl::parse_cmd_argument_material_name(
                    options.material_name, qualified_module_name, material_simple_name);

                // Load the module from the MDL search path
                if (mdl_impexp_api->load_module(
                    transaction.get(), qualified_module_name.c_str(), context.get()) < 0)
                {
                    print_message(mi::base::MESSAGE_SEVERITY_ERROR,
                        "Failed to load material: " + options.material_name);
                    print_messages(context.get());
                    exit_failure();
                }
            }

            // Load and compile material, and generate GLSL code
            mi::base::Handle<const mi::neuraylib::IAnnotation_list> material_parameter_annotations;
            mi::base::Handle<mi::neuraylib::IFunction_call> material_instance(
                create_material_instance(
                    mdl_factory.get(),
                    transaction.get(),
                    qualified_module_name,
                    material_simple_name,
                    material_parameter_annotations));

            mi::base::Handle<mi::neuraylib::ICompiled_material> compiled_material(
                compile_material_instance(mdl_factory.get(), transaction.get(),
                    material_instance.get(), context.get(), options.use_class_compilation));

            mi::Size argument_block_index;
            mi::base::Handle<const mi::neuraylib::ITarget_code> target_code(
                generate_glsl_code(compiled_material.get(), mdl_backend_api.get(),
                    transaction.get(), context.get(), options, argument_block_index));

            if (options.dump_glsl)
            {
                std::cout << "Dumping GLSL target code to target_code.glsl\n";
                std::ofstream file_stream("target_code.glsl");
                file_stream.write(target_code->get_code(), target_code->get_code_size());
            }

            // Start application
            mi::examples::vk::Vulkan_example_app::Config app_config;
            app_config.window_title = "MDL SDK DF Vulkan Example";
            app_config.image_width = options.res_x;
            app_config.image_height = options.res_y;
            app_config.image_count = options.num_images;
            app_config.headless = options.no_window;
            app_config.iteration_count = options.samples_per_pixel / options.samples_per_iteration;
            app_config.device_index = options.device_index;
            app_config.enable_validation_layers = options.enable_validation_layers;
            app_config.enable_descriptor_indexing = true;
            app_config.enable_sampler_anisotropy = options.enable_derivatives;

            Df_vulkan_app app(
                transaction, neuray, target_code,
                compiled_material, material_parameter_annotations,
                argument_block_index, options);
            app.run(app_config);
        }

        transaction->commit();
    }

    // Shut down the MDL SDK
    if (neuray->shutdown() != 0)
        exit_failure("Failed to shutdown the SDK.");

    // Unload the MDL SDK
    neuray = nullptr;
    if (!mi::examples::mdl::unload())
        exit_failure("Failed to unload the SDK.");

    exit_success();
}

// Convert command line arguments to UTF8 on Windows
COMMANDLINE_TO_UTF8
