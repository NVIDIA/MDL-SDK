/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

#include "pch.h"

#include "backends_target_code_fp_checked.h"

#include <mdl/jit/generator_jit/generator_jit_fp_scope.h>

// Each public ITarget_code::execute_* override below arms FP-exception traps
// for the duration of the call by stack-scoping a Jit_fp_scope, then delegates
// to the base implementation. The scope restores the previous FP mask on exit,
// so host code outside JIT execution is unaffected.

namespace MI {
namespace BACKENDS {

mi::Sint32 Target_code_fp_checked::execute_environment(
    mi::Size index,
    const mi::neuraylib::Shading_state_environment& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    mi::Spectrum_struct* result) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute_environment(index, state, tex_handler, result);
}

mi::Sint32 Target_code_fp_checked::execute(
    mi::Size index,
    const mi::neuraylib::Shading_state_material& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    const mi::neuraylib::ITarget_argument_block *cap_args,
    void* result) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute(index, state, tex_handler, cap_args, result);
}

mi::Sint32 Target_code_fp_checked::execute_bsdf_init(
    mi::Size index,
    mi::neuraylib::Shading_state_material& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    const mi::neuraylib::ITarget_argument_block *cap_args) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute_bsdf_init(index, state, tex_handler, cap_args);
}

mi::Sint32 Target_code_fp_checked::execute_bsdf_sample(
    mi::Size index,
    mi::neuraylib::Bsdf_sample_data_base *data,
    const mi::neuraylib::Shading_state_material& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    const mi::neuraylib::ITarget_argument_block *cap_args) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute_bsdf_sample(index, data, state, tex_handler, cap_args);
}

mi::Sint32 Target_code_fp_checked::execute_bsdf_evaluate(
    mi::Size index,
    mi::neuraylib::Bsdf_evaluate_data_base *data,
    const mi::neuraylib::Shading_state_material& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    const mi::neuraylib::ITarget_argument_block *cap_args) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute_bsdf_evaluate(index, data, state, tex_handler, cap_args);
}

mi::Sint32 Target_code_fp_checked::execute_bsdf_pdf(
    mi::Size index,
    mi::neuraylib::Bsdf_pdf_data_base *data,
    const mi::neuraylib::Shading_state_material& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    const mi::neuraylib::ITarget_argument_block *cap_args) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute_bsdf_pdf(index, data, state, tex_handler, cap_args);
}

mi::Sint32 Target_code_fp_checked::execute_bsdf_auxiliary(
    mi::Size index,
    mi::neuraylib::Bsdf_auxiliary_data_base *data,
    const mi::neuraylib::Shading_state_material& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    const mi::neuraylib::ITarget_argument_block *cap_args) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute_bsdf_auxiliary(index, data, state, tex_handler, cap_args);
}

mi::Sint32 Target_code_fp_checked::execute_edf_init(
    mi::Size index,
    mi::neuraylib::Shading_state_material& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    const mi::neuraylib::ITarget_argument_block *cap_args) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute_edf_init(index, state, tex_handler, cap_args);
}

mi::Sint32 Target_code_fp_checked::execute_edf_sample(
    mi::Size index,
    mi::neuraylib::Edf_sample_data_base *data,
    const mi::neuraylib::Shading_state_material& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    const mi::neuraylib::ITarget_argument_block *cap_args) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute_edf_sample(index, data, state, tex_handler, cap_args);
}

mi::Sint32 Target_code_fp_checked::execute_edf_evaluate(
    mi::Size index,
    mi::neuraylib::Edf_evaluate_data_base *data,
    const mi::neuraylib::Shading_state_material& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    const mi::neuraylib::ITarget_argument_block *cap_args) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute_edf_evaluate(index, data, state, tex_handler, cap_args);
}

mi::Sint32 Target_code_fp_checked::execute_edf_pdf(
    mi::Size index,
    mi::neuraylib::Edf_pdf_data *data,
    const mi::neuraylib::Shading_state_material& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    const mi::neuraylib::ITarget_argument_block *cap_args) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute_edf_pdf(index, data, state, tex_handler, cap_args);
}

mi::Sint32 Target_code_fp_checked::execute_edf_auxiliary(
    mi::Size index,
    mi::neuraylib::Edf_auxiliary_data_base *data,
    const mi::neuraylib::Shading_state_material& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    const mi::neuraylib::ITarget_argument_block *cap_args) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute_edf_auxiliary(index, data, state, tex_handler, cap_args);
}

mi::Sint32 Target_code_fp_checked::execute_init(
    mi::Size index,
    mi::neuraylib::Shading_state_material& state,
    mi::neuraylib::Texture_handler_base* tex_handler,
    const mi::neuraylib::ITarget_argument_block *cap_args) const
{
    mi::mdl::Jit_fp_scope guard;
    return Target_code::execute_init(index, state, tex_handler, cap_args);
}

} // namespace BACKENDS
} // namespace MI
