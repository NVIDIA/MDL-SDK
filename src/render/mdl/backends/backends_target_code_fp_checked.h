/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/
/// \file
/// \brief FP-trap-checked variant of #MI::BACKENDS::Target_code.

#ifndef RENDER_MDL_BACKENDS_BACKENDS_TARGET_CODE_FP_CHECKED_H
#define RENDER_MDL_BACKENDS_BACKENDS_TARGET_CODE_FP_CHECKED_H

#include "backends_target_code.h"

namespace MI {
namespace BACKENDS {

/// Variant of #Target_code that arms FP-exception traps around every
/// native-CPU execution entry point.
///
/// Each public `execute_*` method is overridden to bracket the inherited
/// base-class call with a #mi::mdl::Jit_fp_scope, so JIT-compiled MDL code
/// that produces a NaN/Inf via invalid op, divide-by-zero, or overflow
/// faults and is caught by the installed VEH/signal handler instead of
/// silently propagating.
///
/// Behaviorally identical to #Target_code for everything other than FP
/// trap arming -- it inherits all metadata accessors, serialization, and
/// non-execute machinery verbatim and forwards all base constructors via
/// `using`.
class Target_code_fp_checked final : public Target_code
{
public:
    using Target_code::Target_code;

    // --- ITarget_code execute_* overrides -----------------------------------
    // Each one wraps the inherited base call in a Jit_fp_scope so JIT code
    // traps on hard FP exceptions only while we are actually executing it.

    mi::Sint32 execute_environment(
        mi::Size index,
        const mi::neuraylib::Shading_state_environment& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        mi::Spectrum_struct* result) const override;

    mi::Sint32 execute(
        mi::Size index,
        const mi::neuraylib::Shading_state_material& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        const mi::neuraylib::ITarget_argument_block *cap_args,
        void* result) const override;

    mi::Sint32 execute_bsdf_init(
        mi::Size index,
        mi::neuraylib::Shading_state_material& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        const mi::neuraylib::ITarget_argument_block *cap_args) const override;

    mi::Sint32 execute_bsdf_sample(
        mi::Size index,
        mi::neuraylib::Bsdf_sample_data_base *data,
        const mi::neuraylib::Shading_state_material& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        const mi::neuraylib::ITarget_argument_block *cap_args) const override;

    mi::Sint32 execute_bsdf_evaluate(
        mi::Size index,
        mi::neuraylib::Bsdf_evaluate_data_base *data,
        const mi::neuraylib::Shading_state_material& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        const mi::neuraylib::ITarget_argument_block *cap_args) const override;

    mi::Sint32 execute_bsdf_pdf(
        mi::Size index,
        mi::neuraylib::Bsdf_pdf_data_base *data,
        const mi::neuraylib::Shading_state_material& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        const mi::neuraylib::ITarget_argument_block *cap_args) const override;

    mi::Sint32 execute_bsdf_auxiliary(
        mi::Size index,
        mi::neuraylib::Bsdf_auxiliary_data_base *data,
        const mi::neuraylib::Shading_state_material& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        const mi::neuraylib::ITarget_argument_block *cap_args) const override;

    mi::Sint32 execute_edf_init(
        mi::Size index,
        mi::neuraylib::Shading_state_material& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        const mi::neuraylib::ITarget_argument_block *cap_args) const override;

    mi::Sint32 execute_edf_sample(
        mi::Size index,
        mi::neuraylib::Edf_sample_data_base *data,
        const mi::neuraylib::Shading_state_material& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        const mi::neuraylib::ITarget_argument_block *cap_args) const override;

    mi::Sint32 execute_edf_evaluate(
        mi::Size index,
        mi::neuraylib::Edf_evaluate_data_base *data,
        const mi::neuraylib::Shading_state_material& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        const mi::neuraylib::ITarget_argument_block *cap_args) const override;

    mi::Sint32 execute_edf_pdf(
        mi::Size index,
        mi::neuraylib::Edf_pdf_data *data,
        const mi::neuraylib::Shading_state_material& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        const mi::neuraylib::ITarget_argument_block *cap_args) const override;

    mi::Sint32 execute_edf_auxiliary(
        mi::Size index,
        mi::neuraylib::Edf_auxiliary_data_base *data,
        const mi::neuraylib::Shading_state_material& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        const mi::neuraylib::ITarget_argument_block *cap_args) const override;

    mi::Sint32 execute_init(
        mi::Size index,
        mi::neuraylib::Shading_state_material& state,
        mi::neuraylib::Texture_handler_base* tex_handler,
        const mi::neuraylib::ITarget_argument_block *cap_args) const override;
};

} // namespace BACKENDS
} // namespace MI

#endif // RENDER_MDL_BACKENDS_BACKENDS_TARGET_CODE_FP_CHECKED_H
