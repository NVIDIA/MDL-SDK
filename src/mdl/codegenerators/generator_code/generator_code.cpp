/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include <cstring>

#include <mi/mdl/mdl_values.h>
#include <mi/mdl/mdl_symbols.h>
#include <mi/mdl/mdl_generated_code.h>

#include "mdl/compiler/compilercore/compilercore_assert.h"
#include "mdl/compiler/compilercore/compilercore_tools.h"

namespace mi {
namespace mdl {

// Check if two coordinate spaces are equal.
bool equal_coordinate_space(
    IValue const *a,
    IValue const *b,
    const char   *internal_space)
{
    if (strcmp(internal_space, "*") == 0) {
        // magic constant '*' means all 3 spaces are equal
        return true;
    }
    IValue_enum const *ae = as<IValue_enum>(a);
    IValue_enum const *be = as<IValue_enum>(b);
    if (is<IValue_enum>(ae) && is<IValue_enum>(b)) {
        IType_enum const *at = ae->get_type();
        IType_enum const *bt = be->get_type();
        if (at == bt) {
            ISymbol const *sym = at->get_symbol();
            if (strcmp(sym->get_name(), "::state::coordinate_space") == 0) {
                int av = ae->get_value();
                int bv = be->get_value();
                if (av == bv)
                    return true;
                int coordinate_internal = -1;
                int coordinate_target = -1;
                size_t count = at->get_value_count();
                for (size_t i = 0; i < count; ++i) {
                    IType_enum::Value const *e_val = at->get_value(i);
                    char const *name = e_val->get_symbol()->get_name();
                    if (strcmp(name, "coordinate_internal") == 0) {
                        coordinate_internal = e_val->get_code();
                    } else if (strcmp(name, internal_space) == 0) {
                        coordinate_target = e_val->get_code();
                    }
                }
                if (coordinate_internal < 0 || coordinate_target < 0)
                    return false;
                if (av == coordinate_internal)
                    av = coordinate_target;
                if (bv == coordinate_internal)
                    bv = coordinate_target;
                return av == bv;
            }
        }
    }
    return false;
}

// Convert a IValue_texture::Bsdf_data_kind to a Resource_tag_tuple kind.
Resource_tag_tuple::Kind kind_from_bsdf_data_kind(
    IValue_texture::Bsdf_data_kind kind)
{
    switch (kind) {
    case IValue_texture::BDK_NONE:
        return Resource_tag_tuple::RK_TEXTURE;
    case IValue_texture::BDK_SIMPLE_GLOSSY_MULTISCATTER:
        return Resource_tag_tuple::RK_SIMPLE_GLOSSY_MULTISCATTER;
    case IValue_texture::BDK_BACKSCATTERING_GLOSSY_MULTISCATTER:
        return Resource_tag_tuple::RK_BACKSCATTERING_GLOSSY_MULTISCATTER;
    case IValue_texture::BDK_BECKMANN_SMITH_MULTISCATTER:
        return Resource_tag_tuple::RK_BECKMANN_SMITH_MULTISCATTER;
    case IValue_texture::BDK_GGX_SMITH_MULTISCATTER:
        return Resource_tag_tuple::RK_GGX_SMITH_MULTISCATTER;
    case IValue_texture::BDK_BECKMANN_VC_MULTISCATTER:
        return Resource_tag_tuple::RK_BECKMANN_VC_MULTISCATTER;
    case IValue_texture::BDK_GGX_VC_MULTISCATTER:
        return Resource_tag_tuple::RK_GGX_VC_MULTISCATTER;
    case IValue_texture::BDK_WARD_GEISLER_MORODER_MULTISCATTER:
        return Resource_tag_tuple::RK_WARD_GEISLER_MORODER_MULTISCATTER;
    case IValue_texture::BDK_SHEEN_MULTISCATTER:
        return Resource_tag_tuple::RK_SHEEN_MULTISCATTER;
    case IValue_texture::BDK_MICROFLAKE_SHEEN_GENERAL:
        return Resource_tag_tuple::RK_MICROFLAKE_SHEEN_GENERAL;
    case IValue_texture::BDK_MICROFLAKE_SHEEN_MULTISCATTER:
        return Resource_tag_tuple::RK_MICROFLAKE_SHEEN_MULTISCATTER;
    }
    MDL_ASSERT(!"Unsupported bsdf_data kind");
    return Resource_tag_tuple::RK_BAD;
}

// Convert a Resource_tag_tuple to a IValue_texture::Bsdf_data_kind.
IValue_texture::Bsdf_data_kind bsdf_data_kind_from_kind(
    Resource_tag_tuple::Kind kind)
{
    switch (kind) {
    case Resource_tag_tuple::RK_SIMPLE_GLOSSY_MULTISCATTER:
        return IValue_texture::BDK_SIMPLE_GLOSSY_MULTISCATTER;
    case Resource_tag_tuple::RK_BACKSCATTERING_GLOSSY_MULTISCATTER:
        return IValue_texture::BDK_BACKSCATTERING_GLOSSY_MULTISCATTER;
    case Resource_tag_tuple::RK_BECKMANN_SMITH_MULTISCATTER:
        return IValue_texture::BDK_BECKMANN_SMITH_MULTISCATTER;
    case Resource_tag_tuple::RK_GGX_SMITH_MULTISCATTER:
        return IValue_texture::BDK_GGX_SMITH_MULTISCATTER;
    case Resource_tag_tuple::RK_BECKMANN_VC_MULTISCATTER:
        return IValue_texture::BDK_BECKMANN_VC_MULTISCATTER;
    case Resource_tag_tuple::RK_GGX_VC_MULTISCATTER:
        return IValue_texture::BDK_GGX_VC_MULTISCATTER;
    case Resource_tag_tuple::RK_WARD_GEISLER_MORODER_MULTISCATTER:
        return IValue_texture::BDK_WARD_GEISLER_MORODER_MULTISCATTER;
    case Resource_tag_tuple::RK_SHEEN_MULTISCATTER:
        return IValue_texture::BDK_SHEEN_MULTISCATTER;
    case Resource_tag_tuple::RK_MICROFLAKE_SHEEN_GENERAL:
        return IValue_texture::BDK_MICROFLAKE_SHEEN_GENERAL;
    case Resource_tag_tuple::RK_MICROFLAKE_SHEEN_MULTISCATTER:
        return IValue_texture::BDK_MICROFLAKE_SHEEN_MULTISCATTER;
    default:
        return IValue_texture::BDK_NONE;
    }
}

// Convert a value to a kind;
Resource_tag_tuple::Kind kind_from_value(IValue const *val) {
    switch (val->get_kind()) {
    case IValue::VK_INVALID_REF:
        return Resource_tag_tuple::RK_INVALID_REF;
    case IValue::VK_TEXTURE:
        {
            IValue_texture const *tex = cast<IValue_texture>(val);
            return kind_from_bsdf_data_kind(tex->get_bsdf_data_kind());
        }
        break;
    case IValue::VK_BSDF_MEASUREMENT:
        return Resource_tag_tuple::RK_BSDF_MEASUREMENT;
    case IValue::VK_LIGHT_PROFILE:
        return Resource_tag_tuple::RK_LIGHT_PROFILE;
    case IValue::VK_STRING:
        return Resource_tag_tuple::RK_STRING;
    default:
        break;
    }
    MDL_ASSERT(!"Unsupported resource kind");
    return Resource_tag_tuple::RK_BAD;
}

} // mdl
} // mi
