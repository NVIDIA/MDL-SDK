/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/
/// \file mi/mdl/mdl_generated_code.h
/// \brief Interfaces for MDL annotations in the AST
#ifndef MDL_GENERATED_CODE_H
#define MDL_GENERATED_CODE_H 1

#include <mi/base/iinterface.h>
#include <mi/base/interface_declare.h>

#include <mi/mdl/mdl_definitions.h>
#include <mi/mdl/mdl_values.h>

#include <cassert>
#include <cstring>

namespace mi {
namespace mdl {

class IType;
class Messages;
class Memory_arena;

/// A snapshot of an MDL texture color space used for resource identity.
///
/// The origin identifier can be retained as non-identifying metadata. It is deliberately ignored
/// by equality and hashing, such that a custom color space with the same numeric definition as a
/// built-in color space denotes the same texture resource.
///
/// This type does not generally own the string referenced by #origin_identifier, and ordinary
/// copies preserve the pointer without copying the string. For a snapshot created with an
/// arena-aware constructor, the arena owns the copied string and the pointer remains valid until
/// that arena is destroyed. For all other snapshots, the provider of the string must keep it alive
/// for as long as the snapshot is used. The string must not be freed through this type.
struct Resource_texture_color_space {
    float red_primary[2];
    float green_primary[2];
    float blue_primary[2];
    float white_point[2];
    float gamma;
    float linear_bias; ///< Additive bias of the non-linear transfer-curve section.
    float adaptation_white_point[2];
    char const *origin_identifier; ///< Optional, non-owned origin identifier; see above.

    Resource_texture_color_space()
    : red_primary{0.0f, 0.0f}
    , green_primary{0.0f, 0.0f}
    , blue_primary{0.0f, 0.0f}
    , white_point{0.0f, 0.0f}
    , gamma(0.0f)
    , linear_bias(0.0f)
    , adaptation_white_point{0.0f, 0.0f}
    , origin_identifier(NULL)
    {
    }

    /// Creates a numeric-only snapshot for transient resource lookup.
    ///
    /// A NULL argument, a value of another struct type, or a malformed color-space value returns
    /// false and leaves \p result unchanged. This factory deliberately does not retain the origin
    /// identifier; persistent snapshots must use the arena-aware constructor below.
    ///
    /// \param color_space  The color-space value to snapshot.
    /// \param result       Receives the numeric-only snapshot on success.
    /// \return             True if a snapshot was created, false otherwise.
    static bool for_lookup(
        IValue_struct const *color_space, Resource_texture_color_space &result)
    {
        Resource_texture_color_space snapshot;
        if (color_space == NULL ||
            color_space->get_type()->get_predefined_id() != IType_struct::SID_COLOR_SPACE)
            return false;

        float *vectors[5] = {
            snapshot.red_primary, snapshot.green_primary,
            snapshot.blue_primary, snapshot.white_point, snapshot.adaptation_white_point };
        for (int i = 0; i < 5; ++i) {
            IValue_vector const *v = as<IValue_vector>(color_space->get_value(i == 4 ? 6 : i));
            if (v == NULL || v->get_component_count() != 2)
                return false;
            for (int j = 0; j < 2; ++j) {
                IValue_float const *f = as<IValue_float>(v->get_value(j));
                if (f == NULL)
                    return false;
                vectors[i][j] = f->get_value();
            }
        }

        IValue_float const *gamma_value = as<IValue_float>(color_space->get_value(4));
        IValue_float const *bias_value = as<IValue_float>(color_space->get_value(5));
        if (gamma_value == NULL || bias_value == NULL)
            return false;
        snapshot.gamma = gamma_value->get_value();
        snapshot.linear_bias = bias_value->get_value();
        result = snapshot;
        return true;
    }

    /// Creates a snapshot and copies its origin identifier into \p arena.
    ///
    /// The copied identifier remains valid until \p arena is destroyed.
    Resource_texture_color_space(Memory_arena &arena, IValue_struct const *color_space);

    /// Copies a snapshot and its origin identifier into \p arena.
    ///
    /// The copied identifier remains valid until \p arena is destroyed.
    Resource_texture_color_space(
        Memory_arena &arena, Resource_texture_color_space const &color_space);

    /// Project this color space onto the legacy texture gamma representation.
    ///
    /// Gamma 0 (data) and gamma 1 project to
    /// #mi::mdl::IValue_texture::gamma_linear. Gamma 2.2 or a non-zero linear bias projects to
    /// #mi::mdl::IValue_texture::gamma_srgb. All other values project to
    /// #mi::mdl::IValue_texture::gamma_default.
    IValue_texture::gamma_mode get_gamma_mode() const
    {
        if ((gamma == 0.0f || gamma == 1.0f) && linear_bias == 0.0f)
            return IValue_texture::gamma_linear;
        if (gamma == 2.2f || linear_bias != 0.0f)
            return IValue_texture::gamma_srgb;
        return IValue_texture::gamma_default;
    }

    bool operator==(Resource_texture_color_space const &other) const
    {
        return equal_float(red_primary[0], other.red_primary[0]) &&
            equal_float(red_primary[1], other.red_primary[1]) &&
            equal_float(green_primary[0], other.green_primary[0]) &&
            equal_float(green_primary[1], other.green_primary[1]) &&
            equal_float(blue_primary[0], other.blue_primary[0]) &&
            equal_float(blue_primary[1], other.blue_primary[1]) &&
            equal_float(white_point[0], other.white_point[0]) &&
            equal_float(white_point[1], other.white_point[1]) &&
            equal_float(gamma, other.gamma) &&
            equal_float(linear_bias, other.linear_bias) &&
            equal_float(adaptation_white_point[0], other.adaptation_white_point[0]) &&
            equal_float(adaptation_white_point[1], other.adaptation_white_point[1]);
    }

    size_t hash() const
    {
        size_t result = size_t(1469598103934665603ULL);
        float const values[12] = {
            red_primary[0], red_primary[1], green_primary[0], green_primary[1],
            blue_primary[0], blue_primary[1], white_point[0], white_point[1],
            gamma, linear_bias, adaptation_white_point[0], adaptation_white_point[1]
        };
        for (size_t i = 0; i < 12; ++i) {
            result ^= float_bits(values[i]);
            result *= size_t(1099511628211ULL);
        }
        return result;
    }

private:
    static unsigned float_bits(float value)
    {
        unsigned result;
        std::memcpy(&result, &value, sizeof(result));
        return result;
    }

    static bool equal_float(float lhs, float rhs)
    {
        return float_bits(lhs) == float_bits(rhs);
    }
};

/// A pair of ((resource_kind, resource_url, resource_selector, texture_shape,
/// texture_color_space), resource_tag).
/// Used to map accessible resources to (tag, version) pair and as a key into resource
/// attribute maps.
struct Resource_tag_tuple {
    enum Kind {
        RK_BAD,                   ///< A bad value.
        RK_INVALID_REF,           ///< A invalid reference value.
        RK_TEXTURE,               ///< An ordinary texture value.
        RK_LIGHT_PROFILE,         ///< A light profile value.
        RK_BSDF_MEASUREMENT,      ///< A bsdf_measurement value.
        RK_STRING,                ///< A string value.

        // BSDF_DATA resource kinds
        RK_SIMPLE_GLOSSY_MULTISCATTER,
        RK_BACKSCATTERING_GLOSSY_MULTISCATTER,
        RK_BECKMANN_SMITH_MULTISCATTER,
        RK_GGX_SMITH_MULTISCATTER,
        RK_BECKMANN_VC_MULTISCATTER,
        RK_GGX_VC_MULTISCATTER,
        RK_WARD_GEISLER_MORODER_MULTISCATTER,
        RK_SHEEN_MULTISCATTER,
        RK_MICROFLAKE_SHEEN_GENERAL,
        RK_MICROFLAKE_SHEEN_MULTISCATTER
    };

    Kind        m_kind;       ///< The resource kind.
    int         m_tag;        ///< The assigned tag.
    char const  *m_url;       ///< The resource URL, NULL mapped to "".
    char const  *m_selector;  ///< The selector if any, NULL mapped to "".
    IType_texture::Shape m_tex_shape; ///< The texture shape, if applicable.
    Resource_texture_color_space m_color_space; ///< The texture color space, if applicable.

    /// Default constructor.
    Resource_tag_tuple()
    : m_kind(RK_BAD)
    , m_tag(0)
    , m_url("")
    , m_selector("")
    , m_tex_shape(IType_texture::TS_2D)
    , m_color_space()
    {}

    /// Returns true if resources of \p kind carry an explicit color space.
    static bool has_color_space(Kind kind) { return kind == RK_TEXTURE; }

    /// Constructor.
    Resource_tag_tuple(
        Kind        kind,
        char const  *url,
        char const *selector,
        int         tag,
        IValue_struct const *color_space = NULL,
        IType_texture::Shape tex_shape = IType_texture::TS_2D)
    : m_kind(kind)
    , m_tag(tag)
    , m_url(url == NULL ? "" : url)
    , m_selector(selector == NULL ? "" : selector)
    , m_tex_shape(tex_shape)
    , m_color_space()
    {
        if (has_color_space(kind)) {
            bool const valid =
                Resource_texture_color_space::for_lookup(color_space, m_color_space);
            assert(valid && "RK_TEXTURE requires a valid color-space value");
            (void)valid;
        }
    }

    Resource_tag_tuple(
        Kind                              kind,
        char const                       *url,
        char const                       *selector,
        int                               tag,
        Resource_texture_color_space const &color_space,
        IType_texture::Shape               tex_shape = IType_texture::TS_2D)
    : m_kind(kind)
    , m_tag(tag)
    , m_url(url == NULL ? "" : url)
    , m_selector(selector == NULL ? "" : selector)
    , m_tex_shape(tex_shape)
    , m_color_space(has_color_space(kind) ? color_space : Resource_texture_color_space())
    {
    }
};

/// Generic interface for generated code of a MDL Core backend.
class IGenerated_code : public
    mi::base::Interface_declare<0x73d763a2,0x8038,0x45c2,0xbb,0x71,0x3e,0xc4,0x68,0x7e,0x7e,0x0c,
    mi::base::IInterface>
{
public:
    /// The possible kinds of generated code.
    enum Kind {
        CK_DAG,         ///< Generated DAG code.
        CK_PTX,         ///< Generated cuda PTX code.
        CK_GLSL,        ///< Generated GLSL code.
        CK_HLSL,        ///< Generated HLSL code.
        CK_LLVM_IR,     ///< Generated LLVM-IR code.
        CK_EXECUTABLE   ///< Generated (native CPU) executable code.
    };

    /// Get the kind of code generated.
    ///
    /// \returns    The kind of generated code.
    virtual Kind get_kind() const = 0;

    /// Get the target language.
    ///
    /// \returns    The name of the target language for which this code was generated.
    virtual char const *get_target_language() const = 0;

    /// Check if the code contents are valid.
    virtual bool is_valid() const = 0;

    /// Access messages.
    virtual Messages const &access_messages() const = 0;
};

/// Cast to subtype or return NULL if types do not match.
template<typename T>
T *as(IGenerated_code *type) {
    return (type->get_kind() == T::s_kind) ? static_cast<T *>(type) : NULL;
}

/// Cast to subtype or return NULL if types do not match.
template<typename T>
T const *as(IGenerated_code const *type) {
    return (type->get_kind() == T::s_kind) ? static_cast<T const *>(type) : NULL;
}

/// Convert a IValue_texture::Bsdf_data_kind to a Resource_tag_tuple kind.
///
/// \param kind  the value kind
Resource_tag_tuple::Kind kind_from_bsdf_data_kind(IValue_texture::Bsdf_data_kind kind);

/// Convert a value to a Resource_tag_tuple kind.
///
/// \param val  the value
Resource_tag_tuple::Kind kind_from_value(IValue const *val);

}  // mdl
}  // mi

#endif
