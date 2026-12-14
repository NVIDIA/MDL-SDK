/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 ******************************************************************************/

#include "pch.h"

#include "compilercore_builder.h"
#include "compilercore_factories.h"
#include "compilercore_symbols.h"
#include "compilercore_tools.h"
#include "compilercore_type_cache.h"

namespace mi {
namespace mdl {

/// Helper class to create build-i types for the compiler owned factory.
class Type_builder {
public:
    /// Build all builtin types.
    void build_types()
    {
        // Build categories first, structs depend on them.
        build_category_material_category();

#define BUILTIN_STRUCT_BEGIN(structname, flags)     build_struct_##structname();
#define BUILTIN_ENUM_BEGIN(enumname, flags)         build_enum_##enumname();

#include "compilercore_known_defs.h"
    }

public:
    /// Constructor.
    Type_builder(
        Type_factory &factory,
        bool         extra_types_are_uniform)
    : mod_extra(extra_types_are_uniform ? mod_uniform : IType::MK_NONE)
    , m_tf(factory)
    , m_sym_tab(*factory.get_symbol_table())
    , m_tc(factory)
    {

    }

private:
    /// Get a predefined Symbol for the given name.
    ISymbol const *get_predef_symbol(char const *name)
    {
        ISymbol const *sym = m_sym_tab.get_symbol(name);

        MDL_ASSERT(sym->get_id() < ISymbol::SYM_SHARED_NAME &&
            "symbols used in predefined types must be also predefined");
        return sym;
    }

    /// Get the predefined Symbol for a builtin struct type.
    ISymbol const *get_predef_struct_symbol(char const *name)
    {
        if (strcmp(name, "color_space") == 0) {
            return get_predef_symbol("::color_space::color_space");
        }
        return get_predef_symbol(name);
    }

// Name of the built-in ::tex::gamma_mode predefined symbol
#define ENUM_tex_gamma_mode "::tex::gamma_mode"

// Name of the built-in intensity_mode predefined symbol
#define ENUM_intensity_mode "intensity_mode"

// declare the begin of a builtin struct type.
#define BUILTIN_STRUCT_BEGIN(structname, flags)     \
    void build_struct_##structname() {              \
        IType_struct::Field fields[] = {

// declare a struct field
#define STRUCT_FIELD(classname, mod, ftype, fieldname, flags) \
    IType_struct::Field(                                      \
        m_tc.decorate_type(m_tc.ftype##_type, mod_##mod),     \
        get_predef_symbol(#fieldname)                         \
    ),

// declare the end of a builtin struct type.
#define BUILTIN_STRUCT_END(structname)                       \
        };                                                   \
                                                             \
        *const_cast<IType_struct const **>(&m_tc.structname##_type) = m_tf.insert_predef_struct( \
            get_predef_struct_symbol(#structname),           \
            fields,                                          \
            dimension_of(fields));                           \
    }

// declare the begin of a builtin enum type.
#define BUILTIN_ENUM_BEGIN(enumname, flags) \
    void build_enum_##enumname() {          \
        IType_enum::Value values[] = {

// declare a enum value
#define ENUM_VALUE(enumname, name, value, flags)             \
    IType_enum::Value(                                       \
        get_predef_symbol(#name),                            \
        value                                                \
    ),

// declare the end of a builtin struct type.
#define BUILTIN_ENUM_END(enumname)                           \
        };                                                   \
                                                             \
        *const_cast<IType_enum const **>(&m_tc.enumname##_type) = m_tf.insert_predef_enum( \
            get_predef_symbol(ENUM_##enumname),              \
            values,                                          \
            dimension_of(values));                           \
    }

#include "compilercore_known_defs.h"

    void build_category_material_category() {
        *const_cast<IStruct_category const **>(&m_tc.material_category) =
            m_tf.insert_predef_category(get_predef_symbol("material_category"));
    }
private:
    static IType::Modifier const  mod_            = IType::MK_NONE;
    static IType::Modifier const  mod_uniform     = IType::MK_UNIFORM;
    static IType::Modifier const  mod_const       = IType::MK_CONST;

    /// The meaning of the eXtra modifier.
    IType::Modifier const mod_extra;

    /// The factory we are filing up.
    Type_factory &m_tf;

    /// The symbol table of the type factory.
    Symbol_table &m_sym_tab;

    /// A local type cache.
    Type_cache m_tc;
};

// Enter all predefined types into the given type factory.
void enter_predefined_types(
    Type_factory &tf,
    bool         extra_types_are_uniform)
{
    Type_builder builder(tf, extra_types_are_uniform);

    builder.build_types();
}

} // mdl
} // mi
