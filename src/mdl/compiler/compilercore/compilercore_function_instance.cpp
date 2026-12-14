/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#include "pch.h"

#include "compilercore_assert.h"
#include "compilercore_function_instance.h"

namespace mi {
namespace mdl {

// Constructor from a function definition.
Function_instance::Function_instance(
    IDefinition const                 *def,
    Array_instances const             &arg_instances,
    Parameter_storage_modifiers const &param_mods,
    bool                              return_derivs,
    bool                              has_storage_spaces)
: m_key(def)
, m_req_node_index(0)
, m_array_instances(arg_instances)
, m_parameter_storage_mods(param_mods)
, m_return_derivs(return_derivs)
, m_has_storage_spaces(has_storage_spaces)
, m_kind(KI_DEFINITION)
{
    MDL_ASSERT(def->get_kind() == IDefinition::DK_FUNCTION);
}

// Constructor from a function definition.
Function_instance::Function_instance(
    IAllocator        *alloc,
    IDefinition const *def,
    bool               return_derivs,
    bool               has_storage_spaces)
: m_key(def)
, m_req_node_index(0)
, m_array_instances(alloc)
, m_parameter_storage_mods(alloc)
, m_return_derivs(return_derivs)
, m_has_storage_spaces(has_storage_spaces)
, m_kind(KI_DEFINITION)
{
    // def might be NULL for intrinsic functions
    MDL_ASSERT(
        def == NULL ||
        def->get_kind() == IDefinition::DK_FUNCTION ||
        def->get_kind() == IDefinition::DK_CONSTRUCTOR);
}

// Constructor from a lambda function.
Function_instance::Function_instance(
    IAllocator             *alloc,
    ILambda_function const *lambda,
    bool                    has_storage_spaces)
: m_key(lambda)
, m_req_node_index(0)
, m_array_instances(alloc)
, m_parameter_storage_mods(alloc)
, m_return_derivs(false)
, m_has_storage_spaces(has_storage_spaces)
, m_kind(KI_LAMBDA)
{
}

// Constructor from a requested node of a distribution function.
Function_instance::Function_instance(
    IAllocator                   *alloc,
    IDistribution_function const *dist_func,
    size_t                        req_node_index,
    bool                          has_storage_spaces)
: m_key(dist_func)
, m_req_node_index(req_node_index)
, m_array_instances(alloc)
, m_parameter_storage_mods(alloc)
, m_return_derivs(false)
, m_has_storage_spaces(has_storage_spaces)
, m_kind(KI_REQUESTED_NODE)
{
}

// Constructor from a common prototype code.
Function_instance::Function_instance(
    IAllocator *alloc,
    size_t     code,
    bool       has_storage_spaces)
: m_key(Key_t(code))
, m_req_node_index(0)
, m_array_instances(alloc)
, m_parameter_storage_mods(alloc)
, m_return_derivs(false)
, m_has_storage_spaces(has_storage_spaces)
, m_kind(KI_PROTOTYPE_CODE)
{
    // zero is reserved
    MDL_ASSERT(code != 0);
}

// Map types due to function instancing.
int Function_instance::instantiate_type_size(
    IType const *type) const
{
    IType_array const *a_type = as<IType_array>(type);
    if (a_type != NULL && !a_type->is_immediate_sized()) {
        IType_array_size const *deferred_size = a_type->get_deferred_size();
        for (size_t i = 0, n = m_array_instances.size(); i < n; ++i) {
            Array_instance const &ai = m_array_instances[i];

            if (ai.get_deferred_size() == deferred_size)
                return ai.get_immediate_size();
        }
    }
    return -1;
}

}  // mdl
}  // mi
