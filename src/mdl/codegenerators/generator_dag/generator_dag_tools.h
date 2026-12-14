/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

#ifndef MDL_GENERATOR_DAG_TOOLS_H
#define MDL_GENERATOR_DAG_TOOLS_H

#include "mdl/compiler/compilercore/compilercore_tools.h"
#include "generator_dag_generated_dag.h"
#include "generator_dag_lambda_function.h"

namespace mi {
namespace mdl {

template<typename T>
inline T *cast(DAG_node *node)
{
    MDL_ASSERT(node == NULL || is<T>(node));
    return static_cast<T *>(node);
}

template<typename T>
inline T const *cast(DAG_node const *node)
{
    MDL_ASSERT(node == NULL || is<T>(node));
    return static_cast<T const *>(node);
}

// An impl_cast allows casting from an Interface pointer to its (only) Implementation class.
template<>
inline Generated_code_dag const *impl_cast(IGenerated_code_dag const *t) {
    return static_cast<Generated_code_dag const *>(t);
}

// An impl_cast allows casting from an Interface pointer to its (only) Implementation class.
template<>
inline Generated_code_dag::Material_instance const *impl_cast(
    IMaterial_instance const *t)
{
    return static_cast<Generated_code_dag::Material_instance const *>(t);
}

// An impl_cast allows casting from an Interface pointer to its (only) Implementation class.
template<>
inline Lambda_function const *impl_cast(ILambda_function const *t) {
    return static_cast<Lambda_function const *>(t);
}

template<>
inline Lambda_function *impl_cast(ILambda_function *t) {
    return static_cast<Lambda_function *>(t);
}

// An impl_cast allows casting from an Interface pointer to its (only) Implementation class.
template<>
inline Distribution_function const *impl_cast(IDistribution_function const *t) {
    return static_cast<Distribution_function const *>(t);
}

template<>
inline Distribution_function *impl_cast(IDistribution_function *t) {
    return static_cast<Distribution_function *>(t);
}

/// Get the DAG signature of the array constructor.
extern inline char const *get_array_constructor_signature() { return "T[](...)"; }

/// Get the DAG signature of the ternary operator.
extern inline char const *get_ternary_operator_signature() { return "operator?(bool,<0>,<0>)"; }

/// Get the DAG signature of the array constructor without the suffix.
extern inline char const *get_array_constructor_signature_without_suffix() { return "T[]"; }

/// Get the DAG signature of the ternary operator without the suffix.
extern inline char const *get_ternary_operator_signature_without_suffix() { return "operator?"; }

/// Check if the given expression is a "simple" select.
///
/// \param expr  the expression to check
bool is_simple_select_expr(IExpression const *expr);

} // mdl
} // mi

#endif
