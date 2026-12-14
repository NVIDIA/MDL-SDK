/******************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 *****************************************************************************/

// Code shared by distilling MDL SDK examples

#ifndef EXAMPLE_DISTILLING_SHARED_H
#define EXAMPLE_DISTILLING_SHARED_H

#include "example_shared.h"
#include <string>

// Create IData value
template <typename T>
mi::IData* create_value(
    mi::neuraylib::ITransaction* transaction,
    const char* type_name,
    const T& default_value)
{
    mi::base::Handle<mi::base::IInterface> value(
        transaction->create(type_name));

    mi::base::Handle<mi::IData> data(value->get_interface<mi::IData>());
    mi::set_value(data.get(), default_value);

    return data.extract();
}

// Converts the given expression to a direct_call, thereby resolving temporaries
// Returns nullptr if the passed expression is not a direct call
const mi::neuraylib::IExpression_direct_call* to_direct_call(
    const mi::neuraylib::IExpression* expr,
    const mi::neuraylib::ICompiled_material* cm)
{
    if (!expr) return nullptr;
    switch (expr->get_kind())
    {
    case mi::neuraylib::IExpression::EK_DIRECT_CALL:
        return expr->get_interface<mi::neuraylib::IExpression_direct_call>();
    case mi::neuraylib::IExpression::EK_TEMPORARY:
    {
        mi::base::Handle<const mi::neuraylib::IExpression_temporary> expr_temp(
            expr->get_interface<const mi::neuraylib::IExpression_temporary>());
        mi::base::Handle<const mi::neuraylib::IExpression_direct_call> ref_expr(
            cm->get_temporary<const mi::neuraylib::IExpression_direct_call>(
                expr_temp->get_index()));
        return ref_expr.extract();
    }
    default:
        break;
    }
    return nullptr;
}

// Returns the semantic of the function definition which corresponds to
// the given call or DS::UNKNOWN in case the expression
// is nullptr
mi::neuraylib::IFunction_definition::Semantics get_call_semantic(
    mi::neuraylib::ITransaction* transaction,
    const mi::neuraylib::IExpression_direct_call* call)
{
    if (!(call))
        return mi::neuraylib::IFunction_definition::DS_UNKNOWN;

    mi::base::Handle<const mi::neuraylib::IFunction_definition> mdl_def(
        transaction->access<const mi::neuraylib::IFunction_definition>(
            call->get_definition()));
    check_success(mdl_def.is_valid_interface());

    return mdl_def->get_semantic();
}

// Returns the argument 'argument_name' of the given call
const mi::neuraylib::IExpression_direct_call* get_argument_as_call(
    const mi::neuraylib::ICompiled_material* cm,
    const mi::neuraylib::IExpression_direct_call* call,
    const char* argument_name)
{
    if (!call) return nullptr;

    mi::base::Handle<const mi::neuraylib::IExpression_list> call_args(
        call->get_arguments());
    mi::base::Handle<const mi::neuraylib::IExpression> arg(
        call_args->get_expression(argument_name));
    return to_direct_call(arg.get(), cm);
}

// Looks up the sub expression 'path' within the compiled material
// starting at parent_call. If parent_call is nullptr,the
// material will be traversed from the root
const mi::neuraylib::IExpression_direct_call* lookup_call(
    const std::string& path,
    const mi::neuraylib::ICompiled_material* cm,
    const mi::neuraylib::IExpression_direct_call *parent_call = nullptr
)
{
    mi::base::Handle<const mi::neuraylib::IExpression_direct_call>
        result_call;

    if (parent_call == nullptr)
    {
        mi::base::Handle<const mi::neuraylib::IExpression> expr(
            cm->lookup_sub_expression(path.c_str()));
        result_call = to_direct_call(expr.get(), cm);
    }
    else
    {
        result_call = mi::base::make_handle_dup(parent_call);

        std::string remaining_path = path;
        std::size_t p = 0;
        do
        {
            std::string arg = remaining_path;
            p = remaining_path.find(".");
            if (p != std::string::npos)
            {
                arg = remaining_path.substr(0, p);
                remaining_path = remaining_path.substr(p + 1, remaining_path.size() - p - 1);
            }
            result_call = get_argument_as_call(cm, result_call.get(), arg.c_str());
            if (!result_call)
                return nullptr;
        } while (p != std::string::npos);
    }
    return result_call.extract();
}

#endif // EXAMPLE_DISTILLING_SHARED_H
