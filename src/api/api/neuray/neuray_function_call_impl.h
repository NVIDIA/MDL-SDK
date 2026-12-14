/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the IFunction_call implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_FUNCTION_CALL_IMPL_H
#define API_API_NEURAY_NEURAY_FUNCTION_CALL_IMPL_H

#include <mi/neuraylib/ifunction_call.h>

#include "neuray_db_element_impl.h"
#include "neuray_attribute_set_impl.h"

namespace mi { namespace neuraylib { class ICompiled_material; } }

namespace MI {

namespace MDL { class Mdl_function_call; }

namespace NEURAY {

/// This class implements MDL function calls.
class Function_call_impl final
    : public Attribute_set_impl<Db_element_impl<mi::neuraylib::IFunction_call,
                                                MDL::Mdl_function_call> >
{
public:

    static DB::Element_base* create_db_element(
        mi::neuraylib::ITransaction* transaction,
        mi::Uint32 argc,
        const mi::base::IInterface* argv[]);

    static mi::base::IInterface* create_api_class(
        mi::neuraylib::ITransaction* transaction,
        mi::Uint32 argc,
        const mi::base::IInterface* argv[]);

    // public API methods (IInterface)

    const mi::base::IInterface* get_interface( const mi::base::Uuid& interface_id) const;

    mi::base::IInterface* get_interface( const mi::base::Uuid& interface_id);

    // public API methods (IScene_element)

    mi::neuraylib::Element_type get_element_type() const final;

    // public API methods (IFunction_call)

    const char* get_function_definition() const final;

    const char* get_mdl_function_definition() const final;

    bool is_declarative() const final;

    bool is_material() const final;

    const mi::neuraylib::IType* get_return_type() const final;

    mi::Size get_parameter_count() const final;

    const char* get_parameter_name( mi::Size index) const final;

    mi::Size get_parameter_index( const char* name) const final;

    const mi::neuraylib::IType_list* get_parameter_types() const final;

    const mi::neuraylib::IExpression_list* get_arguments() const final;

    mi::Sint32 set_arguments(
        const mi::neuraylib::IExpression_list* arguments) final;

    mi::Sint32 set_argument(
        mi::Size index,
        const mi::neuraylib::IExpression* argument) final;

    mi::Sint32 set_argument(
        const char* name,
        const mi::neuraylib::IExpression* argument) final;

    mi::Sint32 reset_argument( mi::Size index) final;

    mi::Sint32 reset_argument( const char* name) final;

    bool is_default() const final;

    bool is_valid( mi::neuraylib::IMdl_execution_context* context) const final;

    mi::Sint32 repair(
        mi::Uint32 flags, mi::neuraylib::IMdl_execution_context* context) final;

    // internal

    mi::neuraylib::ICompiled_material* create_compiled_material(
        mi::Uint32 flags, mi::neuraylib::IMdl_execution_context* context) const;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_FUNCTION_CALL_IMPL_H
