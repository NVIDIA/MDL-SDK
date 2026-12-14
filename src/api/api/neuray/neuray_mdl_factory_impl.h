/***************************************************************************************************
 * Copyright 2026 NVIDIA Corporation. All rights reserved.
 **************************************************************************************************/

/** \file
 ** \brief Header for the IMdl_factory implementation.
 **/

#ifndef API_API_NEURAY_NEURAY_MDL_FACTORY_IMPL_H
#define API_API_NEURAY_NEURAY_MDL_FACTORY_IMPL_H

#include <mi/base/handle.h>
#include <mi/base/interface_implement.h>
#include <mi/neuraylib/imdl_factory.h>

#include <boost/core/noncopyable.hpp>

namespace mi {
namespace mdl { class IMDL; }
namespace neuraylib { class INeuray; class IMdl_execution_context; }
}

namespace MI {

namespace MDL { class Execution_context; }
namespace TEXTURE { struct Color_space; }

namespace NEURAY {

class Class_factory;

class Mdl_factory_impl
  : public mi::base::Interface_implement<mi::neuraylib::IMdl_factory>,
    public boost::noncopyable
{
public:
    /// Constructor of Mdl_factory_impl
    ///
    /// \param neuray      The neuray instance which contains this Mdl_factory_impl
    Mdl_factory_impl( mi::neuraylib::INeuray* neuray, const Class_factory* class_factory);

    /// Destructor of Library_authentication_impl
    ~Mdl_factory_impl();


    // public API methods

    mi::neuraylib::IType_factory* create_type_factory(
        mi::neuraylib::ITransaction* transaction) final;

    mi::neuraylib::IValue_factory* create_value_factory(
        mi::neuraylib::ITransaction* transaction) final;

    mi::neuraylib::IExpression_factory* create_expression_factory(
        mi::neuraylib::ITransaction* transaction) final;

    mi::neuraylib::IMdl_execution_context* create_execution_context() final;

    mi::neuraylib::IMdl_execution_context* clone(
        const mi::neuraylib::IMdl_execution_context* context) final;

    mi::neuraylib::IValue_texture* deprecated_create_texture(
        mi::neuraylib::ITransaction* transaction,
        const char* file_path,
        mi::neuraylib::IType_texture::Shape shape,
        mi::Float32 gamma,
        const char* selector,
        bool shared,
        mi::neuraylib::IMdl_execution_context* context) final;

    mi::neuraylib::IValue_texture* create_texture(
        mi::neuraylib::ITransaction* transaction,
        const char* file_path,
        mi::neuraylib::IType_texture::Shape shape,
        const mi::neuraylib::IColor_space* color_space,
        const char* selector,
        bool shared,
        mi::neuraylib::IMdl_execution_context* context) final;

    mi::neuraylib::IValue_light_profile* create_light_profile(
        mi::neuraylib::ITransaction* transaction,
        const char* file_path,
        bool shared,
        mi::neuraylib::IMdl_execution_context* context) final;

    mi::neuraylib::IValue_bsdf_measurement* create_bsdf_measurement(
        mi::neuraylib::ITransaction* transaction,
        const char* file_path,
        bool shared,
        mi::neuraylib::IMdl_execution_context* context) final;

    mi::neuraylib::IMdl_module_builder* create_module_builder(
        mi::neuraylib::ITransaction* transaction,
        const char* module_name,
        mi::neuraylib::Mdl_version min_module_version,
        mi::neuraylib::Mdl_version max_module_version,
        mi::neuraylib::IMdl_execution_context* context) final;

    mi::neuraylib::IMdl_module_transformer* create_module_transformer(
        mi::neuraylib::ITransaction* transaction,
        const char* module_name,
        mi::neuraylib::IMdl_execution_context* context) final;

    const mi::IString* get_db_module_name( const char* mdl_name) final;

    const mi::IString* get_db_definition_name( const char* mdl_name) final;

    const mi::IString* decode_name( const char* name) final;

    const mi::IString* encode_module_name( const char* name) final;

    const mi::IString* encode_function_definition_name(
        const char* name, const mi::IArray* parameter_types) const final;

    const mi::IString* encode_type_name( const char* name) const final;

    bool is_valid_mdl_identifier( const char* name) const final;

    void analyze_uniform(
        mi::neuraylib::ITransaction* transaction,
        const char* root_name,
        bool root_uniform,
        const mi::neuraylib::IExpression* query_expr,
        bool& query_result,
        mi::IString* error_path,
        mi::neuraylib::IMdl_execution_context* context) const final;

    // internal methods

    /// Starts this API component.
    ///
    /// The implementation of INeuray::start() calls the #start() method of each API component.
    /// This method performs the API component's specific part of the library start.
    ///
    /// \return 0, in case of success, -1 in case of failure.
    mi::Sint32 start();

    /// Shuts down this API component.
    ///
    /// The implementation of INeuray::shutdown() calls the #shutdown() method of each API
    /// component. This method performs the API component's specific part of the library shutdown.
    ///
    /// \return 0, in case of success, -1 in case of failure
    mi::Sint32 shutdown();

private:
    mi::neuraylib::IValue_texture* create_texture_shared(
        mi::neuraylib::ITransaction* transaction,
        const char* file_path,
        mi::neuraylib::IType_texture::Shape shape,
        const TEXTURE::Color_space& color_space,
        const char* selector,
        bool shared,
        MDL::Execution_context* context);

    mi::neuraylib::INeuray* m_neuray;
    const Class_factory* m_class_factory;
    mi::base::Handle<mi::mdl::IMDL> m_mdl;
};

} // namespace NEURAY

} // namespace MI

#endif // API_API_NEURAY_NEURAY_MDL_FACTORY_IMPL_H
