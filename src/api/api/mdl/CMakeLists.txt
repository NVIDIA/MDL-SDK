#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME api-api-mdl)

# collect sources
set(PROJECT_HEADERS
    "../mdl/mdl_mdl_compiler_impl.h"
    "../mdl/mdl_neuray_impl.h"
    "../neuray/i_neuray_transaction.h"
    "../neuray/i_neuray_db_element.h"
    "../neuray/neuray_attribute_container_impl.h"
    "../neuray/neuray_attribute_set_impl.h"
    "../neuray/neuray_attribute_set_impl_helper.h"
    "../neuray/neuray_bsdf_measurement_impl.h"
    "../neuray/neuray_class_factory.h"
    "../neuray/neuray_class_registration.h"
    "../neuray/neuray_database_impl.h"
    "../neuray/neuray_db_element_impl.h"
    "../neuray/neuray_db_element_tracker.h"
    "../neuray/neuray_debug_configuration_impl.h"
    "../neuray/neuray_export_result_ext_impl.h"
    "../neuray/neuray_expression_impl.h"
    "../neuray/neuray_extension_api_impl.h"
    "../neuray/neuray_factory_impl.h"
    "../neuray/neuray_function_call_impl.h"
    "../neuray/neuray_function_definition_impl.h"
    "../neuray/neuray_image_api_impl.h"
    "../neuray/neuray_image_impl.h"
    "../neuray/neuray_lightprofile_impl.h"
    "../neuray/neuray_logging_configuration_impl.h"
    "../neuray/neuray_material_instance_impl.h"
    "../neuray/neuray_mdl_archive_api_impl.h"
    "../neuray/neuray_mdl_backend_api_impl.h"
    "../neuray/neuray_mdl_backend_impl.h"
    "../neuray/neuray_mdl_compatibility_api_impl.h"
    "../neuray/neuray_mdl_configuration_impl.h"
    "../neuray/neuray_mdl_discovery_api_impl.h"
    "../neuray/neuray_mdl_distiller_api_impl.h"
    "../neuray/neuray_mdl_entity_resolver_impl.h"
    "../neuray/neuray_mdl_evaluator_api_impl.h"
    "../neuray/neuray_mdl_execution_context_impl.h"
    "../neuray/neuray_mdl_factory_impl.h"
    "../neuray/neuray_mdl_i18n_configuration_impl.h"
    "../neuray/neuray_mdl_impexp_api_impl.h"
    "../neuray/neuray_mdl_module_builder_impl.h"
    "../neuray/neuray_mdl_module_transformer_impl.h"
    "../neuray/neuray_mdle_api_impl.h"
    "../neuray/neuray_module_impl.h"
    "../neuray/neuray_plugin_api_impl.h"
    "../neuray/neuray_plugin_configuration_impl.h"
    "../neuray/neuray_recording_transaction.h"
    "../neuray/neuray_scheduling_configuration_impl.h"
    "../neuray/neuray_scope_impl.h"
    "../neuray/neuray_string_impl.h"
    "../neuray/neuray_texture_impl.h"
    "../neuray/neuray_transaction_impl.h"
    "../neuray/neuray_type_impl.h"
    "../neuray/neuray_type_utilities.h"
    "../neuray/neuray_value_impl.h"
    "../neuray/neuray_version_impl.h"
)

set(PROJECT_SOURCES
    "../mdl/mdl_mdl_compiler_impl.cpp"
    "../mdl/mdl_neuray_impl.cpp"
    "../neuray/neuray_attribute_container_impl.cpp"
    "../neuray/neuray_attribute_set_impl_helper.cpp"
    "../neuray/neuray_bsdf_measurement_impl.cpp"
    "../neuray/neuray_class_factory.cpp"
    "../neuray/neuray_class_registration.cpp"
    "../neuray/neuray_compiled_material_impl.cpp"
    "../neuray/neuray_database_impl.cpp"
    "../neuray/neuray_db_element_impl_base.cpp"
    "../neuray/neuray_db_element_tracker.cpp"
    "../neuray/neuray_debug_configuration_impl.cpp"
    "../neuray/neuray_export_result_ext_impl.cpp"
    "../neuray/neuray_expression_impl.cpp"
    "../neuray/neuray_extension_api_impl.cpp"
    "../neuray/neuray_factory_impl.cpp"
    "../neuray/neuray_function_call_impl.cpp"
    "../neuray/neuray_function_definition_impl.cpp"
    "../neuray/neuray_image_impl.cpp"
    "../neuray/neuray_image_api_impl.cpp"
    "../neuray/neuray_lightprofile_impl.cpp"
    "../neuray/neuray_logging_configuration_impl.cpp"
    "../neuray/neuray_material_instance_impl.cpp"
    "../neuray/neuray_mdl_archive_api_impl.cpp"
    "../neuray/neuray_mdl_backend_api_impl.cpp"
    "../neuray/neuray_mdl_backend_impl.cpp"
    "../neuray/neuray_mdl_compatibility_api_impl.cpp"
    "../neuray/neuray_mdl_configuration_impl.cpp"
    "../neuray/neuray_mdl_discovery_api_impl.cpp"
    "../neuray/neuray_mdl_distiller_api_impl.cpp"
    "../neuray/neuray_mdl_entity_resolver_impl.cpp"
    "../neuray/neuray_mdl_evaluator_api_impl.cpp"
    "../neuray/neuray_mdl_execution_context_impl.cpp"
    "../neuray/neuray_mdl_factory_impl.cpp"
    "../neuray/neuray_mdl_i18n_configuration_impl.cpp"
    "../neuray/neuray_mdl_impexp_api_impl.cpp"
    "../neuray/neuray_mdl_module_builder_impl.cpp"
    "../neuray/neuray_mdl_module_transformer_impl.cpp"
    "../neuray/neuray_mdle_api_impl.cpp"
    "../neuray/neuray_module_impl.cpp"
    "../neuray/neuray_plugin_api_impl.cpp"
    "../neuray/neuray_plugin_configuration_impl.cpp"
    "../neuray/neuray_recording_transaction.cpp"
    "../neuray/neuray_scheduling_configuration_impl.cpp"
    "../neuray/neuray_scope_impl.cpp"
    "../neuray/neuray_texture_impl.cpp"
    "../neuray/neuray_transaction_impl.cpp"
    "../neuray/neuray_type_impl.cpp"
    "../neuray/neuray_type_utilities.cpp"
    "../neuray/neuray_value_impl.cpp"
    "../neuray/neuray_version_impl.cpp"
    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    SOURCES ${PROJECT_SOURCES}
    ADDITIONAL_INCLUDE_DIRS
        "${CMAKE_CURRENT_SOURCE_DIR}/../neuray"
    )

# add dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        boost
        )
