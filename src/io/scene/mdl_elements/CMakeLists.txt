#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME io-scene-mdl_elements)

# collect sources
set(PROJECT_HEADERS
    "i_mdl_elements_annotation_definition_proxy.h"
    "i_mdl_elements_compiled_material.h"
    "i_mdl_elements_expression.h"
    "i_mdl_elements_function_call.h"
    "i_mdl_elements_function_definition.h"
    "i_mdl_elements_module.h"
    "i_mdl_elements_module_builder.h"
    "i_mdl_elements_module_transformer.h"
    "i_mdl_elements_resource_callback.h"
    "i_mdl_elements_resource_tag_tuple.h"
    "i_mdl_elements_type.h"
    "i_mdl_elements_utilities.h"
    "i_mdl_elements_value.h"
    "mdl_elements_ast_builder.h"
    "mdl_elements_detail.h"
    "mdl_elements_expression.h"
    "mdl_elements_type.h"
    "mdl_elements_utilities.h"
    "mdl_elements_value.h"
    )

set(PROJECT_SOURCES
    "mdl_elements_annotation_definition_proxy.cpp"
    "mdl_elements_ast_builder.cpp"
    "mdl_elements_compiled_material.cpp"
    "mdl_elements_detail.cpp"
    "mdl_elements_expression.cpp"
    "mdl_elements_function_call.cpp"
    "mdl_elements_function_definition.cpp"
    "mdl_elements_module.cpp"
    "mdl_elements_module_builder.cpp"
    "mdl_elements_module_transformer.cpp"
    "mdl_elements_resource_callback.cpp"
    "mdl_elements_type.cpp"
    "mdl_elements_utilities.cpp"
    "mdl_elements_value.cpp"
    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    SOURCES ${PROJECT_SOURCES}
    )

# additional definitions
target_compile_definitions(${PROJECT_NAME}
    PRIVATE
        "_USE_MATH_DEFINES" # to get M_PI
    )

# add dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        boost
    )

# add unit tests
add_unit_tests(POST)
