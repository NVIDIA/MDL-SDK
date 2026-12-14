#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME prod-lib-mdl_sdk)

function(CREATE_UNIT_TEST_TEMPLATE)
    set(options USES_IDIFF)
    set(oneValueArgs NAME)
    set(multiValueArgs LINK_LIBRARIES)
    cmake_parse_arguments(CREATE_UNIT_TEST_TEMPLATE "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if(CREATE_UNIT_TEST_TEMPLATE_USES_IDIFF)
        set(_USES_IDIFF "USES_IDIFF")
    endif()

    create_unit_test(
        NAME
            ${CREATE_UNIT_TEST_TEMPLATE_NAME}
        SOURCES
            ../../neuray/${CREATE_UNIT_TEST_TEMPLATE_NAME}.cpp
        HEADERS
            ../../neuray/test_shared.h
            ../../neuray/test_shared_mdl.h
        DEPENDS
            boost
        LINK_LIBRARIES
            ${CREATE_UNIT_TEST_TEMPLATE_LINK_LIBRARIES}
        # Not all tests need all runtime dependencies.
        RUNTIME_DEPENDS
            prod-lib-mdl_sdk
            shaders-plugin-dds
            shaders-plugin-mdl_distiller
            shaders-plugin-openimageio
        # Not all tests need all paths.
        LIBRARY_PATHS
            ${CMAKE_CURRENT_BINARY_DIR}/..
            ${CMAKE_CURRENT_BINARY_DIR}/../../../../shaders/plugin/dds
            ${CMAKE_CURRENT_BINARY_DIR}/../../../../shaders/plugin/mdl_distiller
            ${CMAKE_CURRENT_BINARY_DIR}/../../../../shaders/plugin/openimageio
        ${_USES_IDIFF}
        )
endfunction()

# add unit tests using the template
create_unit_test_template(NAME test_class_factory)
create_unit_test_template(NAME test_db_elements)
create_unit_test_template(NAME test_distilled_scene_data)
create_unit_test_template(NAME test_icompiled_material USES_IDIFF)
create_unit_test_template(NAME test_idatabase)
create_unit_test_template(NAME test_idebug_configuration)
create_unit_test_template(NAME test_ifactory)
create_unit_test_template(NAME test_i18n)
create_unit_test_template(NAME test_iimage)
create_unit_test_template(NAME test_ilogging_configuration)
create_unit_test_template(NAME test_imdl_configuration)
create_unit_test_template(NAME test_imodule_advanced)
create_unit_test_template(NAME test_imodule_basics)
create_unit_test_template(NAME test_imodule_creation)
create_unit_test_template(NAME test_ineuray)
create_unit_test_template(NAME test_iplugin_configuration)
create_unit_test_template(NAME test_iscope)
create_unit_test_template(NAME test_ischeduling_configuration)
create_unit_test_template(NAME test_itransaction)
create_unit_test_template(NAME test_mdl_decl_struct)
create_unit_test_template(NAME test_neuray_factory)
create_unit_test_template(NAME test_set_get)
create_unit_test_template(NAME test_types)
create_unit_test_template(NAME test_types_array)
create_unit_test_template(NAME test_types_compound)
create_unit_test_template(NAME test_types_enum)
create_unit_test_template(NAME test_types_map)
create_unit_test_template(NAME test_types_structure)

# add unit tests via Python scripts
target_add_tool_dependency(TARGET prod-lib-mdl_sdk-test_types_at_api_boundary TOOL python)
add_test(
    NAME prod-lib-mdl_sdk-test_types_at_api_boundary
    COMMAND
        ${python_PATH}
        ${MDL_SRC_FOLDER}/prod/lib/neuray/test_types_at_api_boundary.py
        ${MDL_INCLUDE_FOLDER}
        ${MDL_SRC_FOLDER}/prod/lib/neuray/test_types_at_api_boundary.txt
)
set_property(
    TEST prod-lib-mdl_sdk-test_types_at_api_boundary
    PROPERTY LABELS "unit_test"
)

target_add_tool_dependency(TARGET prod-lib-mdl_sdk-test_unique_IIDs TOOL python)
add_test(
    NAME prod-lib-mdl_sdk-test_unique_IIDs
    COMMAND
        ${python_PATH}
        ${MDL_SRC_FOLDER}/prod/lib/neuray/test_unique_IIDs.py
        ${MDL_SRC_FOLDER}
)
set_property(
    TEST prod-lib-mdl_sdk-test_unique_IIDs
    PROPERTY LABELS "unit_test"
)
