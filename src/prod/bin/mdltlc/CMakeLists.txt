#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_LIB_NAME prod-bin-mdltlclib)
set(PROJECT_BIN_NAME prod-bin-mdltlc)

# generated Files
set(_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(_GENERATED_SOURCES
    ${_GENERATED_DIR}/mdltl_enum_names.i
    ${_GENERATED_DIR}/mdltlc_module.cpp
    ${_GENERATED_DIR}/mdltlc_module.h
    )

# collect sources
set(PROJECT_LIB_HEADERS
    "getopt.h"
    "mdltlc_analysis.h"
    "mdltlc_codegen.h"
    "mdltlc_compilation_unit.h"
    "mdltlc_compiler.h"
    "mdltlc_compiler_options.h"
    "mdltlc_env.h"
    "mdltlc_exprs.h"
    "mdltlc_expr_walker.h"
    "mdltlc.h"
    "mdltlc_locations.h"
    "mdltlc_message.h"
    "mdltlc_parser_rd.h"
    "mdltlc_pprint.h"
    "mdltlc_rules.h"
    "mdltlc_symbols.h"
    "mdltlc_types.h"
    "mdltlc_values.h"
    )

set(PROJECT_LIB_SOURCES
    "getopt.cpp"
    "mdltlc_analysis.cpp"
    "mdltlc_codegen.cpp"
    "mdltlc_compilation_unit.cpp"
    "mdltlc_compiler.cpp"
    "mdltlc_compiler_options.cpp"
    "mdltlc.cpp"
    "mdltlc_env.cpp"
    "mdltlc_tc.cpp"
    "mdltlc_exprs.cpp"
    "mdltlc_expr_walker.cpp"
    "mdltlc_message.cpp"
    "mdltlc_parser_rd.cpp"
    "mdltlc_pprint.cpp"
    "mdltlc_rules.cpp"
    "mdltlc_symbols.cpp"
    "mdltlc_types.cpp"
    "mdltlc_values.cpp"
    ${_GENERATED_SOURCES}
    ${PROJECT_LIB_HEADERS}
    )

set(PROJECT_BIN_SOURCES
    "main.cpp"
    )

# mark files as generated to disable the check for existence during configure
set_source_files_properties(${_GENERATED_SOURCES} PROPERTIES GENERATED TRUE)

# create mdltlc library target from template
create_from_base_preset(
    TARGET ${PROJECT_LIB_NAME}
    TYPE STATIC
    OUTPUT_NAME "libmdltlc"
    SOURCES ${PROJECT_LIB_SOURCES}
    ADDITIONAL_INCLUDE_DIRS ${_GENERATED_DIR}
)

# add mdl and other dependencies
target_add_dependencies(TARGET ${PROJECT_LIB_NAME}
    DEPENDS
        ${LINKER_START_GROUP}
        mdl-compiler-compilercore
        mdl-codegenerators-generator_dag
        mdl-codegenerators-generator_code
        mdl-runtime
        mdl-no_jit-generator_stub
        ${LINKER_DEPENDENCIES_BASE_WITHOUT_BASE_DATA}
        ${LINKER_END_GROUP}
    )

# create mdltlc binary target from template
create_from_base_preset(
    TARGET ${PROJECT_BIN_NAME}
    TYPE EXECUTABLE
    OUTPUT_NAME "mdltlc"
    EMBED_RC "../../../base/system/main/mdl_core_sdk.rc"
    SOURCES ${PROJECT_BIN_SOURCES}
)

# add  dependencies to mdltlc binary
target_add_dependencies(TARGET ${PROJECT_BIN_NAME}
    DEPENDS
        base-system-version
        prod-bin-mdltlclib
    )

# extend to project names
get_target_property(_PROJECT_LABEL ${PROJECT_BIN_NAME} PROJECT_LABEL)
set_target_properties(${PROJECT_BIN_NAME} PROPERTIES
    PROJECT_LABEL   "${_PROJECT_LABEL} (main)"      # project name
    )
set_target_properties(${PROJECT_LIB_NAME} PROPERTIES
    PROJECT_LABEL   "${_PROJECT_LABEL} (lib)"       # project name
    )

# -------------------------------------------------------------------------------------------------
# Code Generation Step
# -------------------------------------------------------------------------------------------------

set(_STANDARD_MDL
    ${MDL_SRC_FOLDER}/shaders/mdl/nvidia/distilling_support.mdl
    )

target_add_tool_dependency(TARGET ${PROJECT_LIB_NAME} TOOL python)
add_custom_command(
    OUTPUT
        ${_GENERATED_DIR}/mdltl_enum_names.i
        ${_GENERATED_DIR}/mdltlc_module.cpp
        ${_GENERATED_DIR}/mdltlc_module.h
    COMMAND ${CMAKE_COMMAND} -E echo "Generate Standard Module Header ..."
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_GENERATED_DIR}
    COMMAND ${python_PATH} ${MDL_SRC_FOLDER}/mdl/compiler/compilercore/generate_stdmodule.py -E P4ssW0rT -e -d ${_GENERATED_DIR}/mdltlc_module.cpp ${_STANDARD_MDL}
    COMMAND ${python_PATH} ${CMAKE_CURRENT_SOURCE_DIR}/gen_mdltl_enum_names.py ${MDL_INCLUDE_FOLDER} ${_GENERATED_DIR}/mdltl_enum_names.i
    DEPENDS
        ${MDL_SRC_FOLDER}/mdl/compiler/compilercore/generate_stdmodule.py
        ${CMAKE_CURRENT_SOURCE_DIR}/gen_mdltl_enum_names.py
        ${_STANDARD_MDL}
        ${MDL_INCLUDE_FOLDER}/mi/mdl/mdl_expressions.h
        ${MDL_INCLUDE_FOLDER}/mi/mdl/mdl_definitions.h
    VERBATIM
    )
# create installation rules
add_target_install(
    TARGET ${PROJECT_BIN_NAME}
    )


# add unit tests
add_unit_tests(POST)
