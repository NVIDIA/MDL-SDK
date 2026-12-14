#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME io-scene-mdl_elements)

function(CREATE_UNIT_TEST_TEMPLATE)
    set(options JIT)
    set(oneValueArgs NAME)
    set(multiValueArgs)
    cmake_parse_arguments(CREATE_UNIT_TEST_TEMPLATE "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

    if(CREATE_UNIT_TEST_TEMPLATE_JIT)
        set(_JIT_OR_NO_JIT ${LINKER_DEPENDENCIES_MDL_JIT})
        set(_LLVM_OR_NO_LLVM llvm)
    else()
        set(_JIT_OR_NO_JIT ${LINKER_DEPENDENCIES_MDL_NO_JIT})
        set(_LLVM_OR_NO_LLVM "")
    endif()

    create_unit_test(
        NAME
            ${CREATE_UNIT_TEST_TEMPLATE_NAME}
        SOURCES
            ../${CREATE_UNIT_TEST_TEMPLATE_NAME}.cpp
        HEADERS
            ../test_shared.h
        DEPENDS
            ${LINKER_START_GROUP}
            ${LINKER_DEPENDENCIES_IO}
            ${_JIT_OR_NO_JIT}
            ${LINKER_DEPENDENCIES_BASE}
            ${LINKER_END_GROUP}
            ${_LLVM_OR_NO_LLVM}
            boost
        # Only used ty test_misc.
        RUNTIME_DEPENDS
            shaders-plugin-openimageio
        # Only used ty test_misc.
        LIBRARY_PATHS
            ${CMAKE_CURRENT_BINARY_DIR}/../../../../shaders/plugin/openimageio
        )
endfunction()

# add unit tests
create_unit_test_template(NAME test_dag_importer)
create_unit_test_template(NAME test_types)
create_unit_test_template(NAME test_values)
create_unit_test_template(NAME test_expressions)
create_unit_test_template(NAME test_misc JIT)
