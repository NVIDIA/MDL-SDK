#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting example
set(PROJECT_NAME examples-mdl_sdk-distilling-target)

# collect sources
set(PROJECT_SOURCES
    "example_distilling_target.cpp"
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    TYPE EXECUTABLE
    OUTPUT_NAME "distilling_target"
    SOURCES ${PROJECT_SOURCES}
    EXAMPLE
)

# add dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        mdl::mdl_sdk
        mdl_sdk::shared
    )

# creates a user settings file to setup the debugger (visual studio only, otherwise this is a no-op)
target_create_vs_user_settings(TARGET ${PROJECT_NAME})

# create installation rules
add_target_install(
    TARGET ${PROJECT_NAME}
    DESTINATION "examples/mdl_sdk/distilling_target"
    )

if(LINUX OR MACOSX)
    target_add_rpath(
        TARGET ${PROJECT_NAME}
        BUILD_RPATHS
            ${CMAKE_BINARY_DIR}/src/prod/lib/mdl_sdk/${CMAKE_BUILD_TYPE} # libmdl_sdk.so
            "."                                                          # distilling_target_plugin.so
        INSTALL_RPATHS
            "../../../${CMAKE_INSTALL_LIBDIR}" # libmdl_sdk.so (and image plugins)
            "."                                # distilling_target_plugin.so
        )
endif()

# -------------------------------------------------------------------------------------------------
# Plugin target
# -------------------------------------------------------------------------------------------------

# name of the target and the resulting example
set(PLUGIN_PROJECT_NAME examples-mdl_sdk-distilling-target-plugin)

# generated Files
set(_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(_GENERATED_SOURCES
    ${_GENERATED_DIR}/distilling_target_plugin_rules.h
    ${_GENERATED_DIR}/distilling_target_plugin_rules.cpp
    )

# scripts/files used to generate the sources above
set(_GENERATOR_FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/distilling_target_plugin_rules.mdltl
    )

# collect sources
set(PLUGIN_PROJECT_SOURCES
    "mdl_assert.h"
    "mdl_assert.cpp"
    "distilling_target_plugin.h"
    "distilling_target_plugin.cpp"
    ${_GENERATED_SOURCES}
    ${_GENERATOR_FILES}
    )

# mark files as generated to disable the check for existence during configure
set_source_files_properties(${_GENERATED_SOURCES} PROPERTIES GENERATED TRUE)

# add the generator files to the solution
set_source_files_properties(${_GENERATOR_FILES} PROPERTIES HEADER_FILE_ONLY TRUE)
source_group("generator" FILES ${_GENERATOR_FILES})

# create target from template
create_from_base_preset(
    TARGET ${PLUGIN_PROJECT_NAME}
    TYPE MODULE
    SOURCES ${PLUGIN_PROJECT_SOURCES}
    OUTPUT_NAME "distilling_target_plugin"
    EXPORTED_SYMBOLS mi_plugin_factory
    ADDITIONAL_INCLUDE_DIRS ${_GENERATED_DIR}
    )

# customize name
set_target_properties(${PLUGIN_PROJECT_NAME} PROPERTIES PREFIX "")

if(MACOSX)
    set_target_properties(${PLUGIN_PROJECT_NAME} PROPERTIES SUFFIX ".so") # corresponding to the binary release
endif()

# add mdl and other dependencies
target_add_dependencies(TARGET ${PLUGIN_PROJECT_NAME}
    DEPENDS
        ${LINKER_WHOLE_ARCHIVE}
        ${LINKER_START_GROUP}
        mdl::mdl_sdk
        ${LINKER_END_GROUP}
        ${LINKER_NO_WHOLE_ARCHIVE}
    )

# extend to project names
get_target_property(_PROJECT_LABEL ${PROJECT_NAME} PROJECT_LABEL)
set_target_properties(${PROJECT_NAME} PROPERTIES
    PROJECT_LABEL   "${_PROJECT_LABEL} (main)"      # project name
    )
set_target_properties(${PLUGIN_PROJECT_NAME} PROPERTIES
    PROJECT_LABEL   "${_PROJECT_LABEL} (plugin)"    # project name
    )

# -------------------------------------------------------------------------------------------------
# Code Generation Step
# -------------------------------------------------------------------------------------------------

# get and run mdltlc

set(_platform_dir ${MI_PLATFORM_NAME})
if(_platform_dir STREQUAL "macosx-x86-64" OR _platform_dir STREQUAL "macosx-aarch64")
    set(_platform_dir "macosx-uni")
endif()
set(_mdltlc_path ${MDL_BASE_FOLDER}/${_platform_dir}/bin/mdltlc${CMAKE_EXECUTABLE_SUFFIX})

message(STATUS "[DEBUG] Looking for mdltlc at: ${_mdltlc_path}")
if(EXISTS ${_mdltlc_path})
    message(STATUS "[DEBUG] Found mdltlc at: ${_mdltlc_path}")
    set(mdltlc_PATH ${_mdltlc_path} CACHE FILEPATH "")
else()
    set(_mdltlc_path ${MI_OBJ}/prod/bin/mdltlc/mdltlc)
    message(STATUS "[DEBUG] Looking for mdltlc at: ${_mdltlc_path}")
    if(EXISTS ${_mdltlc_path})
        message(STATUS "[DEBUG] Found mdltlc at: ${_mdltlc_path}")
        set(mdltlc_PATH ${_mdltlc_path} CACHE FILEPATH "")
    else()
        message(STATUS "[DEBUG] Looking for mdltlc via tool dependency")
        target_add_tool_dependency(TARGET ${PLUGIN_PROJECT_NAME} TOOL mdltlc)
    endif()
endif()

file(GLOB _MDL_CORE_HEADERS ${MDL_INCLUDE_FOLDER}/mi/mdl/*)
list(SORT _MDL_CORE_HEADERS)

add_custom_command(
    OUTPUT
        ${_GENERATED_DIR}/distilling_target_plugin_rules.h
        ${_GENERATED_DIR}/distilling_target_plugin_rules.cpp
    COMMAND ${CMAKE_COMMAND} -E echo "Generate Files with mdltlc ..."
    COMMAND ${CMAKE_COMMAND} -E make_directory ${_GENERATED_DIR}
    COMMAND ${mdltlc_PATH} --generate --output-dir ${_GENERATED_DIR} ${CMAKE_CURRENT_SOURCE_DIR}/distilling_target_plugin_rules.mdltl
    DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/distilling_target_plugin_rules.mdltl
        ${_MDL_CORE_HEADERS}
    VERBATIM
    )


# create installation rules
add_target_install(
    TARGET ${PLUGIN_PROJECT_NAME}
    DESTINATION "examples/mdl_sdk/distilling_target"
    )
