#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME prod-lib-mdl_sdk)

# collect sources
set(PROJECT_SOURCES
    "mdl_sdk_factory.cpp"
    "mdl_sdk_required_modules.cpp"
    "mdl_sdk_stubs.cpp"
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    TYPE MODULE
    SOURCES ${PROJECT_SOURCES}
    EMBED_RC "mdl_sdk.rc"
    OUTPUT_NAME "mdl_sdk"
    EXPORTED_SYMBOLS mi_factory mi_neuray_factory_deprecated
    )

target_include_directories(${PROJECT_NAME}
    PUBLIC
        $<INSTALL_INTERFACE:include>
)

# customize name
set_target_properties(${PROJECT_NAME} PROPERTIES PREFIX "lib")

if(MACOSX)
    set_target_properties(${PROJECT_NAME} PROPERTIES SUFFIX ".so") # corresponding to the binary release
endif()

# target alias for the custom name
add_library(mdl_sdk ALIAS ${PROJECT_NAME})
add_library(mdl::mdl_sdk ALIAS ${PROJECT_NAME})

target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        boost
        ${LINKER_WHOLE_ARCHIVE}
        ${LINKER_START_GROUP}
        include-mi
        ${LINKER_DEPENDENCIES_API}
        ${LINKER_DEPENDENCIES_BASE}
        ${LINKER_DEPENDENCIES_IO}
        ${LINKER_DEPENDENCIES_MDL_JIT}
        ${LINKER_DEPENDENCIES_RENDER}
        ${LINKER_END_GROUP}
        llvm
        ${LINKER_NO_WHOLE_ARCHIVE}
    )

# on Linux/MacOS set rpath for plugins
if(NOT WINDOWS)

        target_add_rpath(TARGET ${PROJECT_NAME}
            BUILD_RPATHS
                ${CMAKE_BINARY_DIR}/src/shaders/plugin/dds/${CMAKE_BUILD_TYPE}
                ${CMAKE_BINARY_DIR}/src/shaders/plugin/openimageio/${CMAKE_BUILD_TYPE}
                ${CMAKE_BINARY_DIR}/src/shaders/plugin/mdl_distiller/${CMAKE_BUILD_TYPE}
                ${CMAKE_BINARY_DIR}/examples/mdl_sdk/distilling_target/${CMAKE_BUILD_TYPE}
            INSTALL_RPATHS
                "."
            )

endif()

# create installation rules
add_target_install(
    TARGET ${PROJECT_NAME}
    )

# add unit tests
add_unit_tests(POST)
