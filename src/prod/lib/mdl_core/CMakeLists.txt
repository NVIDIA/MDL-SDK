#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME prod-lib-mdl_core)

# collect sources
set(PROJECT_SOURCES 
    "mdl_core_factory.cpp"
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    TYPE MODULE
    SOURCES ${PROJECT_SOURCES}
    EMBED_RC "mdl_core.rc"
    OUTPUT_NAME "mdl_core"
    EXPORTED_SYMBOLS mi_mdl_factory
    )

# expose public header to installed target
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
add_library(mdl_core ALIAS ${PROJECT_NAME})
add_library(mdl::mdl_core ALIAS ${PROJECT_NAME})

# add mdl and other dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        boost
        ${LINKER_WHOLE_ARCHIVE}
        ${LINKER_START_GROUP}
        include-mi
        mdl-compiler-compilercore
        mdl-compiler-compiler_glsl
        mdl-compiler-compiler_hlsl
        mdl-codegenerators-generator_dag
        mdl-codegenerators-generator_code
        mdl-runtime
        mdl-jit-generator_jit
        mdl-jit-hsm_xform
        base-lib-libzip
        base-lib-zlib
        base-system-version
        ${LINKER_END_GROUP}
        llvm
        ${LINKER_NO_WHOLE_ARCHIVE}
    )

# create installation rules
add_target_install(
    TARGET ${PROJECT_NAME}
    )

