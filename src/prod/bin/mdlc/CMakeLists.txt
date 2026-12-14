#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME prod-bin-mdlc)

# collect sources
set(PROJECT_HEADERS
    "getopt.h"
    "mdlc.h"
    "search_path.h"
    )

set(PROJECT_SOURCES
    "mdlc.cpp"
    "getopt.cpp"
    "search_path.cpp"
    "main.cpp"
    ${PROJECT_HEADERS}
    )

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    TYPE EXECUTABLE
    OUTPUT_NAME "mdlc"
    EMBED_RC "../../../base/system/main/mdl_core_sdk.rc"
    SOURCES ${PROJECT_SOURCES}
)

# add mdl and other dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        boost
        llvm
        ${LINKER_START_GROUP}
        mdl-compiler-compilercore
        mdl-compiler-compiler_hlsl
        mdl-codegenerators-generator_dag
        mdl-codegenerators-generator_code
        mdl-runtime
        mdl-no_jit-generator_stub
        base-lib-libzip
        base-lib-zlib
        base-system-version
        ${LINKER_END_GROUP}
    )

# create installation rules
add_target_install(
    TARGET ${PROJECT_NAME}
    )
