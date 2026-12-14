#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME mdl-jit-libbsdf_hsm_patch)

# collect sources
set(PROJECT_HEADERS
    "getopt.h"
    )

set(PROJECT_SOURCES
    "getopt.cpp"
    "main.cpp"
    ${PROJECT_HEADERS}
    )

# The HSM morph engine lives in the mdl-jit-hsm_xform static library; this
# executable only carries its CLI front end and links the engine from there.
# Pull in the engine's header directory.
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    TYPE EXECUTABLE
    OUTPUT_NAME "libbsdf_hsm_patch"
    SOURCES ${PROJECT_SOURCES}
    ADDITIONAL_INCLUDE_DIRS
        ${MDL_SRC_FOLDER}/mdl/jit/hsm_xform
)

# additional definitions
target_compile_definitions(${PROJECT_NAME}
    PRIVATE
        "__STDC_CONSTANT_MACROS"
        "__STDC_FORMAT_MACROS"
        "__STDC_LIMIT_MACROS"
    )

if(NOT MSVC)
    # LLVM does not use RTTI
    target_compile_options(${PROJECT_NAME}
        PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:-fno-rtti>"
        )
    target_compile_definitions(${PROJECT_NAME}
        PRIVATE
            "$<$<COMPILE_LANGUAGE:CXX>:NO_RTTI>"
        )
endif()

if(CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang")
    target_compile_options(${PROJECT_NAME}
        PRIVATE
            "-Wno-deprecated-declarations"
        )
endif()

# add dependencies
# mdl-jit-hsm_xform provides the HSM morph engine (LLVM-only); llvm supplies the
# actual LLVM libraries the engine references.
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        mdl-jit-hsm_xform
        llvm
        system
    )
