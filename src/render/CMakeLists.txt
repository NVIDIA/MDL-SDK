#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

if(NOT MDL_BUILD_SDK)
    return()
endif()

add_subdirectory(${MDL_SRC_FOLDER}/render/baker/baker)
add_subdirectory(${MDL_SRC_FOLDER}/render/mdl/backends)
add_subdirectory(${MDL_SRC_FOLDER}/render/mdl/runtime)

set(LINKER_DEPENDENCIES_RENDER
    render-baker-baker
    render-mdl-backends
    render-mdl-runtime
    CACHE INTERNAL "" FORCE)
