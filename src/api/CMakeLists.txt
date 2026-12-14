#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

if(NOT MDL_BUILD_SDK)
    return()
endif()

add_subdirectory(${MDL_SRC_FOLDER}/api/api/mdl)

set(LINKER_DEPENDENCIES_API
    api-api-mdl
    CACHE INTERNAL "" FORCE)
