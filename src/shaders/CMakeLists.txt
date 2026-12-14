#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

if(NOT MDL_BUILD_SDK)
    return()
endif()

if(MDL_BUILD_DDS_PLUGIN)
    add_subdirectory(${MDL_SRC_FOLDER}/shaders/plugin/dds)
endif()
if(MDL_BUILD_OPENIMAGEIO_PLUGIN)
    add_subdirectory(${MDL_SRC_FOLDER}/shaders/plugin/openimageio)
endif()
add_subdirectory(${MDL_SRC_FOLDER}/shaders/plugin/mdl_distiller)
