#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

if(NOT MDL_BUILD_SDK)
    return()
endif()

add_subdirectory(${MDL_SRC_FOLDER}/io/image/image)
add_subdirectory(${MDL_SRC_FOLDER}/io/scene/bsdf_measurement)
add_subdirectory(${MDL_SRC_FOLDER}/io/scene/lightprofile)
add_subdirectory(${MDL_SRC_FOLDER}/io/scene/mdl_elements)
add_subdirectory(${MDL_SRC_FOLDER}/io/scene/dbimage)
add_subdirectory(${MDL_SRC_FOLDER}/io/scene/scene)
add_subdirectory(${MDL_SRC_FOLDER}/io/scene/texture)

set(LINKER_DEPENDENCIES_IO
    io-image-image
    io-scene-bsdf_measurement
    io-scene-dbimage
    io-scene-lightprofile
    io-scene-mdl_elements
    io-scene-scene
    io-scene-texture
    CACHE INTERNAL "" FORCE)
