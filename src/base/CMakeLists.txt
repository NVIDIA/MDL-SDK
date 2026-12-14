#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# modules required by the MDL Core API and MDLC
add_subdirectory(${MDL_SRC_FOLDER}/base/lib/libzip)
add_subdirectory(${MDL_SRC_FOLDER}/base/lib/zlib)
add_subdirectory(${MDL_SRC_FOLDER}/base/system/version)

if(NOT MDL_BUILD_SDK)
    return()
endif()

# modules for the MDL SDK
add_subdirectory(${MDL_SRC_FOLDER}/base/data/attr)
add_subdirectory(${MDL_SRC_FOLDER}/base/data/db)
add_subdirectory(${MDL_SRC_FOLDER}/base/data/dblight)
add_subdirectory(${MDL_SRC_FOLDER}/base/data/idata)
add_subdirectory(${MDL_SRC_FOLDER}/base/data/serial)
add_subdirectory(${MDL_SRC_FOLDER}/base/data/thread_pool)
add_subdirectory(${MDL_SRC_FOLDER}/base/hal/disk)
add_subdirectory(${MDL_SRC_FOLDER}/base/hal/hal)
add_subdirectory(${MDL_SRC_FOLDER}/base/hal/host)
add_subdirectory(${MDL_SRC_FOLDER}/base/hal/link)
add_subdirectory(${MDL_SRC_FOLDER}/base/hal/thread)
add_subdirectory(${MDL_SRC_FOLDER}/base/hal/time)
add_subdirectory(${MDL_SRC_FOLDER}/base/lib/config)
add_subdirectory(${MDL_SRC_FOLDER}/base/lib/log)
add_subdirectory(${MDL_SRC_FOLDER}/base/lib/mem)
add_subdirectory(${MDL_SRC_FOLDER}/base/lib/path)
add_subdirectory(${MDL_SRC_FOLDER}/base/lib/plug)
add_subdirectory(${MDL_SRC_FOLDER}/base/lib/tinyxml2)
add_subdirectory(${MDL_SRC_FOLDER}/base/util/registry)
add_subdirectory(${MDL_SRC_FOLDER}/base/util/string_utils)
add_subdirectory(${MDL_SRC_FOLDER}/base/system/main)
add_subdirectory(${MDL_SRC_FOLDER}/base/system/stlext)
add_subdirectory(${MDL_SRC_FOLDER}/base/system/test)

set(LINKER_DEPENDENCIES_BASE
    base-data-attr
    base-data-db
    base-data-dblight
    base-data-idata
    base-data-serial
    base-data-thread_pool
    base-hal-disk
    base-hal-hal
    base-hal-host
    base-hal-link
    base-hal-thread
    base-hal-time
    base-lib-config
    base-lib-libzip
    base-lib-log
    base-lib-mem
    base-lib-path
    base-lib-plug
    base-lib-tinyxml2
    base-lib-zlib
    base-util-string_utils
    base-util-registry
    base-system-main
    base-system-stlext
    base-system-version
    )

if(MDL_ENABLE_GPU_BAKER)
    add_subdirectory(${MDL_SRC_FOLDER}/base/lib/nvcuda)
    list(APPEND LINKER_DEPENDENCIES_BASE base-lib-nvcuda)
endif()

set(LINKER_DEPENDENCIES_BASE ${LINKER_DEPENDENCIES_BASE}
    CACHE INTERNAL "" FORCE)

set(_LINKER_DEPENDENCIES_BASE_WITHOUT_BASE_DATA ${LINKER_DEPENDENCIES_BASE})
list(FILTER _LINKER_DEPENDENCIES_BASE_WITHOUT_BASE_DATA EXCLUDE REGEX base-data-)

set(LINKER_DEPENDENCIES_BASE_WITHOUT_BASE_DATA
    ${_LINKER_DEPENDENCIES_BASE_WITHOUT_BASE_DATA}
    CACHE INTERNAL "" FORCE)
