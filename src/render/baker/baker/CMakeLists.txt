#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME render-baker-baker)

# collect sources
set(PROJECT_HEADERS
    "baker.h"
    "i_baker.h"
    "baker_shared.h"
    )

set(PROJECT_SOURCES
    "baker.cpp"
    ${PROJECT_HEADERS}
    )

# The GPU baker is controlled by MDL_ENABLE_GPU_BAKER (declared in the top-level
# CMakeLists.txt). When ON, the baker compiles the kernel to PTX, embeds it into
# the library, and links the CUDA runtime statically. The driver is loaded on demand.
if(MDL_ENABLE_GPU_BAKER)
    list(APPEND PROJECT_HEADERS
        "baker_cuda_oss.h"
        "baker_kernel_oss_params.h"
        "texture_support_cuda.h"
        )
    list(APPEND PROJECT_SOURCES
        "baker_cuda_oss.cpp"
        )
endif()

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    SOURCES ${PROJECT_SOURCES}
)

# add dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        boost
    )

if(MDL_ENABLE_GPU_BAKER)
    # PTX compilation of the kernel — a separate object library target,
    # produced by target_add_cuda_ptx_rule from utilities.cmake.
    target_add_cuda_ptx_rule(TARGET ${PROJECT_NAME}
        CUDA_SOURCES
            "baker_kernel_oss.cu"
        FAST_MATH
        )

    # Force the PTX (and thus the embedded baker_kernel_oss_ptx.h) to rebuild
    # when the device-side headers change. CMake's CUDA header-dependency
    # scanning is unreliable on the VS/MSBuild generator, so without this an
    # edit to texture_support_cuda.h (or the shared layout/constant headers it
    # pulls in) can leave a STALE embedded kernel that disagrees with
    # baker_cuda_oss.cpp at runtime.
    set_source_files_properties("baker_kernel_oss.cu" PROPERTIES
        OBJECT_DEPENDS
            "${CMAKE_CURRENT_SOURCE_DIR}/texture_support_cuda.h;${CMAKE_CURRENT_SOURCE_DIR}/baker_kernel_oss_params.h;${CMAKE_CURRENT_SOURCE_DIR}/baker_shared.h"
        )

    # NVCC needs to see <mi/neuraylib/target_code_types.h>, which lives in
    # the public MDL include tree. The helper above doesn't add this by
    # default, so wire it explicitly onto the PTX target.
    target_include_directories(${PROJECT_NAME}_PTX PRIVATE
        ${MDL_INCLUDE_FOLDER}
        ${CMAKE_CURRENT_SOURCE_DIR}
        )

    # Embed the resulting PTX as a C unsigned-char array into a generated
    # header. The PTX file is copied into a per-config subdir of
    # ${CMAKE_CURRENT_BINARY_DIR} by the helper.
    # Resolve the Python interpreter (sets ${python_PATH}).
    target_add_tool_dependency(TARGET ${PROJECT_NAME} TOOL python)

    set(_PTX_LOC "${CMAKE_CURRENT_BINARY_DIR}/$<CONFIG>/baker_kernel_oss.ptx")
    set(GEN_PTX_HEADER "${CMAKE_CURRENT_BINARY_DIR}/baker_kernel_oss_ptx.h")
    set(BIN2C_SCRIPT   "${MDL_BASE_FOLDER}/cmake/bin2c.py")

    # DEPENDS on the device headers as well, so that editing them re-runs bin2c
    # (re-embedding the freshly recompiled PTX). Without this, an incremental
    # build on the VS generator can leave a STALE embedded kernel that no longer
    # matches baker_cuda_oss.cpp at runtime.
    add_custom_command(
        OUTPUT  "${GEN_PTX_HEADER}"
        COMMAND ${python_PATH} "${BIN2C_SCRIPT}"
                --input  "${_PTX_LOC}"
                --output "${GEN_PTX_HEADER}"
                --symbol g_baker_kernel_oss_ptx
        DEPENDS ${PROJECT_NAME}_PTX_COPY
                "${BIN2C_SCRIPT}"
                "${CMAKE_CURRENT_SOURCE_DIR}/texture_support_cuda.h"
                "${CMAKE_CURRENT_SOURCE_DIR}/baker_kernel_oss_params.h"
                "${CMAKE_CURRENT_SOURCE_DIR}/baker_shared.h"
        COMMAND_EXPAND_LISTS
        VERBATIM
        )
    target_sources(${PROJECT_NAME} PRIVATE "${GEN_PTX_HEADER}")
    add_dependencies(${PROJECT_NAME} ${PROJECT_NAME}_PTX_COPY)

    target_compile_definitions(${PROJECT_NAME} PRIVATE MDL_ENABLE_GPU_BAKER)

    target_add_dependencies(TARGET ${PROJECT_NAME}
        DEPENDS cuda
        COMPONENTS cudart_static
        )
    # for the generated baker_kernel_oss_ptx.h
    target_include_directories(${PROJECT_NAME} PRIVATE ${CMAKE_CURRENT_BINARY_DIR})
endif()
