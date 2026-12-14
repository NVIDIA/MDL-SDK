#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# name of the target and the resulting library
set(PROJECT_NAME examples-mdl_core-shared)

# add dummy-source to create a dummy-lib
set(DUMMY_CPP ${CMAKE_CURRENT_BINARY_DIR}/generated/empty.cpp)
if(NOT EXISTS ${DUMMY_CPP})
    file(WRITE ${DUMMY_CPP} "")
endif()

# collect sources
set(PROJECT_SOURCES
    "example_shared.h"
    "example_shared.cpp"
    "example_shared_backends.h"
    "example_shared_color_space.cpp"
    "example_shared_color_space.h"
    "example_lightprofile.h"
    "example_shared_distilling.h"
    "texture_support_native.h"
    ${DUMMY_CPP}
    )

if(MDL_ENABLE_CUDA_EXAMPLES)
    list(APPEND PROJECT_SOURCES
        "example_cuda_shared.h"
        "texture_support_cuda.h"
        )
endif()

if(MDL_ENABLE_VULKAN_EXAMPLES)
    set(PROJECT_SOURCES
        ${PROJECT_SOURCES}
        "example_vulkan_shared.h"
        "example_vulkan_shared.cpp"
        )
endif()

# create target from template
create_from_base_preset(
    TARGET ${PROJECT_NAME}
    OUTPUT_NAME "shared"
    SOURCES ${PROJECT_SOURCES}
    EXAMPLE
)
add_library(mdl_core::shared ALIAS ${PROJECT_NAME})

# inject the MDL_EXAMPLES_ROOT path
target_compile_definitions(${PROJECT_NAME}
    PRIVATE
        "MDL_EXAMPLES_ROOT=\"${MDL_EXAMPLES_FOLDER}\""
    )

# add dependencies
target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        mdl::mdl_core
    NO_RUNTIME_COPY
    )

if(MDL_ENABLE_CUDA_EXAMPLES)
    target_add_dependencies(TARGET ${PROJECT_NAME}
        DEPENDS
            cuda
        NO_LINKING # Not needed yet
        NO_RUNTIME_COPY
        )
endif()

if(MDL_ENABLE_VULKAN_EXAMPLES)
    target_add_dependencies(TARGET ${PROJECT_NAME}
    DEPENDS
        glfw
        vulkan
        openimageio
    NO_RUNTIME_COPY
    )
endif()

# add include directories
target_include_directories(${PROJECT_NAME}
    INTERFACE
        # the template makes non public headers private by default
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    )
