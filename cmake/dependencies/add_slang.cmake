#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# -------------------------------------------------------------------------------------------------
# script expects the following variables:
# - __TARGET_ADD_DEPENDENCY_TARGET
# - __TARGET_ADD_DEPENDENCY_DEPENDS
# - __TARGET_ADD_DEPENDENCY_COMPONENTS
# - __TARGET_ADD_DEPENDENCY_NO_RUNTIME_COPY
# - __TARGET_ADD_DEPENDENCY_NO_RUNTIME
# - __TARGET_ADD_DEPENDENCY_NO_LINKING
# - __TARGET_ADD_DEPENDENCY_NO_INCLUDE
# -------------------------------------------------------------------------------------------------

# the dependency consists of a set of packages

# assuming the find_* script was successful
# if not, this is an error case. The corresponding project should not have been selected for build.
if(NOT MDL_ENABLE_SLANG)
    message(FATAL_ERROR "The dependency \"${__TARGET_ADD_DEPENDENCY_DEPENDS}\" for target \"${__TARGET_ADD_DEPENDENCY_TARGET}\" could not be resolved.")
    return()
endif()

# headers
if(NOT __TARGET_ADD_DEPENDENCY_NO_INCLUDE)
    target_include_directories(${__TARGET_ADD_DEPENDENCY_TARGET}
        PRIVATE
            ${MDL_DEPENDENCY_SLANG_INCLUDE}
        )
endif()

# static library
if(NOT __TARGET_ADD_DEPENDENCY_NO_LINKING)
    target_link_libraries(${__TARGET_ADD_DEPENDENCY_TARGET}
        PRIVATE
            ${MDL_DEPENDENCY_SLANG_LIBS}
        )
endif()

# copy runtime dependencies
if(NOT __TARGET_ADD_DEPENDENCY_NO_RUNTIME_COPY)
    target_copy_to_output_dir(TARGET ${__TARGET_ADD_DEPENDENCY_TARGET}
        FILES
            ${MDL_DEPENDENCY_SLANG_SHARED}
        )
endif()

# macro
target_compile_definitions(${__TARGET_ADD_DEPENDENCY_TARGET}
    PRIVATE
        "MDL_ENABLE_SLANG"
    )
