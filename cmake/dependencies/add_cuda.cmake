#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

# -------------------------------------------------------------------------------------------------
# script expects the following variables:
# - __TARGET_ADD_DEPENDENCY_TARGET
# - __TARGET_ADD_DEPENDENCY_DEPENDS
# - __TARGET_ADD_DEPENDENCY_COMPONENTS
# - __TARGET_ADD_DEPENDENCY_NO_RUNTIME_COPY
# - __TARGET_ADD_DEPENDENCY_NO_LINKING
# -------------------------------------------------------------------------------------------------

# assuming the find_cuda_ext script was successful
# if not, this is an error case. The corresponding project should not have been selected for build.
if(NOT (MDL_ENABLE_CUDA_EXAMPLES OR MDL_ENABLE_GPU_BAKER))
    message(FATAL_ERROR "The dependency \"${__TARGET_ADD_DEPENDENCY_DEPENDS}\" for target \"${__TARGET_ADD_DEPENDENCY_TARGET}\" could not be resolved.")
else()

    # headers
    target_include_directories(${__TARGET_ADD_DEPENDENCY_TARGET}
        PRIVATE
            ${MDL_DEPENDENCY_CUDA_INCLUDE}
        )

    if(NOT __TARGET_ADD_DEPENDENCY_NO_LINKING)
        # The component "cudart_static" causes only the static runtime to be linked, in its absence
        # the static runtime and the dynamic driver library are linked.
        if(__TARGET_ADD_DEPENDENCY_COMPONENTS STREQUAL "cudart_static")
            set(_CUDA_LINK_LIBS ${MDL_DEPENDENCY_CUDART_STATIC_LIBS})
        elseif(__TARGET_ADD_DEPENDENCY_COMPONENTS)
            message(FATAL_ERROR "Unsupported CUDA components: ${__TARGET_ADD_DEPENDENCY_COMPONENTS}")
        else()
            set(_CUDA_LINK_LIBS ${MDL_DEPENDENCY_CUDA_LIBS})
        endif()
        if(WINDOWS)
            target_link_libraries(${__TARGET_ADD_DEPENDENCY_TARGET}
                PRIVATE
                    ${_CUDA_LINK_LIBS}
                )
        else()
            target_link_libraries(${__TARGET_ADD_DEPENDENCY_TARGET}
                PRIVATE
                    ${LINKER_NO_AS_NEEDED}
                    ${_CUDA_LINK_LIBS}
                    ${LINKER_AS_NEEDED}
                )
        endif()
    endif()
endif()
