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

# the opengl dependency consists of a set of packages

# assuming the find_opengl_ext script was successful
# if not, this is an error case. The corresponding project should not have been selected for build.
if(NOT MDL_ENABLE_D3D12_EXAMPLES)
    message(FATAL_ERROR "The dependency \"${__TARGET_ADD_DEPENDENCY_DEPENDS}\" for target \"${__TARGET_ADD_DEPENDENCY_TARGET}\" could not be resolved.")
else()

    # headers
    if(MDL_AGILITY_SDK_FOUND AND AGILITY_SDK_ENABLED)
        set(D3D12_INCLUDES ${MDL_DEPENDENCY_AGILITY_SDK_INCLUDE} ${MDL_DEPENDENCY_D3D12_INCLUDE})
    else()
        set(D3D12_INCLUDES ${MDL_DEPENDENCY_D3D12_INCLUDE})
    endif()

    target_include_directories(${__TARGET_ADD_DEPENDENCY_TARGET} 
        PRIVATE
            ${D3D12_INCLUDES}
            ${MDL_DEPENDENCY_DXGI_INCLUDE}
            ${MDL_DEPENDENCY_WINRT_INCLUDE}
        )

    # static library
    target_link_libraries(${__TARGET_ADD_DEPENDENCY_TARGET} 
        PRIVATE
            ${MDL_DEPENDENCY_D3D12_LIBS}
        )

    # copy runtime dependencies
    # copy system libraries only on windows, we assume the libraries are installed in a unix environment
    if(NOT __TARGET_ADD_DEPENDENCY_NO_RUNTIME_COPY AND WINDOWS)
        target_copy_to_output_dir(TARGET ${__TARGET_ADD_DEPENDENCY_TARGET}
            FILES
                ${MDL_DEPENDENCY_D3D12_SHARED}
            )
    endif()

    # copy the agility sdk
    if(MDL_AGILITY_SDK_FOUND AND AGILITY_SDK_ENABLED)
        target_copy_to_output_dir(TARGET ${__TARGET_ADD_DEPENDENCY_TARGET}
            DEST_SUBFOLDER "D3D12"
            FILES
                ${MDL_DEPENDENCY_AGILITY_SDK_SHARED}
            )
    endif()

endif()
