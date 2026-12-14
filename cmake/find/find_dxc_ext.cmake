#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

function(FIND_DXC_EXT)

    find_package(directx-dxc CONFIG QUIET)
    if(NOT directx-dxc_FOUND)
        set(MDL_DXC_FOUND OFF CACHE INTERNAL "")
        return()
    endif()

    if(NOT TARGET Microsoft::DirectXShaderCompiler OR NOT TARGET Microsoft::DXIL)
        message(FATAL_ERROR "The directx-dxc package does not provide the expected DXC targets.")
    endif()

    get_target_property(_DXC_INCLUDE Microsoft::DirectXShaderCompiler INTERFACE_INCLUDE_DIRECTORIES)

    # The package may specify imported paths for individual configurations only.
    get_target_property(_DXC_LIBS Microsoft::DirectXShaderCompiler IMPORTED_IMPLIB)
    if(NOT _DXC_LIBS)
        get_target_property(_DXC_LIBS Microsoft::DirectXShaderCompiler IMPORTED_IMPLIB_RELEASE)
    endif()
    if(NOT _DXC_LIBS)
        get_target_property(_DXC_LIBS Microsoft::DirectXShaderCompiler IMPORTED_IMPLIB_DEBUG)
    endif()

    set(_DXC_SHARED "")
    foreach(_DXC_TARGET Microsoft::DirectXShaderCompiler Microsoft::DXIL)
        get_target_property(_DXC_DLL ${_DXC_TARGET} IMPORTED_LOCATION)
        if(NOT _DXC_DLL)
            get_target_property(_DXC_DLL ${_DXC_TARGET} IMPORTED_LOCATION_RELEASE)
        endif()
        if(NOT _DXC_DLL)
            get_target_property(_DXC_DLL ${_DXC_TARGET} IMPORTED_LOCATION_DEBUG)
        endif()
        list(APPEND _DXC_SHARED "${_DXC_DLL}")
    endforeach()

    foreach(_DXC_PATH ${_DXC_INCLUDE} ${_DXC_LIBS} ${_DXC_SHARED})
        if(NOT EXISTS "${_DXC_PATH}")
            message(FATAL_ERROR "The dependency \"DirectX Shader Compiler\" could not be resolved. The following path does not exist: \"${_DXC_PATH}\".")
        endif()
    endforeach()

    # store paths that are later used
    set(MDL_DEPENDENCY_DXC_INCLUDE ${_DXC_INCLUDE} CACHE INTERNAL "DXC includes")
    set(MDL_DEPENDENCY_DXC_SHARED ${_DXC_SHARED} CACHE INTERNAL "DXC shared libs")
    set(MDL_DEPENDENCY_DXC_LIBS ${_DXC_LIBS} CACHE INTERNAL "DXC libs")
    set(MDL_DXC_FOUND ON CACHE INTERNAL "")

    if(MDL_LOG_DEPENDENCIES)
        message(STATUS "[INFO] MDL_DEPENDENCY_DXC_INCLUDE:               ${MDL_DEPENDENCY_DXC_INCLUDE}")
        message(STATUS "[INFO] MDL_DEPENDENCY_DXC_LIBS:                  ${MDL_DEPENDENCY_DXC_LIBS}")
        message(STATUS "[INFO] MDL_DEPENDENCY_DXC_SHARED:                ${MDL_DEPENDENCY_DXC_SHARED}")
    endif()

endfunction()
