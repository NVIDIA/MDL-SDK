#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

function(FIND_D3D12_EXT)

    if(NOT WINDOWS)
        return()
    endif()

    # make sure there is a windows kit folder set
    if(NOT CMAKE_WINDOWS_KITS_10_DIR)
        set(CMAKE_WINDOWS_KITS_10_DIR "C:/Program Files (x86)/Windows Kits/10" CACHE PATH "The specified directory is expected to contain Include/10.0.* directories, where * has to be >= 17763.")
        message(STATUS "Guessing the Windows Kit directory: ${CMAKE_WINDOWS_KITS_10_DIR}")
    endif()

    # parse version number
    if(CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION)
        STRING(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+\\.[0-9]+" _SDK_VERSION_STRING ${CMAKE_VS_WINDOWS_TARGET_PLATFORM_VERSION})
    else()
        set(_SDK_VERSION_STRING "10.0.0.0")
    endif()

    if(${_SDK_VERSION_STRING} VERSION_LESS "10.0.17763.0")
        # use the guessed windows kit folder and look for the latest version
        message(STATUS "Guessing the Windows Kit directory. If the configuration fails, try to set 'CMAKE_WINDOWS_KITS_10_DIR'. The specified directory is expected to contain Include/10.0.* directories, where * has to be >= 17763. The guessed path is '${CMAKE_WINDOWS_KITS_10_DIR}'.")
        # find the latest version
        file(GLOB _KITS RELATIVE ${CMAKE_WINDOWS_KITS_10_DIR}/Include ${CMAKE_WINDOWS_KITS_10_DIR}/Include/*)
        foreach(_KIT ${_KITS})
            message(STATUS "Found Windows 10 Kit version ${_KIT}")
            if(${_KIT} VERSION_GREATER_EQUAL ${_SDK_VERSION_STRING})
                set(_SDK_VERSION_STRING ${_KIT})
            endif()
        endforeach()

        if(${_SDK_VERSION_STRING} VERSION_LESS "10.0.17763.0")
            message(FATAL_ERROR "Windows SDK Version 10.0.17763.0 or later is required for Direct3D with ray tracing support.")
        endif()

        message(STATUS "Using Windows 10 Kit version ${_SDK_VERSION_STRING}.")
    endif()

    # Prefer the directx-dxc package when available. Otherwise use the DXC headers,
    # import library, and runtime that ship with current Windows SDKs below.
    if(EXISTS ${MDL_BASE_FOLDER}/cmake/find/find_dxc_ext.cmake)
        include(${MDL_BASE_FOLDER}/cmake/find/find_dxc_ext.cmake)
        find_dxc_ext()
    endif()
    if(NOT MDL_DXC_FOUND)
        message(STATUS "Using the DirectX Shader Compiler from the Windows SDK.")
    endif()

    # to get experimental d3d features or features that have not been released for older windows versions
    if(EXISTS ${MDL_BASE_FOLDER}/cmake/find/find_agility_sdk_ext.cmake)
        include(${MDL_BASE_FOLDER}/cmake/find/find_agility_sdk_ext.cmake)
        find_agility_sdk_ext()
        # no error handling since this is optional
    endif()

    if(NOT MDL_ENABLE_D3D12_EXAMPLES)
        message(WARNING "Examples that require D3D12 are disabled. Enable the option 'MDL_ENABLE_D3D12_EXAMPLES' and resolve the required dependencies to re-enable them.")
        return()
    endif()

    # find headers
    find_file(_D3D12_HEADER "D3d12.h"
        HINTS
            ${CMAKE_WINDOWS_KITS_10_DIR}/Include/${_SDK_VERSION_STRING}/um
        )
    get_filename_component(_D3D12_INCLUDE_DIR "${_D3D12_HEADER}" DIRECTORY)

    # DXGI Header
    find_file(_DXGI_HEADER "dxgicommon.h"
        HINTS
            ${CMAKE_WINDOWS_KITS_10_DIR}/Include/${_SDK_VERSION_STRING}/shared
        )
    get_filename_component(_DXGI_INCLUDE_DIR "${_DXGI_HEADER}" DIRECTORY)

    # WINRT Headers
    find_file(_WRL_H "wrl.h"
        HINTS
            ${CMAKE_WINDOWS_KITS_10_DIR}/Include/${_SDK_VERSION_STRING}/winrt
        )
    get_filename_component(_WINRT_INCLUDE_DIR "${_WRL_H}" DIRECTORY)

    if(NOT EXISTS ${_D3D12_INCLUDE_DIR} OR NOT EXISTS ${_DXGI_INCLUDE_DIR} OR NOT EXISTS ${_WINRT_INCLUDE_DIR} )
        message(FATAL_ERROR "The dependency \"d3d12\" could not be resolved. Please install a Windows SDK >= 10.0.17763.0 and/or specify CMAKE_WINDOWS_KITS_10_DIR. Alternatively, you can disable the option 'MDL_ENABLE_D3D12_EXAMPLES'.")
    endif()

    # libs
    string(REPLACE "Windows Kits/10/Include" "Windows Kits/10/lib" _D3D12_LIBRARY_DIR ${_D3D12_INCLUDE_DIR})
    set(_D3D12_LIBRARY_DIR ${_D3D12_LIBRARY_DIR}/x64)
    set(_D3D12_LIBS 
        ${_D3D12_LIBRARY_DIR}/d3d12.lib
        ${_D3D12_LIBRARY_DIR}/dxgi.lib
        ${_D3D12_LIBRARY_DIR}/dxguid.lib
        ${_D3D12_LIBRARY_DIR}/D3DCompiler.lib
    )

    foreach(_LIB ${_D3D12_LIBS})
        if(NOT EXISTS ${_LIB})
            message(STATUS "D3D12_INCLUDE_DIR: ${_D3D12_INCLUDE_DIR}")
            message(STATUS "DXGI_INCLUDE_DIR: ${_DXGI_INCLUDE_DIR}")
            message(STATUS "D3D12_LIBRARY_DIR: ${_D3D12_LIBRARY_DIR}")
            message(FATAL_ERROR "The dependency \"d3d12\" could not be resolved. The following library does not exist: \"${_LIB}\". To continue without D3D12, you can disable the option 'MDL_ENABLE_D3D12_EXAMPLES'.")
        endif()   
    endforeach()

    # runtime libraries
    string(REPLACE "Windows Kits/10/lib" "Windows Kits/10/bin" _D3D12_BIN_DIR ${_D3D12_LIBRARY_DIR})
    string(REPLACE "/um/x64" "/x64" _D3D12_BIN_DIR ${_D3D12_BIN_DIR})

    # use DXC from the package when available
    if(MDL_DXC_FOUND)
        set(_D3D12_INCLUDE_DIR   ${MDL_DEPENDENCY_DXC_INCLUDE} ${_D3D12_INCLUDE_DIR})
        set(_D3D12_SHARED   ${MDL_DEPENDENCY_DXC_SHARED})
        set(_D3D12_LIBS   ${MDL_DEPENDENCY_DXC_LIBS} ${_D3D12_LIBS})
    else()
        # Keep the runtime paired with the Windows SDK import library. Without
        # NO_DEFAULT_PATH, CMake may accidentally select a different DXC from
        # another SDK on PATH (for example Vulkan).
        find_file(_DX_COMPILER_DLL "dxcompiler.dll"
            PATHS ${_D3D12_BIN_DIR} $ENV{WINDIR}/System32
            NO_DEFAULT_PATH)
        find_file(_DX_IL_DLL "dxil.dll"
            PATHS ${_D3D12_BIN_DIR} $ENV{WINDIR}/System32
            NO_DEFAULT_PATH)
        set(_D3D12_SHARED ${_DX_COMPILER_DLL})
        # In newer Windows SDKs, dxil.dll does not exist anymore, because the
        # validator is now included in dxcompiler.dll.
        if(_DX_IL_DLL)
            list(APPEND _D3D12_SHARED ${_DX_IL_DLL})
        endif()
        set(_D3D12_LIBS ${_D3D12_LIBS} ${_D3D12_LIBRARY_DIR}/dxcompiler.lib)
    endif()

    # check if all files and folders we specified exist
    foreach(_SHARED ${_D3D12_INCLUDE_DIR} ${_D3D12_SHARED} ${_D3D12_LIBS})
        if(NOT EXISTS ${_SHARED})
            message(FATAL_ERROR "The dependency \"d3d12\" could not be resolved. The following library does not exist: \"${_SHARED}\". To continue without D3D12, you can disable the option 'MDL_ENABLE_D3D12_EXAMPLES'.")
        endif()   
    endforeach()

    # store paths that are later used in the add_d3d12.cmake
    set(MDL_DEPENDENCY_D3D12_INCLUDE ${_D3D12_INCLUDE_DIR} CACHE INTERNAL "d3d12 headers")
    set(MDL_DEPENDENCY_DXGI_INCLUDE ${_DXGI_INCLUDE_DIR} CACHE INTERNAL "dxgi headers")
    set(MDL_DEPENDENCY_WINRT_INCLUDE ${_WINRT_INCLUDE_DIR} CACHE INTERNAL "winrt headers")
    set(MDL_DEPENDENCY_D3D12_LIBS ${_D3D12_LIBS} CACHE INTERNAL "d3d12 libs")
    set(MDL_DEPENDENCY_D3D12_SHARED ${_D3D12_SHARED} CACHE INTERNAL "d3d12 shared libs")

    if(MDL_LOG_DEPENDENCIES)
        message(STATUS "[INFO] MDL_DEPENDENCY_D3D12_INCLUDE:             ${MDL_DEPENDENCY_D3D12_INCLUDE}")
        message(STATUS "[INFO] MDL_DEPENDENCY_DXGI_INCLUDE:              ${MDL_DEPENDENCY_DXGI_INCLUDE}")
        message(STATUS "[INFO] MDL_DEPENDENCY_WINRT_INCLUDE:             ${MDL_DEPENDENCY_WINRT_INCLUDE}")
        message(STATUS "[INFO] MDL_DEPENDENCY_D3D12_LIBS:                ${MDL_DEPENDENCY_D3D12_LIBS}")
        message(STATUS "[INFO] MDL_DEPENDENCY_D3D12_SHARED:              ${MDL_DEPENDENCY_D3D12_SHARED}")
    endif()

endfunction()
