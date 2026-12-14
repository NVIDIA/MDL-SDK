#*****************************************************************************
# Copyright 2026 NVIDIA Corporation. All rights reserved.
#*****************************************************************************

function(FIND_SLANG_EXT)

    set(SLANG_DIR "NOT-SPECIFIED" CACHE PATH "Path to a downloaded and extracted Slang pre-built package.")

    # check if the dependencies are available, if not disable
    #-----------------------------------------------------------------------------------------------
    if(NOT EXISTS ${SLANG_DIR})
        message(FATAL_ERROR "The dependency \"Slang\" could not be resolved. Please specify 'SLANG_DIR' or disable 'MDL_ENABLE_SLANG'")
        return()
    endif()

    # collect information required for the build
    #-----------------------------------------------------------------------------------------------

    # set include dir
    set(_SLANG_INCLUDE ${SLANG_DIR})
    
    # set libs
    set(_SLANG_LIBS
        ${SLANG_DIR}/bin/windows-x64/release/${CMAKE_STATIC_LIBRARY_PREFIX}slang${CMAKE_STATIC_LIBRARY_SUFFIX}
    )

    # set shared libs
    set(_SLANG_SHARED
        ${SLANG_DIR}/bin/windows-x64/release/${CMAKE_SHARED_LIBRARY_PREFIX}slang${CMAKE_SHARED_LIBRARY_SUFFIX}
    )
    
    # store paths that are later used in the add_slang.cmake
    set(MDL_DEPENDENCY_SLANG_INCLUDE ${_SLANG_INCLUDE} CACHE INTERNAL "slang headers" FORCE)
    set(MDL_DEPENDENCY_SLANG_LIBS ${_SLANG_LIBS} CACHE INTERNAL "slang libs" FORCE)
    set(MDL_DEPENDENCY_SLANG_SHARED ${_SLANG_SHARED} CACHE INTERNAL "slang libs" FORCE)
  
    if(MDL_LOG_DEPENDENCIES)
        message(STATUS "[INFO] MDL_DEPENDENCY_SLANG_INCLUDE:             ${MDL_DEPENDENCY_SLANG_INCLUDE}")
        message(STATUS "[INFO] MDL_DEPENDENCY_SLANG_LIBS:                ${MDL_DEPENDENCY_SLANG_LIBS}")
        message(STATUS "[INFO] MDL_DEPENDENCY_SLANG_SHARED:              ${MDL_DEPENDENCY_SLANG_SHARED}")
    endif()

endfunction()
